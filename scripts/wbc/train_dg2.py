#!/usr/bin/env python3
"""Step 1b (basophil round): train_dg.py (unchanged) plus two class-imbalance options, source data only.
  --sampler balanced   every class drawn equally often (WeightedRandomSampler); the loss is then unweighted
  --mixup A            mixup with Beta(A, A) on the network input (after the recipe's preprocessing)
Epoch selection on id_val macro-F1, as before. The recipe (incl. these options) is stored in ck["dg"].

  python scripts/wbc/train_dg2.py --data-root $WDATA --out runs_dg/smi_bal_s0 --aug geom,strong --mixstyle 0.5 --inorm \
      --sampler balanced --seed 0 --amp
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from cam17.model import AdaptMobileNetV2                # noqa: E402
from train import PatchDS                               # noqa: E402
from wbc.consts import CLASSES                          # noqa: E402
from wbc.dg import add_mixstyle, make_prep              # noqa: E402
from wbc.metrics import multiclass_metrics              # noqa: E402


@torch.no_grad()
def predict(model, ds, prep, device, bs=256, workers=4, amp=False):
    model.eval(); out = []
    for xb, _ in torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            lg = model(prep(xb, device))
        out.append(torch.softmax(lg.float(), 1).cpu())
    return torch.cat(out).numpy()


def source_pixel_stats(ds, n=2000, seed=1):
    x = np.load(ds.path, mmap_mode="r")
    idx = np.sort(np.random.default_rng(seed).choice(len(ds), min(n, len(ds)), replace=False))
    a = np.asarray(x[ds.idx[idx]], np.float64)
    return a.mean((0, 1, 2)).tolist(), a.reshape(-1, 3).std(0).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--img-size", type=int, default=128); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--aug", default="geom")
    ap.add_argument("--mixstyle", type=float, default=0.0); ap.add_argument("--inorm", action="store_true")
    ap.add_argument("--crop", type=float, default=1.0); ap.add_argument("--scale-lo", type=float, default=0.8)
    ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--amp", action="store_true")
    ap.add_argument("--sampler", choices=["shuffle", "balanced"], default="shuffle")
    ap.add_argument("--mixup", type=float, default=0.0)
    a = ap.parse_args()
    bad = set(a.aug.split(",")) - {"geom", "od", "color", "strong"}
    if bad:
        sys.exit(f"unknown aug tokens {bad}")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"REFUSING to overwrite existing run {out}: pick a new --out")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = a.amp and dev.type == "cuda"
    tr, idv = PatchDS(a.data_root, "train"), PatchDS(a.data_root, "id_val")
    if set(tr.hospital.tolist()) != set(idv.hospital.tolist()):
        sys.exit("train and id_val must come from the same (source) domain")
    dg = {"aug": a.aug, "mixstyle": a.mixstyle, "inorm": a.inorm, "crop": a.crop, "scale_lo": a.scale_lo,
          "sampler": a.sampler, "mixup": a.mixup}
    if a.inorm:
        dg["inorm_mu"], dg["inorm_sd"] = source_pixel_stats(tr)
    prep = make_prep(dg, a.img_size)
    cnt = np.bincount(tr.y, minlength=len(CLASSES))
    print("recipe", dg, "| train", len(tr), dict(zip(CLASSES, cnt.tolist())), "| id_val", len(idv), flush=True)
    w = torch.tensor(np.clip((cnt.sum() / np.maximum(cnt, 1)) / len(CLASSES), 0, 10), dtype=torch.float32, device=dev)
    w = w / w.mean()
    if a.sampler == "balanced":
        sw = torch.as_tensor(1.0 / cnt[tr.y], dtype=torch.double)
        samp = torch.utils.data.WeightedRandomSampler(sw, num_samples=len(tr), replacement=True,
                                                      generator=torch.Generator().manual_seed(a.seed))
        w = None                                                     # classes already balanced by the sampler
    else:
        samp = None
    loader = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=samp is None, sampler=samp, num_workers=a.workers,
                                         drop_last=True, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    model = AdaptMobileNetV2(len(CLASSES), pretrained=not a.no_pretrained).to(dev)
    add_mixstyle(model, a.mixstyle)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(loader); warm = max(1, min(200, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, log = -1.0, open(out / "log.jsonl", "a")
    for ep in range(a.epochs):
        model.train(); t0, run, nb = time.time(), 0.0, 0
        for xb, yb in loader:
            x = prep(xb, dev, train=True); yb = yb.to(dev)
            if a.mixup > 0:
                lam = float(np.random.beta(a.mixup, a.mixup)); perm = torch.randperm(x.shape[0], device=dev)
                x = lam * x + (1 - lam) * x[perm]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                lg = model(x)
                loss = F.cross_entropy(lg, yb, weight=w)
                if a.mixup > 0:
                    loss = lam * loss + (1 - lam) * F.cross_entropy(lg, yb[perm], weight=w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += float(loss.detach()); nb += 1
        mi = multiclass_metrics(idv.y, predict(model, idv, prep, dev, workers=a.workers, amp=amp))
        rec = {"epoch": ep, "train_loss": run / max(nb, 1), "sec": time.time() - t0, "id_val": mi, "args": vars(a)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"ep {ep} loss {rec['train_loss']:.4f} | id_val acc {mi['acc']:.4f} macroF1 {mi['macro_f1']:.4f} | "
              f"{rec['sec']:.0f}s", flush=True)
        ck = {"model": model.state_dict(), "args": vars(a), "dg": dg, "epoch": ep, "id_val": mi, "classes": CLASSES}
        torch.save(ck, out / "last.pt")
        if mi["macro_f1"] > best:
            best = mi["macro_f1"]; torch.save(ck, out / "best.pt")
    (out / "DONE").touch()
    print(f"done, best id_val macro-F1 {best:.4f}")


if __name__ == "__main__":
    main()
