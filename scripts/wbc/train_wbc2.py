#!/usr/bin/env python3
"""Same as train_wbc.py (unchanged, still used for the v1 runs) plus colour-augmented source models:
--aug color (dihedral + generic colour jitter) and --aug odcolor (dihedral + od_jitter + colour jitter).
The jitter ranges are fixed a priori in src/wbc/coloraug.py; selection is still on id_val (source device) only.

  python scripts/wbc/train_wbc2.py --data-root $WDATA --out runs_wbc/mnv2_128_color_s0 --aug color --seed 0 --amp
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from cam17.consts import INPUT_ZP                       # noqa: E402
from cam17.model import AdaptMobileNetV2                # noqa: E402
from cam17.preprocess import dihedral, od_jitter        # noqa: E402
from train import PatchDS                               # noqa: E402
from train_wbc import predict, scale_jitter             # noqa: E402
from wbc.coloraug import color_jitter                   # noqa: E402
from wbc.consts import CLASSES                          # noqa: E402
from wbc.metrics import multiclass_metrics              # noqa: E402


def prep_train(xb_u8, size, device, aug, scale_lo):
    x = dihedral(xb_u8.to(device).permute(0, 3, 1, 2).float())
    if aug in ("od", "odcolor"):
        x = od_jitter(x)
    if aug in ("color", "odcolor"):
        x = color_jitter(x)
    if scale_lo < 1.0:
        x = scale_jitter(x, scale_lo)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x.round().clamp(0, 255) - INPUT_ZP) / 127.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--img-size", type=int, default=128); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--aug", choices=["geom", "od", "color", "odcolor"], default="geom")
    ap.add_argument("--scale-lo", type=float, default=0.8, help="random zoom range [scale_lo, 1]; 1 = off")
    ap.add_argument("--class-weights", choices=["none", "inv"], default="inv")
    ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--amp", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"REFUSING to overwrite existing run {out}: pick a new --out")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = a.amp and dev.type == "cuda"
    tr, idv = PatchDS(a.data_root, "train"), PatchDS(a.data_root, "id_val")
    if set(tr.hospital.tolist()) != set(idv.hospital.tolist()):
        sys.exit("train and id_val must come from the same (source) domain")
    cnt = np.bincount(tr.y, minlength=len(CLASSES))
    print("train", len(tr), dict(zip(CLASSES, cnt.tolist())), "| id_val", len(idv), flush=True)
    w = None
    if a.class_weights == "inv":
        w = torch.tensor(np.clip((cnt.sum() / np.maximum(cnt, 1)) / len(CLASSES), 0, 10), dtype=torch.float32, device=dev)
        w = w / w.mean()
    loader = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                         pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    model = AdaptMobileNetV2(len(CLASSES), pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(loader); warm = max(1, min(200, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, log = -1.0, open(out / "log.jsonl", "a")
    for ep in range(a.epochs):
        model.train(); t0, run, nb = time.time(), 0.0, 0
        for xb, yb in loader:
            x = prep_train(xb, a.img_size, dev, a.aug, a.scale_lo); yb = yb.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(x), yb, weight=w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += float(loss.detach()); nb += 1
        mi = multiclass_metrics(idv.y, predict(model, idv, a.img_size, dev, workers=a.workers, amp=amp))
        rec = {"epoch": ep, "train_loss": run / max(nb, 1), "sec": time.time() - t0, "id_val": mi, "args": vars(a)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"ep {ep} loss {rec['train_loss']:.4f} | id_val acc {mi['acc']:.4f} bal {mi['bal_acc']:.4f} "
              f"macroF1 {mi['macro_f1']:.4f} | {rec['sec']:.0f}s", flush=True)
        ck = {"model": model.state_dict(), "args": vars(a), "epoch": ep, "id_val": mi, "classes": CLASSES}
        torch.save(ck, out / "last.pt")
        if mi["macro_f1"] > best:
            best = mi["macro_f1"]; torch.save(ck, out / "best.pt"); print(f"  new best (id_val macro-F1 {best:.4f})", flush=True)
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
