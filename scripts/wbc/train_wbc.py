#!/usr/bin/env python3
"""5-class WBC training on the SOURCE device (split 'train'). Model selection uses id_val (same device) only, so the
target domains stay untouched by selection. Same MobileNetV2 (with the 3 adaptation sites) as the Camelyon17 work.

  python scripts/wbc/train_wbc.py --data-root $WDATA --out runs_wbc/mnv2_128_geom_s0 --aug geom --seed 0 --amp
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from cam17.consts import INPUT_ZP                       # noqa: E402
from cam17.model import AdaptMobileNetV2                # noqa: E402
from cam17.preprocess import dihedral, od_jitter        # noqa: E402
from train import PatchDS                               # noqa: E402
from wbc.consts import CLASSES                          # noqa: E402
from wbc.metrics import multiclass_metrics              # noqa: E402


def scale_jitter(x, lo):
    """Random zoom-in (scale in [lo,1]) with a random shift, per sample. Cell size differs between devices."""
    B = x.shape[0]
    s = torch.empty(B, device=x.device).uniform_(lo, 1.0)
    t = (torch.rand(B, 2, device=x.device) * 2 - 1) * (1 - s)[:, None]
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = s; theta[:, 1, 1] = s; theta[:, :, 2] = t
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def prep(xb_u8, size, device, train=False, aug="geom", scale_lo=1.0):
    x = xb_u8.to(device).permute(0, 3, 1, 2).float()
    if train:
        x = dihedral(x)
        if aug == "od":
            x = od_jitter(x)
        if scale_lo < 1.0:
            x = scale_jitter(x, scale_lo)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x.round().clamp(0, 255) - INPUT_ZP) / 127.5


@torch.no_grad()
def predict(model, ds, size, device, bs=256, workers=4, amp=False):
    model.eval(); out = []
    for xb, _ in torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            lg = model(prep(xb, size, device))
        out.append(torch.softmax(lg.float(), 1).cpu())
    return torch.cat(out).numpy()


def load_wbc(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = AdaptMobileNetV2(num_classes=len(CLASSES), pretrained=False); m.load_state_dict(ck["model"])
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--img-size", type=int, default=128); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--aug", choices=["geom", "od"], default="geom")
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
            x = prep(xb, a.img_size, dev, True, a.aug, a.scale_lo); yb = yb.to(dev)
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
