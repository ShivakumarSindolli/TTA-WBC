#!/usr/bin/env python3
"""UBUNTU LAPTOP: live WBC demo on the STM32N6570-DK LCD (firmware from scripts/wbc/lcd/board_load_lcd.sh).

The laptop sends each RAW 128x128 cell (original colours) over the same UART / AiRunner link. The BOARD draws it on
the LCD, does the per-image colour normalisation on the Cortex-M55, runs the unchanged int8 network on the NPU and
shows class, confidence, the 5 probabilities and the NPU time. The laptop prints the same prediction (from the
board's logits) next to the true label. Development split (PBC demo cells) only; Matek stays locked.

  python scripts/wbc/lcd_demo_wbc.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo --n 30 --delay 2
  # check that board-side normalisation = host-side normalisation, on the cells of the earlier UART run:
  python scripts/wbc/lcd_demo_wbc.py ... --n 200 --delay 0 --compare runs_wbc_board/<earlier src run>.jsonl \
         --out runs_wbc_board/lcd_check_200.jsonl
  # without a board (tests the script and the firmware maths): --emulate models_wbc/smi_s0/wbc_qdq.onnx

Do NOT point this at the plain UART firmware (fw/): that firmware expects host-normalised images.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train import PatchDS                                # noqa: E402
from wbc.consts import CLASSES                           # noqa: E402
from wbc.deploy import BoardNet, Classifier, OrtNet      # noqa: E402
from wbc.lcdref import fw_inorm_u8                       # noqa: E402
from wbc.metrics import multiclass_metrics               # noqa: E402


class EmulatedLcdBoard:
    """ONNX Runtime int8 graph behind the firmware's colour normalisation (wbc.lcdref = C code twin)."""

    def __init__(self, onnx, dg):
        self.net, self.dg = OrtNet(onnx), dg

    def __call__(self, raw_u8_nhwc):
        x = fw_inorm_u8(raw_u8_nhwc, self.dg["inorm_mu"], self.dg["inorm_sd"]) if self.dg.get("inorm") else raw_u8_nhwc
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="serial:921600"); ap.add_argument("--emulate", default="")
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="val"); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delay", type=float, default=2.0, help="seconds each result stays on the LCD")
    ap.add_argument("--compare", default="", help="earlier board_stream_wbc.py src jsonl (same seed) to compare with")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("refusing the test domain (Matek is locked)")
    if a.out and Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    md = Path(a.model_dir); dg = json.load(open(md / "meta.json"))["dg"]
    raw_dg = dict(dg, inorm=False)                       # the laptop sends raw pixels; the board normalises
    net = EmulatedLcdBoard(a.emulate, dg) if a.emulate else BoardNet(a.desc, json.load(open(md / "io_quant.json")))
    clf = Classifier(net, raw_dg, "src")
    ds = PatchDS(a.data_root, a.split); X = np.load(ds.path, mmap_mode="r")
    order = np.random.default_rng(a.seed).permutation(len(ds))[:a.n]
    ref = {}
    if a.compare:
        for line in open(a.compare):
            r = json.loads(line); ref[int(r["cell"])] = int(r["pred"])
    f = None
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); f = open(a.out, "w")
    P, same, n_ref, t0 = [], 0, 0, time.time()
    print(f"{'#':>4}  {'board prediction':24s} {'true class':12s} {'net+UART ms':>11s}")
    for j, i in enumerate(order):
        tc = time.perf_counter()
        p, ms, _ = clf(np.asarray(X[ds.idx[i]])[None])
        cell_ms = (time.perf_counter() - tc) * 1e3
        P.append(p); k = int(p.argmax())
        ok = "ok" if k == int(ds.y[i]) else "--"
        line = f"{j + 1:4d}  {CLASSES[k]:12s} {p.max() * 100:5.1f} %     {CLASSES[int(ds.y[i])]:12s} {ms:9.2f}  {ok}"
        if int(i) in ref:
            n_ref += 1; same += int(ref[int(i)] == k)
            line += "" if ref[int(i)] == k else f"   (earlier UART run: {CLASSES[ref[int(i)]]})"
        print(line, flush=True)
        if f:
            f.write(json.dumps({"i": j, "cell": int(i), "y": int(ds.y[i]), "pred": k, "class": CLASSES[k],
                                "conf": float(p.max()), "p": [float(v) for v in p], "net_ms": ms,
                                "cell_ms": cell_ms, "t": time.time() - t0}) + "\n")
        if a.delay > 0 and j + 1 < len(order):
            time.sleep(a.delay)
    m = multiclass_metrics(ds.y[order], np.array(P))
    print(f"done: {len(order)} cells on {'board LCD' if not a.emulate else 'emulator'}: acc {m['acc']:.3f}, "
          f"macro-F1 {m['macro_f1']:.3f} (demo only; the performance numbers come from board_stream_wbc.py)")
    if n_ref:
        print(f"agreement with the earlier run on the same {n_ref} cells: {same}/{n_ref} = {same / n_ref:.3f}")
    if f:
        f.close()
        json.dump({"args": vars(a), "metrics": m, "agree_with_compare": (same / n_ref) if n_ref else None,
                   "n_compared": n_ref}, open(Path(a.out).with_suffix(".summary.json"), "w"), indent=1)
    if hasattr(net, "close"):
        net.close()


if __name__ == "__main__":
    main()
