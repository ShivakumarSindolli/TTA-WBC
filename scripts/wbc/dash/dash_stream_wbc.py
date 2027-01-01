#!/usr/bin/env python3
"""UBUNTU LAPTOP: feed RAW development cells to the dashboard firmware (fw_dash) and record what the BOARD computed.

The board does everything per cell: colour normalisation, 8 NPU runs, TTA8 mean + LAME on the M55, the screens.
The laptop only sends the raw 128x128 cell over USB1 (AiRunner, unchanged protocol) and reads the board's per-cell
line from the ST-LINK UART:
  [wbc] n=<cell> src=<class> tta=<class> ok=1 npu1=<us> npu8=<us> board=<us> ps=<5 probs x1e6> pl=<5 probs x1e6>
Development split only (Matek stays locked). Never overwrites a file.

  # demo, 2 s per cell on the screen
  python scripts/wbc/dash/dash_stream_wbc.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo --n 30 --delay 2
  # parity with the recorded 2,000-cell benchmark (load the firmware fresh first, so LAME starts empty like the run)
  python scripts/wbc/dash/dash_stream_wbc.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo --n 2000 \
      --delay 0 --out runs_wbc_board/dash_2000.jsonl \
      --compare src=runs_wbc_board/usb_src_2000.jsonl tta8+lame=runs_wbc_board/usb_tta8lame_2000.jsonl
"""
import argparse, json, re, sys, threading, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train import PatchDS                                # noqa: E402
from wbc.consts import CLASSES                           # noqa: E402
from wbc.deploy import BoardNet                          # noqa: E402
from wbc.metrics import multiclass_metrics               # noqa: E402

LINE = re.compile(r"\[wbc\] n=(\d+) src=(\d) tta=(\d) ok=(\d) npu1=(\d+) npu8=(\d+) board=(\d+) "
                  r"ps=([-\d,]+) pl=([-\d,]+)")


class UartLog(threading.Thread):
    def __init__(self, tty):
        super().__init__(daemon=True)
        import serial
        self.s = serial.Serial(tty, 921600, timeout=0.1); self.rows, self.other, self.stop = {}, [], False

    def run(self):
        buf = b""
        while not self.stop:
            buf += self.s.read(4096)
            *lines, buf = buf.split(b"\n")
            for l in lines:
                t = l.decode(errors="ignore").strip("\r\x00 ")
                m = LINE.search(t)
                if m:
                    g = m.groups()
                    self.rows[int(g[0])] = {"n": int(g[0]), "src": int(g[1]), "tta": int(g[2]), "ok": int(g[3]),
                                            "npu1_us": int(g[4]), "npu8_us": int(g[5]), "board_us": int(g[6]),
                                            "p_src": [int(v) / 1e6 for v in g[7].split(",")],
                                            "p_tta": [int(v) / 1e6 for v in g[8].split(",")]}
                elif t:
                    self.other.append(t)

    def wait_for(self, n, timeout=3.0):
        t0 = time.time()
        while n not in self.rows and time.time() - t0 < timeout:
            time.sleep(0.005)
        return self.rows.get(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="serial:/dev/ttyACM1:921600"); ap.add_argument("--log-tty", default="/dev/ttyACM0")
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="val"); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--out", default=""); ap.add_argument("--compare", nargs="*", default=[],
                                                          help="src=<benchmark jsonl> tta8+lame=<benchmark jsonl>")
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("refusing the test domain (Matek is locked)")
    if a.out and Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    md = Path(a.model_dir)
    ref = {}
    for c in a.compare:
        k, _, p = c.partition("=")
        ref[k] = {int(r["cell"]): r for r in map(json.loads, open(p)) if r}
    log = UartLog(a.log_tty); log.start()
    net = BoardNet(a.desc, json.load(open(md / "io_quant.json")))
    ds = PatchDS(a.data_root, a.split); X = np.load(ds.path, mmap_mode="r")
    order = np.random.default_rng(a.seed).permutation(len(ds))[:a.n]
    f = open(a.out, "w") if a.out else None
    Ps, Pt, ys, same = [], [], [], {"src": [0, 0], "tta8+lame": [0, 0]}
    time.sleep(0.3)
    log.rows.clear(); first_n = None                     # the board numbers cells from its start-up
    print(f"{'#':>5}  {'Source':16s} {'TTA8+LAME':16s} {'true':11s} {'NPU 8 views':>11s} {'board':>8s}")
    for j, i in enumerate(order):
        raw = np.asarray(X[ds.idx[i]])[None]
        tc = time.perf_counter()
        lg, _, _ = net(raw)
        host_ms = (time.perf_counter() - tc) * 1e3
        if first_n is None:
            t0 = time.time()
            while not log.rows and time.time() - t0 < 3.0:
                time.sleep(0.005)
            if not log.rows:
                sys.exit("no [wbc] line on the ST-LINK UART: is the dashboard firmware (USB1 build) loaded?")
            first_n = min(log.rows)
            if first_n != 1:
                print(f"NOTE: the board had already classified {first_n - 1} cells since loading, so LAME's history "
                      f"differs from the benchmark run. Load the firmware again before a parity check.")
        r = log.wait_for(first_n + j)
        if r is None:
            print(f"cell {j}: no UART line from the board (skipped)"); continue
        y = int(ds.y[i]); ys.append(y); Ps.append(r["p_src"]); Pt.append(r["p_tta"])
        rec = dict(r, i=j, cell=int(i), y=y, host_ms=host_ms, host_src=int(np.argmax(lg)))
        for k, key in (("src", "src"), ("tta8+lame", "tta")):
            if k in ref and int(i) in ref[k]:
                same[k][0] += int(ref[k][int(i)]["pred"] == r[key]); same[k][1] += 1
        if f:
            f.write(json.dumps(rec) + "\n")
        if a.delay > 0 or j % 50 == 0:
            ok = lambda k: "ok" if k == y else "--"  # noqa: E731
            print(f"{j + 1:5d}  {CLASSES[r['src']]:10s} {ok(r['src'])}   {CLASSES[r['tta']]:10s} {ok(r['tta'])}   "
                  f"{CLASSES[y]:11s} {r['npu8_us'] / 1e3:9.2f} ms {r['board_us'] / 1e3:6.1f} ms", flush=True)
        if a.delay > 0:
            time.sleep(a.delay)
    log.stop = True
    if f:
        f.close()
    if hasattr(net, "close"):
        net.close()
    if not ys:
        sys.exit("no cells recorded")
    ms, mt = multiclass_metrics(np.array(ys), np.array(Ps)), multiclass_metrics(np.array(ys), np.array(Pt))
    print(f"done: {len(ys)} cells on the board. Source acc {ms['acc']:.4f} macro-F1 {ms['macro_f1']:.4f}; "
          f"TTA8+LAME (M55) acc {mt['acc']:.4f} macro-F1 {mt['macro_f1']:.4f}")
    for k, (s, n) in same.items():
        if n:
            print(f"  same class as the recorded benchmark, {k}: {s}/{n} = {100 * s / n:.2f} %")
    if log.other:
        print("other board messages:", *log.other[-5:], sep="\n  ")


if __name__ == "__main__":
    main()
