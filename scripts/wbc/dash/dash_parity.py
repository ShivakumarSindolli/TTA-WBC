#!/usr/bin/env python3
"""UBUNTU LAPTOP, dashboard firmware v20 FRESHLY loaded (LAME starts empty, cell numbers start at 1), both cables in.
Streams RAW development cells (same seed-0 order as the recorded 2,000-cell benchmark) and checks, for EVERY cell:
  1. USB1 reply vs the board's own Source result: class, and probabilities (softmax of the returned logits vs the
     board's ps=..., which it prints rounded down to 1e-6). The application must keep answering the identity view.
  2. same=1 on the board line: the hand-back run gave byte-identical outputs to the first run of that cell.
  3. board Source class and board TTA8+LAME class vs the recorded benchmark runs (--compare), where the laptop did
     the colour normalisation and LAME; this also measures the board-side colour normalisation.
  4. accuracy / macro-F1 of both methods, NPU and board times, laptop round trip.
Stops early if the USB1 reply disagrees with the board more than --max-usb-mismatch times. Never overwrites files.
Development split only (Matek stays locked).

  python scripts/wbc/dash/dash_parity.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo --n 2000 \
      --out runs_wbc_board/dash_v20_2000.jsonl \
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
                  r"ps=([-\d,]+) pl=([-\d,]+)(?: rerun=(\d+) same=(\d))?")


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
                                            "p_tta": [int(v) / 1e6 for v in g[8].split(",")],
                                            "rerun_us": int(g[9]) if g[9] else None,
                                            "same": int(g[10]) if g[10] else None}
                elif t and not t.startswith("[wbc-trace]"):
                    self.other.append(t)

    def wait_for(self, n, timeout=3.0):
        t0 = time.time()
        while n not in self.rows and time.time() - t0 < timeout:
            time.sleep(0.002)
        return self.rows.get(n)


def softmax(z):
    z = np.asarray(z, np.float64); z = z - z.max(); e = np.exp(z); return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="serial:/dev/ttyACM1:921600"); ap.add_argument("--log-tty", default="/dev/ttyACM0")
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="val"); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="src=<benchmark jsonl> tta8+lame=<benchmark jsonl>")
    ap.add_argument("--max-usb-mismatch", type=int, default=0)
    ap.add_argument("--allow-not-fresh", action="store_true")
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("refusing the test domain (Matek is locked)")
    out = Path(a.out); summ_p = out.with_suffix(".summary.json")
    if out.exists() or summ_p.exists():
        sys.exit(f"REFUSING to overwrite {out} / {summ_p}")
    ref = {}
    for c in a.compare:
        k, _, p = c.partition("=")
        ref[k] = {int(r["cell"]): r for r in map(json.loads, open(p)) if r}
    log = UartLog(a.log_tty); log.start()
    net = BoardNet(a.desc, json.load(open(Path(a.model_dir) / "io_quant.json")))
    ds = PatchDS(a.data_root, a.split); X = np.load(ds.path, mmap_mode="r")
    order = np.random.default_rng(a.seed).permutation(len(ds))[:a.n]
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "w")
    time.sleep(0.3); log.rows.clear()
    first_n, missing = None, 0
    ys, Ps, Pt, rtt = [], [], [], []
    usb_bad, usb_pdiff, not_same, rerun = 0, [], 0, []
    agree = {"src": [0, 0], "tta8+lame": [0, 0]}
    t_start = time.time()
    print(f"streaming {len(order)} development cells (seed {a.seed}); progress every 100 cells")
    for j, i in enumerate(order):
        raw = np.asarray(X[ds.idx[i]])[None]
        tc = time.perf_counter()
        lg, _, board_ms = net(raw)
        rtt.append((time.perf_counter() - tc) * 1e3)
        if first_n is None:
            t0 = time.time()
            while not log.rows and time.time() - t0 < 3.0:
                time.sleep(0.005)
            if not log.rows:
                print("other board messages:", *log.other[-8:], sep="\n  ")
                sys.exit("no [wbc] line on the ST-LINK UART: is dashboard firmware v20 loaded?")
            first_n = min(log.rows)
            if first_n != 1 and not a.allow_not_fresh:
                sys.exit(f"the board had already classified {first_n - 1} cells since loading: LAME's history would "
                         f"differ from the benchmark. Load the firmware again (board_load_dash.sh), then rerun.")
        r = log.wait_for(first_n + j)
        if r is None:
            missing += 1
            print(f"cell {j + 1}: no UART line from the board (skipped)")
            if missing > 3:
                print("other board messages:", *log.other[-8:], sep="\n  "); break
            continue
        y = int(ds.y[i]); ys.append(y); Ps.append(r["p_src"]); Pt.append(r["p_tta"])
        pu = softmax(lg); usb_cls = int(np.argmax(pu))
        pdiff = float(np.max(np.abs(pu - np.array(r["p_src"]))))
        usb_pdiff.append(pdiff)
        bad = usb_cls != r["src"]
        usb_bad += int(bad)
        if r["same"] is not None:
            not_same += int(r["same"] != 1); rerun.append(r["rerun_us"])
        rec = dict(r, i=j, cell=int(i), y=y, host_ms=rtt[-1], board_reported_ms=board_ms, usb_src=usb_cls,
                   usb_p=[float(v) for v in pu], usb_pdiff=pdiff)
        for k, key in (("src", "src"), ("tta8+lame", "tta")):
            if k in ref and int(i) in ref[k]:
                agree[k][0] += int(ref[k][int(i)]["pred"] == r[key]); agree[k][1] += 1
        f.write(json.dumps(rec) + "\n")
        if bad:
            print(f"cell {j + 1}: USB1 reply says {CLASSES[usb_cls]}, the board's own Source says {CLASSES[r['src']]} "
                  f"(largest probability difference {pdiff:.4f})")
            if usb_bad > a.max_usb_mismatch:
                print("STOP: the USB1 reply no longer matches the board's Source result (see above)."); break
        if (j + 1) % 100 == 0:
            f.flush()
            el = time.time() - t_start; eta = el / (j + 1) * (len(order) - j - 1)
            mf = multiclass_metrics(np.array(ys), np.array(Pt))["macro_f1"]
            print(f"{j + 1:5d}/{len(order)}  {el / 60:4.1f} min, about {eta / 60:4.1f} min left   USB1 = board "
                  f"{len(ys) - usb_bad}/{len(ys)}   TTA8+LAME running macro-F1 {mf:.3f}", flush=True)
    log.stop = True; f.close()
    if hasattr(net, "close"):
        net.close()
    if not ys:
        sys.exit("no cells recorded")
    ms, mt = multiclass_metrics(np.array(ys), np.array(Ps)), multiclass_metrics(np.array(ys), np.array(Pt))
    R = [json.loads(l) for l in open(out)]
    summ = {"cells": len(ys), "missing_lines": missing, "usb_vs_board_src_mismatch": usb_bad,
            "usb_vs_board_max_prob_diff": float(max(usb_pdiff)), "rerun_not_identical": not_same,
            "src": {"acc": ms["acc"], "macro_f1": ms["macro_f1"]}, "tta8+lame": {"acc": mt["acc"], "macro_f1": mt["macro_f1"]},
            "agree_with_benchmark": {k: (v[0] / v[1] if v[1] else None) for k, v in agree.items()},
            "agree_counts": agree,
            "npu1_ms_median": float(np.median([x["npu1_us"] for x in R]) / 1e3),
            "npu8_ms_median": float(np.median([x["npu8_us"] for x in R]) / 1e3),
            "rerun_ms_median": float(np.median(rerun) / 1e3) if rerun else None,
            "board_ms_median": float(np.median([x["board_us"] for x in R]) / 1e3),
            "host_roundtrip_ms_median": float(np.median(rtt)), "minutes": (time.time() - t_start) / 60,
            "firmware": "fw_dash v20", "args": vars(a)}
    json.dump(summ, open(summ_p, "w"), indent=1)
    print(f"\ndone: {len(ys)} cells in {summ['minutes']:.1f} min ({missing} without a board line)")
    print(f"  USB1 reply = board Source class: {len(ys) - usb_bad}/{len(ys)}; largest probability difference "
          f"{summ['usb_vs_board_max_prob_diff']:.2e}")
    print(f"  hand-back run byte-identical: {len(rerun) - not_same}/{len(rerun)}")
    print(f"  Source     acc {ms['acc']:.4f} macro-F1 {ms['macro_f1']:.4f}")
    print(f"  TTA8+LAME  acc {mt['acc']:.4f} macro-F1 {mt['macro_f1']:.4f}   (computed on the board, M55)")
    for k, (s, n) in agree.items():
        if n:
            print(f"  same class as the recorded benchmark, {k}: {s}/{n} = {100 * s / n:.2f} %")
    print(f"  median times: NPU first run {summ['npu1_ms_median']:.2f} ms, NPU 8 views {summ['npu8_ms_median']:.2f} ms, "
          f"hand-back run {summ['rerun_ms_median']} ms, board total {summ['board_ms_median']:.1f} ms, "
          f"laptop round trip {summ['host_roundtrip_ms_median']:.1f} ms")
    if log.other:
        print("other board messages (last 5):", *log.other[-5:], sep="\n  ")
    print(f"saved {out} and {summ_p}")


if __name__ == "__main__":
    main()
