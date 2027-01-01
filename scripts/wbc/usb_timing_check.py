#!/usr/bin/env python3
"""UBUNTU LAPTOP: find where the per-cell time grows during a board stream. Sends the SAME cell repeatedly and times
the host-side colour normalisation and the board call (AiRunner invoke) separately, in blocks of 50 calls.
  phase A: one connection for all calls          phase B: reconnect every --reconnect-every calls
Writes nothing. Uses one development (val) cell only.

  python scripts/wbc/usb_timing_check.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo \
      --desc serial:/dev/ttyACM1:921600
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train import PatchDS                     # noqa: E402
from wbc.deploy import BoardNet, prep_u8      # noqa: E402


def blocks(name, host, board, net):
    print(f"--- {name}: median ms per block of 50 calls (host normalisation | board call | NPU)")
    for b in range(0, len(board), 50):
        print(f"  calls {b:4d}-{b + 49:4d}   host {np.median(host[b:b + 50]):6.2f}   board call "
              f"{np.median(board[b:b + 50]):7.2f}   npu {np.median(net[b:b + 50]):6.2f}")
    k = np.arange(len(board)); slope = np.polyfit(k, board, 1)[0]
    print(f"  board-call growth: {slope:+.3f} ms per call")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--desc", required=True); ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--reconnect-every", type=int, default=50)
    a = ap.parse_args()
    md = Path(a.model_dir); dg = json.load(open(md / "meta.json"))["dg"]; io = json.load(open(md / "io_quant.json"))
    ds = PatchDS(a.data_root, "val"); X = np.load(ds.path, mmap_mode="r"); cell = np.asarray(X[ds.idx[0]])[None]
    for phase, every in (("A one connection", 0), (f"B reconnect every {a.reconnect_every}", a.reconnect_every)):
        net = BoardNet(a.desc, io); host, board, npu = [], [], []
        for c in range(a.calls):
            if every and c and c % every == 0:
                net.close(); time.sleep(0.5); net = BoardNet(a.desc, io)
            t0 = time.perf_counter(); x = prep_u8(cell, dg); t1 = time.perf_counter()
            _, _, ms = net(x); t2 = time.perf_counter()
            host.append((t1 - t0) * 1e3); board.append((t2 - t1) * 1e3); npu.append(ms)
        net.close(); blocks(phase, host, board, npu)


if __name__ == "__main__":
    main()
