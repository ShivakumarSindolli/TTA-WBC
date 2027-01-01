#!/usr/bin/env python3
"""UBUNTU LAPTOP, dashboard firmware loaded (both cables in): send 1-2 development cells and show EVERYTHING the
board writes on the ST-LINK UART, raw, so the cases below can be told apart. Reads only; writes no files.

  python scripts/wbc/dash/dash_uart_probe.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo

What the answer means:
("8 views ran" = board time about 95-110 ms, or a host round trip far above the 56 ms of a Source-only cell)
  A  8 views ran and a [wbc] line arrives            -> the board pipeline works; the stream script's wait was the problem
  B  8 views ran, bytes arrive but are unreadable    -> the UART speed changed after start-up (clock)
  C  8 views ran, no bytes at all                    -> the board ran TTA8+LAME but its UART output is lost
  D  board time about 12 ms and round trip ~50 ms    -> the 8-view/LAME hook did not run (Source only)
  E  the call hangs or fails                         -> the board stopped inside the cell
"""
import argparse, json, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train import PatchDS                                # noqa: E402
from wbc.consts import CLASSES                           # noqa: E402
from wbc.deploy import BoardNet                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="serial:/dev/ttyACM1:921600"); ap.add_argument("--log-tty", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="val"); ap.add_argument("--cells", type=int, default=2)
    ap.add_argument("--wait", type=float, default=8.0)
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("refusing the test domain (Matek is locked)")
    # 1. is something else reading the ST-LINK UART? (it would steal the lines)
    try:
        holders = subprocess.run(["fuser", "-v", a.log_tty], capture_output=True, text=True)
        txt = (holders.stdout + holders.stderr).strip()
    except FileNotFoundError:
        txt = "(fuser not installed, not checked)"
    print(f"--- other programs holding {a.log_tty}: {txt if txt else 'none'}")
    import serial
    s = serial.Serial(a.log_tty, a.baud, timeout=0.05)
    s.reset_input_buffer()
    got, stop = [], [False]

    def reader():
        while not stop[0]:
            b = s.read(4096)
            if b:
                got.append((time.perf_counter(), b))
    th = threading.Thread(target=reader, daemon=True); th.start()
    time.sleep(0.5)
    idle = sum(len(b) for _, b in got)
    print(f"--- bytes on {a.log_tty} in 0.5 s before sending anything: {idle}")
    net = BoardNet(a.desc, json.load(open(Path(a.model_dir) / "io_quant.json")))
    ds = PatchDS(a.data_root, a.split); X = np.load(ds.path, mmap_mode="r")
    order = np.random.default_rng(0).permutation(len(ds))[:a.cells]
    for j, i in enumerate(order):
        raw = np.asarray(X[ds.idx[i]])[None]
        k0 = len(got); t0 = time.perf_counter()
        res = [None]

        def call():
            try:
                res[0] = net(raw)
            except Exception as e:                       # noqa: BLE001
                res[0] = e
        c = threading.Thread(target=call, daemon=True); c.start(); c.join(30)
        dt = (time.perf_counter() - t0) * 1e3
        if c.is_alive():
            print(f"cell {j + 1}: the board did not answer within 30 s  -> case E (board stopped inside the cell)")
            break
        if isinstance(res[0], Exception):
            print(f"cell {j + 1}: the call failed: {res[0]!r}  -> case E"); break
        lg, _, ms = res[0]
        print(f"cell {j + 1}: host round trip {dt:.0f} ms, board-reported inference time {ms:.1f} ms, "
              f"Source class from returned logits: {CLASSES[int(np.argmax(lg))]} (true {CLASSES[int(ds.y[i])]})")
        time.sleep(a.wait)
        chunk = got[k0:]
        data = b"".join(b for _, b in chunk)
        first = f"{(chunk[0][0] - t0) * 1e3:.0f} ms after sending" if chunk else "-"
        print(f"  UART bytes received for this cell: {len(data)} (first byte {first})")
        if data:
            text = data.decode("ascii", errors="replace")
            printable = sum(32 <= x < 127 or x in (10, 13) for x in data) / len(data)
            print(f"  printable share {printable:.0%}. Text as received:")
            for line in text.replace("\r", "").split("\n"):
                if line.strip("\x00 "):
                    print("   |", line[:220])
            if printable < 0.8:
                print("   hex:", data[:64].hex(" "))
    stop[0] = True; th.join(1)
    if hasattr(net, "close"):
        net.close()
    print("--- read the cases at the top of this script (A to E) against the lines above")


if __name__ == "__main__":
    main()
