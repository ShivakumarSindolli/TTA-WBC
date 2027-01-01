#!/usr/bin/env bash
# Server: pack everything the laptop needs for the WBC board work into ~/bundles/wbc_<model>.tgz (new paths only):
# code (src, scripts, tests, docs, configs), models_wbc/<model>, and a demo set of N shuffled PBC (val) cells.
# usage: scripts/wbc/make_wbc_bundle.sh smi_s0 [N=2000]       (needs WDATA)
set -euo pipefail
cd "$(dirname "$0")/../.."
M=${1:?model name under models_wbc/}; N=${2:-2000}; : "${WDATA:?export WDATA first}"
B=$HOME/bundles/wbc_$M; [ -e "$B" ] && { echo "REFUSING to overwrite $B"; exit 1; }
mkdir -p "$B/work/wbc_data_demo" "$B/work/models_wbc"
python - "$WDATA" "$B/work/wbc_data_demo" "$N" <<'PY'
import sys, numpy as np
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = dict(np.load(f"{src}/val_meta.npz")); x = np.load(f"{src}/val_x.npy", mmap_mode="r")
idx = np.sort(np.random.default_rng(0).permutation(len(m["y"]))[:n])
np.save(f"{dst}/val_x.npy", np.ascontiguousarray(x[idx]))
np.savez(f"{dst}/val_meta.npz", **{k: (v[idx] if len(v) == len(m["y"]) else v) for k, v in m.items()})
print("demo cells:", len(idx), "classes", np.bincount(m["y"][idx], minlength=5).tolist())
PY
cp -r "models_wbc/$M" "$B/work/models_wbc/"
zip -q -r "$B/work/code.zip" src scripts tests docs $( [ -d configs ] && echo configs ) -x '*__pycache__*'
(cd "$B/work" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS)
tar czf "$B.tgz" -C "$B" work && sha256sum "$B.tgz"
echo "bundle -> $B.tgz"
