#!/usr/bin/env bash
# UBUNTU LAPTOP: refresh the dashboard sources inside fw_dash (old versions kept as *.prev_<time>).
#   bash scripts/wbc/dash/update_dash_project.sh
set -euo pipefail
DST=${WBC_DASH_FW:-fw_dash}; SRC=${WBC_DASH_SRC:-firmware/wbc_dash}
P=$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
[ -d "$P/WBC_DASH" ] || { echo "no $P/WBC_DASH: run setup_dash_project.sh first"; exit 1; }
ts=$(date +%Y%m%d_%H%M%S)
for f in wbc_dash.c wbc_dash_ui.h wbc_tta.h wbc_font.h wbc_dash.mk; do
  if ! cmp -s "$SRC/$f" "$P/WBC_DASH/$f"; then
    [ -f "$P/WBC_DASH/$f" ] && mv "$P/WBC_DASH/$f" "$P/WBC_DASH/$f.prev_$ts"
    cp "$SRC/$f" "$P/WBC_DASH/$f"; echo "updated $f"
  fi
done
rm -f "$P"/armgcc/build/*/app/wbc_dash.o "$P"/armgcc/build/*/app/wbc_dash.d
echo "fw_dash sources are up to date"
