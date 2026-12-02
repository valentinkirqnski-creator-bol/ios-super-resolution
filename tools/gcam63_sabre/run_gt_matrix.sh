#!/usr/bin/env bash
# Bit-identity vs GOOGLE: ground truth = gcam63_sabre.exe (Google's code emulated, GCam's GLSL on this PC's GPU), vs the
# app engine's PC mirror (sabre63_pc.exe: the Metal kernels through msl_shim). Image (rect A) + every mask.
# usage: bash tools/gcam63_sabre/run_gt_matrix.sh "burst4 burst9 burst11 burst12" "1x full2x" [BUILD_DIR] [WORK_DIR]
# The GT run keeps its intermediates only until gt_to_ref.py has extracted what is compared (1x ~1 GB, full2x ~4 GB
# transient); every run is skipped when C: has less than 36.5 GB free.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BURSTS="$1"; MODES="$2"
BUILD="${3:-$HERE/build}"; WORK="${4:-$HERE/work}"
TOOL="${GCAM63_TOOL:-/c/Users/valen/gcam63_sabre_tool/dist/gcam63_sabre/gcam63_sabre.exe}"
ALU="$ROOT/Resources/gcam63/sabre63_alu.bin"
LOG="$WORK/gt_matrix.log"
mkdir -p "$WORK"
for b in $BURSTS; do
  for m in $MODES; do
    tag="${b}_${m}"
    free_mb=$(df -BM /c | tail -1 | awk '{print $4}' | tr -d M)
    if [ "$free_mb" -lt 37376 ]; then echo "$tag: SKIPPED (C: ${free_mb} MB free)" | tee -a "$LOG"; continue; fi
    gd="$WORK/gt_$tag"; rd="$WORK/gtref_$tag"; rm -rf "$gd" "$rd"
    "$TOOL" --input "C:/Users/valen/Downloads/$b" --output "$gd" --mode "$m" --no-finish --keep-intermediate > "$WORK/gt_$tag.log" 2>&1
    python -I "$HERE/gt_to_ref.py" "$gd" "$rd" | tee -a "$LOG" || { echo "$tag: GT run failed" | tee -a "$LOG"; rm -rf "$gd" "$rd"; continue; }
    echo "== $tag vs GOOGLE" | tee -a "$LOG"
    mkdir -p "$rd/app"
    "$BUILD/sabre63_pc.exe" --burst "C:/Users/valen/Downloads/$b" --mode "$m" --alu "$ALU" --ref "$rd" --masks --out "$rd/app" | grep -v "\[ *[0-9]*%\]" | tee -a "$LOG"
    echo "rc=${PIPESTATUS[0]}" | tee -a "$LOG"
    read OW OH W H NF WS < "$rd/app/ours_meta.txt"
    python -I "$HERE/cmp_masks_png.py" "$rd/app" "$rd" "$WS" "$NF" | tee -a "$LOG"
    rm -rf "$rd" "$gd"
  done
done
