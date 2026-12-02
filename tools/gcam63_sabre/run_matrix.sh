#!/usr/bin/env bash
# Bit-identity matrix: reference sabre63.exe (KEEP_NORM=1) vs the app engine's PC mirror (sabre63_pc.exe, Metal kernels
# through msl_shim), per burst x mode. The reference's outputs are deleted after each comparison (disk).
# usage: bash tools/gcam63_sabre/run_matrix.sh "burst4 burst9 burst11 burst12" "1x full2x" [BUILD_DIR] [WORK_DIR]
# full2x needs ~0.35 GB of temporary space and is skipped when C: has less than 36.5 GB free.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BURSTS="$1"; MODES="$2"
BUILD="${3:-$HERE/build}"; WORK="${4:-$HERE/work}"
REF="${SABRE63_REPRO:-/c/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/sabre63_repro}"
ALU="$ROOT/Resources/gcam63/sabre63_alu.bin"
LOG="$WORK/matrix.log"
mkdir -p "$WORK"
for b in $BURSTS; do
  for m in $MODES; do
    tag="${b}_${m}"
    free_mb=$(df -BM /c | tail -1 | awk '{print $4}' | tr -d M)
    if [ "$m" = full2x ] && [ "$free_mb" -lt 37376 ]; then echo "$tag: SKIPPED (C: ${free_mb} MB free)" | tee -a "$LOG"; continue; fi
    rd="$WORK/ref_$tag"; rm -rf "$rd"; mkdir -p "$rd"
    kn="env KEEP_NORM=1"; [ "$m" = full2x ] && kn="env -u KEEP_NORM"   # full2x: no normalised dump (0.4 GB)
    (cd "$REF" && $kn ./build/sabre63.exe --burst "C:/Users/valen/Downloads/$b" --mode "$m" --out "$rd" > "$rd/ref.log" 2>&1)
    echo "== $tag" | tee -a "$LOG"
    "$BUILD/sabre63_pc.exe" --burst "C:/Users/valen/Downloads/$b" --mode "$m" --alu "$ALU" --ref "$rd" | grep -v "\[ *[0-9]*%\]" | tee -a "$LOG"
    echo "rc=${PIPESTATUS[0]}" | tee -a "$LOG"
    rm -rf "$rd"
  done
done
