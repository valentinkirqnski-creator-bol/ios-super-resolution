#!/usr/bin/env bash
# Bit-identity matrix: the reference sabre84.exe (frame selection ON, real MergeOptions) vs the app engine's PC mirror
# (sabre84_pc.exe, Metal kernels through msl_shim), per burst x mode: image while streaming, our DNG's pixels (1x),
# every mask PNG byte for byte, GPU self-check. The outputs are deleted after each comparison (disk).
# usage: bash tools/gcam84_sabre/run_matrix.sh "burst4 burst6 burst9 burst11 burst12" "1x 2x" [BUILD_DIR] [WORK_DIR]
# 2x needs ~0.35 GB of temporary space (the reference DNG; ours is compared while streaming, not written) and is
# skipped when C: has less than 36.5 GB free.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BURSTS="$1"; MODES="$2"
BUILD="${3:-$HERE/build}"; WORK="${4:-$HERE/work}"
REFEXE="${SABRE84_EXE:-/c/Users/valen/gcam84_repro/sabre/build/sabre84.exe}"
export SABRE84_GPU_TABLES="${SABRE84_GPU_TABLES:-C:/Users/valen/gcam84_repro/sabre/gpu_tables}"
LIB="${GCAM84_LIB:-C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam84_sabre_run/apk/lib/libgcastartup.so}"
export GCAM84_LIB="$LIB"
ALU="$ROOT/Resources/gcam84/sabre84_alu.bin"
LOG="$WORK/matrix.log"
mkdir -p "$WORK"
for b in $BURSTS; do
  for m in $MODES; do
    tag="${b}_${m}"
    refmode="$m"; [ "$m" = 2x ] && refmode="${SABRE84_2X_MODE:-full2x}"
    free_mb=$(df -BM /c | tail -1 | awk '{print $4}' | tr -d M)
    if [ "$m" = 2x ] && [ "$free_mb" -lt 37376 ]; then echo "$tag: SKIPPED (C: ${free_mb} MB free)" | tee -a "$LOG"; continue; fi
    rd="$WORK/ref_$tag"; od="$WORK/app_$tag"; rm -rf "$rd" "$od"; mkdir -p "$rd" "$od"
    "$REFEXE" --burst "C:/Users/valen/Downloads/$b" --mode "$refmode" --lib "$LIB" --out "$rd" --tag "$tag" > "$rd/ref.log" 2>&1
    echo "== $tag (reference: $(grep -m1 'frame selection' "$rd/ref.log"))" | tee -a "$LOG"
    dngarg="--dng $od/app.dng"; [ "$m" = 2x ] && dngarg=""
    "$BUILD/sabre84_pc.exe" --burst "C:/Users/valen/Downloads/$b" --mode "$m" --lib "$LIB" --alu "$ALU" --ref "$rd" "$tag" \
      --out "$od" --masks $dngarg | grep -v "\[ *[0-9]*%\]" | tee -a "$LOG"
    echo "rc=${PIPESTATUS[0]}" | tee -a "$LOG"
    rm -rf "$rd" "$od"
  done
done
