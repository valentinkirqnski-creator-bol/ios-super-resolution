#!/usr/bin/env bash
# Bit-identity matrix WITHOUT outputs on disk: the reference sabre84.exe --hash-only (frame selection ON, real
# MergeOptions) vs the app engine's PC mirror (sabre84_pc.exe, Metal kernels via msl_shim). Both print
# "HASH image <fnv64> masks <fnv64>": FNV-1a 64 of the output image (output order, u16) and of every mask (per merge-order
# frame k >= 1 the rejection then the dilated texture, then the accumulated mask and the merge-count map).
# usage: bash tools/gcam84_sabre/run_matrix_hash.sh "burst4 burst12" "1x zoom2x zoom2x_2xgrid" [BUILD_DIR] ["extra sabre84_pc args"]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BURSTS="$1"; MODES="$2"; BUILD="${3:-$HERE/build}"; EXTRA="${4:-}"
REF="${SABRE84_EXE:-/c/Users/valen/gcam84_repro/sabre/build/sabre84.exe}"
LIB="${GCAM84_LIB:-C:/Users/valen/.gcam84_sabre/libgcastartup.so}"
ALU="$ROOT/Resources/gcam84/sabre84_alu.bin"
export SABRE84_GPU_TABLES="${SABRE84_GPU_TABLES:-C:/Users/valen/gcam84_repro/sabre/gpu_tables}"
for b in $BURSTS; do
  for m in $MODES; do
    rh=$("$REF" --burst "C:/Users/valen/Downloads/$b" --mode "$m" --lib "$LIB" --hash-only --quiet 2>&1 | grep '^HASH')
    out=$("$BUILD/sabre84_pc.exe" --burst "C:/Users/valen/Downloads/$b" --mode "$m" --lib "$LIB" --alu "$ALU" $EXTRA 2>&1)
    ph=$(echo "$out" | grep '^HASH')
    sc=$(echo "$out" | grep 'GPU self-check' | sed 's/.*compared, //')
    fr=$(echo "$out" | grep 'mean fraction' | sed 's/.*merged \([0-9.]*\);.*/\1/')
    if [ -n "$rh" ] && [ "${rh%% (*}" = "${ph%% (*}" ]; then v=IDENTICAL; else v=DIFFERENT; fi
    echo "$b $m $EXTRA: ref [$rh] app [$ph] -> $v; self-check $sc; fraction merged $fr"
  done
done
