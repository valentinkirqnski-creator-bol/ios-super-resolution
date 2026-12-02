#!/usr/bin/env bash
# PC mirror of the GCam 6.3.017 finishing port (MinGW-w64 g++ from Git Bash; any g++/clang elsewhere).
#   GF63_REF=<gcam63_finish_repro dir> GF63_OUT=<build dir> bash core/gcam63/finish/pc/build.sh [targets]
# Targets: t_e2e (default), t_units, t_stages (the last two link the reference sources from GF63_REF).
# The port's kernels run through gf63_cpu.cpp: gf63_kernels.metal compiled as C++ (msl_shim), executed in the order
# the shared orchestration (gf63_pipeline.cpp) dispatches them -- the same code path as the Metal device.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
FIN="$(cd "$HERE/.." && pwd)"
REF="${GF63_REF:-/c/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam63_finish_repro}"
OUT="${GF63_OUT:-$HERE/build}"
PY="${PYTHON:-python}"
mkdir -p "$OUT"
"$PY" -I "$HERE/gen_src.py" --check
CXX="g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -mfma -pthread -w"
TARGETS="${*:-t_e2e}"
PORT=""
for s in gf63_lib gf63_params gf63_tables gf63_jpeg gf63_pipeline gf63_finish gf63_cpu; do
    $CXX -I"$FIN" -c "$FIN/$s.cpp" -o "$OUT/$s.o"
    PORT="$PORT $OUT/$s.o"
done
REFOBJ=""
ref_objs() {   # the reference (read-only), built with its own flags
    local RF="g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -w"
    for s in "$REF"/src/gf_common.cpp "$REF"/src/st_*.cpp; do
        local b; b="ref_$(basename "$s" .cpp)"
        $RF -c "$s" -o "$OUT/$b.o"; REFOBJ="$REFOBJ $OUT/$b.o"
    done
    $RF -c "$REF/raisr/raisr.cpp" -o "$OUT/ref_raisr.o"; $RF -c "$REF/gjpeg.cpp" -o "$OUT/ref_gjpeg.o"
    REFOBJ="$REFOBJ $OUT/ref_raisr.o $OUT/ref_gjpeg.o"
}
for t in $TARGETS; do
    case "$t" in
        t_e2e) $CXX -static -I"$FIN" "$HERE/t_e2e.cpp" $PORT -o "$OUT/t_e2e.exe" ;;
        t_units)
            [ -z "$REFOBJ" ] && ref_objs
            $CXX -I"$FIN" -c "$HERE/t_perturb.cpp" -o "$OUT/t_perturb.o"
            $CXX -static -I"$FIN" -I"$REF/src" -I"$REF" "$HERE/t_units.cpp" "$OUT/t_perturb.o" $PORT $REFOBJ -o "$OUT/t_units.exe" ;;
        t_stages)
            [ -z "$REFOBJ" ] && ref_objs
            $CXX -static -I"$FIN" -I"$REF/src" -I"$REF" "$HERE/t_stages.cpp" $PORT $REFOBJ -o "$OUT/t_stages.exe" ;;
        *) echo "unknown target $t"; exit 2 ;;
    esac
    echo "built $OUT/$t.exe"
done
