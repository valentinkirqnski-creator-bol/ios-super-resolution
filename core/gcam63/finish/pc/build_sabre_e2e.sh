#!/usr/bin/env bash
# Builds pc/t_sabre_e2e.exe: the SABRE 6.3 engine (core/gcam63/sabre, PC shim device from tools/gcam63_sabre) + the
# finishing port + the glue, in the app's call order (prepare_finish_meta before the engine). Same flags as
# tools/gcam63_sabre/build.sh (whose sources it compiles, read-only).
#   GF63_OUT=<build dir> bash core/gcam63/finish/pc/build_sabre_e2e.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
FIN="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$FIN/../../.." && pwd)"
OUT="${GF63_OUT:-$HERE/build}"
TOOL="$ROOT/tools/gcam63_sabre"
SB="$ROOT/core/gcam63/sabre"
LIBRAW_DIR="${LIBRAW_DIR:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/vendor/LibRaw}"
LIBRAW_LIB="${LIBRAW_LIB:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/build_mfsr/libraw_mfsr.a}"
CXX="g++ -std=c++17 -O2 -w -pthread -D_USE_MATH_DEFINES -DLIBRAW_NODLL -mfma -ffp-contract=off"
mkdir -p "$OUT/sabre"
objs=""
c() { local src="$1" name="$2"; shift 2; $CXX "$@" -c "$src" -o "$OUT/sabre/$name.o"; objs="$objs $OUT/sabre/$name.o"; }
c "$SB/cpu/preproc.cpp" preproc
c "$SB/cpu/shot.cpp" shot
c "$SB/cpu/rawio.cpp" rawio -I"$LIBRAW_DIR"
c "$SB/cpu/unblocker.cpp" unblocker
c "$SB/cpu/noise_unb.cpp" noise_unb
c "$SB/cpu/stress.cpp" stress
c "$SB/cpu/resolve_demosaic.cpp" resolve_demosaic
c "$SB/sabre63_io.cpp" sabre63_io
c "$SB/sabre63_engine.cpp" sabre63_engine -mno-avx
c "$ROOT/core/gcam63_align.cpp" gcam63_align
c "$TOOL/shim_kernels.cpp" shim_kernels -mno-avx
c "$TOOL/shim_device.cpp" shim_device -mno-avx
c "$SB/sabre63_finish_glue.cpp" sabre63_finish_glue
for s in gf63_lib gf63_params gf63_tables gf63_jpeg gf63_pipeline gf63_finish gf63_cpu; do
    g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -mfma -pthread -w -I"$FIN" -c "$FIN/$s.cpp" -o "$OUT/sabre/fin_$s.o"
    objs="$objs $OUT/sabre/fin_$s.o"
done
$CXX -static -I"$TOOL" "$HERE/t_sabre_e2e.cpp" $objs "$LIBRAW_LIB" -lws2_32 -o "$OUT/t_sabre_e2e.exe"
echo "built $OUT/t_sabre_e2e.exe"
