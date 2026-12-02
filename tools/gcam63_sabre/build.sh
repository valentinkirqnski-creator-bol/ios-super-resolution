#!/usr/bin/env bash
# PC mirror of the app's GCam 6.3 SABRE engine (core/gcam63/sabre). MinGW-w64 g++ (WinLibs UCRT) from Git Bash:
#     bash tools/gcam63_sabre/build.sh [OUT_DIR]
# Builds into OUT_DIR (default tools/gcam63_sabre/build):
#   sabre63_pc.exe     the engine + Sabre63Kernels.metal compiled as C++ through msl_shim (ShimDevice)
#   make_alu_blob.exe  builds Resources/gcam63/sabre63_alu.bin from the reference's gpu_tables and proves the ALU model
#                      exhaustively (needs scratchpad/sabre63_repro/src for the reference gpu.h, read-only)
#   gen_noise_z.exe    regenerates core/gcam63/sabre/cpu/noise_z.h
# Every TU: -ffp-contract=off (no a*b+c contraction) and -mfma (true std::fma for the aligner / resolve).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${1:-$HERE/build}"
REF="${SABRE63_REPRO:-/c/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/sabre63_repro}"
LIBRAW_DIR="${LIBRAW_DIR:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/vendor/LibRaw}"
LIBRAW_LIB="${LIBRAW_LIB:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/build_mfsr/libraw_mfsr.a}"
export PATH=/c/Users/valen/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/mingw64/bin:$PATH
CXX="g++ -std=c++17 -O2 -w -pthread -D_USE_MATH_DEFINES -DLIBRAW_NODLL -mfma -ffp-contract=off"
SB="$ROOT/core/gcam63/sabre"
mkdir -p "$OUT"
# the Metal source the app compiles must be the files the shim compiles
python -I "$HERE/gen_metal_src.py" --check
objs=""
c() { local src="$1" name="$2"; shift 2; $CXX "$@" -c "$src" -o "$OUT/$name.o"; objs="$objs $OUT/$name.o"; }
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
# no -mfma (AVX) in the threaded kernel TUs: MinGW GCC spills ymm registers with aligned moves to 16-byte-aligned
# thread stacks (crash); these TUs need no fused multiply-add
c "$HERE/shim_kernels.cpp" shim_kernels -mno-avx
c "$HERE/shim_device.cpp" shim_device -mno-avx
$CXX -static "$HERE/sabre63_pc.cpp" $objs "$LIBRAW_LIB" -lws2_32 -o "$OUT/sabre63_pc.exe"
echo "built $OUT/sabre63_pc.exe"
$CXX -static -mno-avx "$HERE/probe_merge.cpp" $objs "$LIBRAW_LIB" -lws2_32 -o "$OUT/probe_merge.exe"
# JPEG path end to end: the engine + the GCam 6.3 finishing port (core/gcam63/finish, its own flags; CPU backend)
FIN="$ROOT/core/gcam63/finish"
if [ -f "$FIN/gf63_finish.h" ]; then
  fobjs=""
  for s in gf63_lib gf63_params gf63_tables gf63_jpeg gf63_pipeline gf63_finish gf63_cpu; do
    g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -mfma -pthread -w -I"$FIN" -c "$FIN/$s.cpp" -o "$OUT/fin_$s.o"
    fobjs="$fobjs $OUT/fin_$s.o"
  done
  c "$SB/sabre63_finish_glue.cpp" sabre63_finish_glue
  $CXX -static "$HERE/sabre63_jpeg_pc.cpp" $objs $fobjs "$LIBRAW_LIB" -lws2_32 -o "$OUT/sabre63_jpeg_pc.exe"
  echo "built $OUT/sabre63_jpeg_pc.exe"
fi
if [ -d "$REF/src" ]; then
  $CXX -static -I"$REF/src" "$HERE/make_alu_blob.cpp" -o "$OUT/make_alu_blob.exe" && echo "built $OUT/make_alu_blob.exe"
fi
$CXX -static "$HERE/gen_noise_z.cpp" -o "$OUT/gen_noise_z.exe" && echo "built $OUT/gen_noise_z.exe"
# regenerates core/gcam63/sabre/cpu/stress_logf_hard.h (the stress test's logf hard cases; Windows: the UCRT log)
$CXX -static "$HERE/gen_logf_hard.cpp" -o "$OUT/gen_logf_hard.exe" && echo "built $OUT/gen_logf_hard.exe"
