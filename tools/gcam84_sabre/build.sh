#!/usr/bin/env bash
# PC mirror of the app's GCam 8.4.167 SABRE engine (core/gcam84/sabre). MinGW-w64 g++ (WinLibs UCRT) from Git Bash:
#     bash tools/gcam84_sabre/build.sh [OUT_DIR]
# Builds into OUT_DIR (default tools/gcam84_sabre/build, git-ignored):
#   sabre84_pc.exe        the engine + Sabre84Kernels.metal compiled as C++ through msl_shim (ShimDevice84)
#   make_alu_blob84.exe   builds the inflated ALU blob from the reference's gpu_tables and proves the ALU model
#                         (needs C:/Users/valen/gcam84_repro/sabre/src for the reference gpu.h / npy.h, read-only)
#   sabre84_jpeg_pc.exe   engine -> core/gcam84/finish -> JPEG + DNG (only when core/gcam84/finish exists)
# ALU=1 also rebuilds Resources/gcam84/sabre84_alu.bin: make_alu_blob84 (exhaustive proofs, minutes) -> pack_alu84.py
# -> make_alu_blob84 --check (the packed file through the app's loader == a fresh build).
# Flags: every TU -ffp-contract=off (no a*b+c contraction). The CPU stages that use std::fma get -mfma (true fused
# multiply-add, as the reference build); the kernel / shim / engine TUs get -mno-avx: MinGW GCC spills ymm registers
# with aligned moves to 16-byte-aligned thread stacks (crash). Without -mfma std::fma is the (exact) libm fma.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${1:-$HERE/build}"
REF="${SABRE84_REPRO:-/c/Users/valen/gcam84_repro/sabre}"
LIBRAW_DIR="${LIBRAW_DIR:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/vendor/LibRaw}"
LIBRAW_LIB="${LIBRAW_LIB:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/build_mfsr/libraw_mfsr.a}"
export PATH=/c/Users/valen/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/mingw64/bin:$PATH
CXX="g++ -std=c++17 -O2 -w -pthread -D_USE_MATH_DEFINES -DLIBRAW_NODLL -ffp-contract=off"
SB="$ROOT/core/gcam84/sabre"
mkdir -p "$OUT"
# the Metal source the app compiles must be the files the shim compiles
python -I "$HERE/gen_metal_src.py" --check
objs=""
c() { local src="$1" name="$2"; shift 2; $CXX "$@" -c "$src" -o "$OUT/$name.o"; objs="$objs $OUT/$name.o"; }
c "$SB/cpu/rawio.cpp" rawio -I"$LIBRAW_DIR"
c "$SB/cpu/shot84.cpp" shot84 -mfma
c "$SB/cpu/mopt84.cpp" mopt84 -mfma
c "$SB/cpu/gcam84_align.cpp" gcam84_align -mfma
c "$SB/cpu/stress84.cpp" stress84
c "$SB/cpu/unblocker84.cpp" unblocker84 -mfma
c "$SB/cpu/alg6_84.cpp" alg6_84 -mno-avx
c "$SB/cpu/resolve84.cpp" resolve84 -mfma
c "$SB/cpu/select84.cpp" select84 -mfma
c "$SB/cpu/png84.cpp" png84
c "$SB/sabre84_io.cpp" sabre84_io
c "$SB/sabre84_engine.cpp" sabre84_engine -mno-avx
c "$HERE/shim_kernels.cpp" shim_kernels -mno-avx
c "$HERE/shim_device.cpp" shim_device -mno-avx
# the Wronski merge (core/gcam84/wronski) + its Metal kernels through msl_shim (EngineOptions::wronski, --wronski)
python -I "$ROOT/tools/gcam84_wronski/gen_metal_src.py" --check
c "$ROOT/core/gcam84/wronski/wr84_merge.cpp" wr84_merge -mno-avx
c "$ROOT/tools/gcam84_wronski/wr84_shim_kernels.cpp" wr84_shim_kernels -mno-avx
c "$ROOT/tools/gcam84_wronski/wr84_shim_device.cpp" wr84_shim_device -mno-avx
# "Alignment from 88759c3" (EngineOptions::align88, --align88): the old app's CPU alignment, vendored in core/legacy88
for l in l88_align l88_grey_pyramid l88_snr_tuning l88_bridge; do c "$ROOT/core/legacy88/$l.cpp" "$l"; done
$CXX -static -mno-avx "$HERE/sabre84_pc.cpp" $objs "$LIBRAW_LIB" -lws2_32 -lpsapi -o "$OUT/sabre84_pc.exe"
echo "built $OUT/sabre84_pc.exe"
# JPEG path end to end: the engine + the GCam 8.4 finishing port (core/gcam84/finish, its own flags; CPU)
FIN="${FIN84:-$ROOT/core/gcam84/finish}"   # FIN84: another copy of the finishing (same API), for tests
if [ -f "$FIN/f84_finish.h" ]; then
  fobjs=""
  for s in "$FIN"/*.cpp; do
    n="fin_$(basename "${s%.cpp}")"
    case "$n" in fin_finish84_cli) continue;; esac
    g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -pthread -w -I"$FIN" -c "$s" -o "$OUT/$n.o"   # the finishing's own flags
    fobjs="$fobjs $OUT/$n.o"
  done
  c "$SB/sabre84_finish_glue.cpp" sabre84_finish_glue -I"$FIN/../sabre"
  $CXX -static -mno-avx -I"$FIN/../sabre" "$HERE/sabre84_jpeg_pc.cpp" $objs $fobjs "$LIBRAW_LIB" -lws2_32 -lpsapi -o "$OUT/sabre84_jpeg_pc.exe"
  echo "built $OUT/sabre84_jpeg_pc.exe"
fi
if [ -d "$REF/src" ]; then
  $CXX -static -mno-avx -I"$REF/src" "$HERE/make_alu_blob84.cpp" -o "$OUT/make_alu_blob84.exe" && echo "built $OUT/make_alu_blob84.exe"
  if [ -n "$ALU" ]; then
    "$OUT/make_alu_blob84.exe" "$REF/gpu_tables" "$OUT/sabre84_alu.raw"
    python -I "$HERE/pack_alu84.py" "$OUT/sabre84_alu.raw" "$ROOT/Resources/gcam84/sabre84_alu.bin"
    rm -f "$OUT/sabre84_alu.raw"
    "$OUT/make_alu_blob84.exe" --check "$ROOT/Resources/gcam84/sabre84_alu.bin" "$REF/gpu_tables"
  fi
fi
