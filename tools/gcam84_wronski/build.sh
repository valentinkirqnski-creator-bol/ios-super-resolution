#!/usr/bin/env bash
# PC test of the Wronski merge on GCam 8.4 (core/gcam84/wronski). MinGW-w64 g++ (WinLibs UCRT) from Git Bash:
#     bash tools/gcam84_wronski/build.sh OUT_DIR
# OUT_DIR/test_wr84.exe = the app's SABRE 8.4 engine (PC mirror, ShimDevice84) + the Wronski module (CPU + its Metal
# kernels through msl_shim) + the ORIGINAL 88759c3 merge code (fetch_88759c3.py -> OUT_DIR/src88759c3, git show).
# One g++ call, no object files kept (disk). Every TU: -ffp-contract=off -mno-avx (no -mfma: std::fma = the exact libm
# fma, the same results as the app build's -mfma CPU stages).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${1:?OUT_DIR}"
LIBRAW_DIR="${LIBRAW_DIR:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/vendor/LibRaw}"
LIBRAW_LIB="${LIBRAW_LIB:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/build_mfsr/libraw_mfsr.a}"
export PATH=/c/Users/valen/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/mingw64/bin:$PATH
mkdir -p "$OUT"
python -I "$HERE/gen_metal_src.py" --check
python -I "$HERE/fetch_88759c3.py" "$OUT/src88759c3"
SB="$ROOT/core/gcam84/sabre"
g++ -std=c++17 -O2 -w -pthread -D_USE_MATH_DEFINES -DLIBRAW_NODLL -ffp-contract=off -fno-fast-math -mno-avx -static \
  -I"$LIBRAW_DIR" -I"$OUT/src88759c3" \
  "$SB/cpu/rawio.cpp" "$SB/cpu/shot84.cpp" "$SB/cpu/mopt84.cpp" "$SB/cpu/gcam84_align.cpp" "$SB/cpu/stress84.cpp" \
  "$SB/cpu/unblocker84.cpp" "$SB/cpu/resolve84.cpp" "$SB/cpu/select84.cpp" "$SB/cpu/png84.cpp" "$SB/sabre84_io.cpp" \
  "$SB/sabre84_engine.cpp" "$ROOT/tools/gcam84_sabre/shim_kernels.cpp" "$ROOT/tools/gcam84_sabre/shim_device.cpp" \
  "$ROOT/core/gcam84/wronski/wr84_merge.cpp" "$HERE/wr84_shim_kernels.cpp" "$HERE/wr84_shim_device.cpp" \
  "$HERE/ref_88759c3.cpp" "$HERE/test_wr84.cpp" \
  "$LIBRAW_LIB" -lws2_32 -lpsapi -o "$OUT/test_wr84.exe"
echo "built $OUT/test_wr84.exe"
