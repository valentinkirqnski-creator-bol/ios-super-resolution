#!/usr/bin/env bash
# PC build of the GCam 8.4 robustness port for 88759c3 (core/gcam84/rob88) with MinGW-w64 g++ (WinLibs UCRT), Git Bash:
#     bash tools/gcam84_rob88/build.sh OUT_DIR [orig]
#   test_rob84_exact.exe   rob88::Burst84 vs sabre84.exe --dump (same raw, same 8.4 flow): masks bit-identical
#   run88.exe              the whole 88759c3 pipeline (DNG burst -> DNG), harness run88.cpp (toggles via env)
# Flags: one -std for every TU (gnu++17; mixing c++17 / gnu++17 corrupts the heap on MinGW), -ffp-contract=off for
# the 8.4 code (bit-exactness), -mno-avx for TUs with the sb84 kernels (MinGW spills ymm to 16-byte stacks), -static.
# The pipeline's Apple-only TUs (prof.mm, debug_utils.mm, robustness_nn.mm, metal) are replaced by PC stubs
# (STUBS dir: platform_stubs.cpp + stubs2.cpp of the earlier 88759c3 harness).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${SRC_ROOT:-$(cd "$HERE/../.." && pwd)}"   # SRC_ROOT: build another tree (the pristine 88759c3, mode orig)
OUT="${1:?OUT_DIR}"
LIBRAW="${LIBRAW_DIR:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/vendor/LibRaw}"
STUBS="${STUBS:?STUBS dir with platform_stubs.cpp / stubs2.cpp}"
export PATH=/c/Users/valen/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/mingw64/bin:$PATH
C="$ROOT/core"
F="-std=gnu++17 -O2 -w -fopenmp -DHAVE_LIBRAW=1 -I$STUBS -I$LIBRAW -I$LIBRAW/libraw -I$C"
mkdir -p "$OUT/obj"
pids=""
cc() { local src="$1" name="$2"; shift 2; g++ $F "$@" -c "$src" -o "$OUT/obj/$name.o" 2> "$OUT/obj/$name.err" & pids="$pids $!"; }
PIPE="frame_gate align burst_consensus cref d3d11_merge dng_writer fb_confidence feat_metric finish_hdr flow_consensus global_homography grey_pyramid hfnn isa_prealign kernels ljpeg mann merge pipeline pipeline_paths preset_lut raw_io ref_demosaic render_isp robustness snr_tuning structure_map tuning_json"
for f in ${FILES:-$PIPE}; do cc "$C/$f.cpp" "$f"; done
if [ "${2:-}" != "orig" ]; then
  SB="$C/gcam84/sabre"
  cc "$SB/cpu/shot84.cpp" shot84 -ffp-contract=off -mfma
  cc "$SB/cpu/mopt84.cpp" mopt84 -ffp-contract=off -mfma
  cc "$SB/cpu/gcam84_align.cpp" gcam84_align -ffp-contract=off -mfma
  cc "$SB/cpu/unblocker84.cpp" unblocker84 -ffp-contract=off -mfma
  cc "$SB/cpu/png84.cpp" png84 -ffp-contract=off
  cc "$SB/sabre84_libimport.cpp" sabre84_libimport -ffp-contract=off
  cc "$C/gcam84/rob88/rob84_88.cpp" rob84_88 -ffp-contract=off -mno-avx
fi
cc "$STUBS/platform_stubs.cpp" platform_stubs
cc "$STUBS/stubs2.cpp" stubs2
if [ "${2:-}" != "orig" ]; then cc "$HERE/run88.cpp" run88_main -DROB84; else cc "$HERE/run88.cpp" run88_main; fi
[ "${2:-}" != "orig" ] && cc "$HERE/test_rob84_exact.cpp" test_main
for p in $pids; do wait $p || true; done
for e in "$OUT"/obj/*.err; do [ -s "$e" ] && { echo "== $e"; head -12 "$e"; }; done
objs=$(ls "$OUT"/obj/*.o | grep -v -e run88_main.o -e test_main.o)
g++ -O2 -fopenmp -o "$OUT/run88.exe" $objs "$OUT/obj/run88_main.o" "$LIBRAW/lib/libraw.a" -static -ld3d11 -ld3dcompiler -ldxgi -lws2_32
[ "${2:-}" != "orig" ] && g++ -O2 -fopenmp -o "$OUT/test_rob84_exact.exe" $objs "$OUT/obj/test_main.o" "$LIBRAW/lib/libraw.a" -static -ld3d11 -ld3dcompiler -ldxgi -lws2_32
echo "built $OUT"
