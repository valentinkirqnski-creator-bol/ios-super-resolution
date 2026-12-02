#!/usr/bin/env bash
# PC parity harness of core/wronski (Wronski et al. + unblocker port). MinGW-w64 g++ (UCRT, WinLibs 16)
# from Git Bash:
#     LIBRAW_DIR=<dir with libraw/libraw.h> LIBRAW_LIB=<libraw static .a> bash tools/wronski/build.sh [targets]
# Defaults point at this machine's copies (repo vendor/LibRaw + build_mfsr/libraw_mfsr.a, built with
# -std=c++17: every TU here uses the same -std, and -static, or MinGW crashes with heap corruption).
# Targets (default: test_burst test_unblocker): test_burst (DNG burst end to end: --backend cpu =
# process_burst + CpuBackend, --backend gpu = the Metal orchestration core/wronski/wr_gpu_burst.h on
# ShimGpu, i.e. WronskiKernels.metal run on the CPU in the Metal command order), test_unblocker,
# test_reject, test_shaders, test_prep, test_noise, test_align, test_align_stages, test_io.
# Objects / executables go to tools/wronski/build/.
#
# The Metal kernels are run on the CPU through msl_shim: shim_kernels.cpp compiles
# core/wronski/WronskiKernels.metal as C++ against msl_shim/metal_stdlib (functional textures and
# samplers) -- this type-checks the .metal source and lets test_burst --backend gpu run it.
#
# Reference data: tools/wronski/ref_unblocker_run.py with the package runtime, e.g.
#   Downloads/wronskietalplusunblocker_pc/runtime/Scripts/python.exe -I tools/wronski/ref_unblocker_run.py
#       C:/Users/valen/Downloads/burst12 <out_dir> <noise_lut.npz> 2
# then
#   tools/wronski/build/test_burst.exe C:/Users/valen/Downloads/burst12 Resources/wronski/wr_noise_draws.bin
#       --scale 2 --backend cpu --ref-out <out_dir>/final.npy --ref-acc <out_dir>/acc_cfa.npy --save <cpu>
#   (GPU orchestration vs CPU path, bit-identical expected:)
#   tools/wronski/build/test_burst.exe ... --scale 2 --backend gpu --ref-out <cpu>_out.npy --ref-acc <cpu>_acc.npy
#       [--maxbuf 37 (many num/den bands)] [--slots 1] [--up2 (synthetic 48 MP)] [--prewhiten g0,g1,g2,g3]
#   Robustness model: --model sabre (default, SABRE 6.3) | wronski (upstream parity); --lut prints the SABRE
#   noise LUT; --dump <dir> (cpu) writes dil_k / rej_k / es_k / unb / guide_ref / final .npy and per-frame
#   stats; --no-edge-shift turns the SABRE edge-shift test off.
#   --no-gcam-align (default on: the GCam 6.3 aligner, CPU path only), --no-expo (exposure match), --tune /
#   --green-ratio r / --dilate-div d (non-default SABRE values), --check-flow <dir> (flow vs GCam flowtex_upload*.f32.npy).
#   tools/wronski/build/test_unblocker.exe <out_dir> <alpha_G1> <alpha_G2> <beta_G1> <beta_G2>
# (pass Windows paths, C:/..., to the executables).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WR="$ROOT/core/wronski"
OUT="$HERE/build"
VENDOR_DEFAULT="/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/vendor/LibRaw"
LIBRAW_DIR="${LIBRAW_DIR:-$VENDOR_DEFAULT}"
LIBRAW_LIB="${LIBRAW_LIB:-/c/Users/valen/Downloads/ios-super-resolution-1d39c2446f8978fdc5caedcd5b52a6d6bc746a85/build_mfsr/libraw_mfsr.a}"
CXX="g++ -std=c++17 -O2 -w -pthread -D_USE_MATH_DEFINES -DLIBRAW_NODLL"
mkdir -p "$OUT"
TARGETS="${*:-test_burst test_unblocker}"

obj() {   # obj <src> <name> [flags]
    local src="$1" name="$2"; shift 2
    if [ ! -f "$OUT/$name.o" ] || [ "$src" -nt "$OUT/$name.o" ] || [ -n "$FORCE" ]; then
        $CXX "$@" -c "$src" -o "$OUT/$name.o"
    fi
}
# every port TU is rebuilt (headers change together)
FORCE=1
obj "$WR/wr_align.cpp" wr_align
obj "$WR/wr_prep.cpp" wr_prep
obj "$WR/wr_noise.cpp" wr_noise
obj "$WR/wr_shaders_cpu.cpp" wr_shaders_cpu
obj "$WR/wr_pipeline.cpp" wr_pipeline
obj "$WR/wr_io.cpp" wr_io -I"$LIBRAW_DIR"
obj "$HERE/shim_kernels.cpp" shim_kernels -I"$HERE/msl_shim" -I"$WR"
# the GCam 6.3 aligner: true fused fmaf and no contraction (bit-exact vs GCam)
obj "$ROOT/core/gcam63_align.cpp" gcam63_align -mfma -ffp-contract=off
PORT="$OUT/wr_align.o $OUT/wr_prep.o $OUT/wr_noise.o $OUT/wr_shaders_cpu.o $OUT/wr_pipeline.o $OUT/gcam63_align.o"
for t in $TARGETS; do
    case "$t" in
        test_burst) $CXX -static "$HERE/test_burst.cpp" $PORT "$OUT/wr_io.o" "$OUT/shim_kernels.o" "$LIBRAW_LIB" -lws2_32 -o "$OUT/test_burst.exe" ;;
        test_io)    $CXX -static "$HERE/test_io.cpp" $PORT "$OUT/wr_io.o" "$LIBRAW_LIB" -lws2_32 -o "$OUT/test_io.exe" ;;
        *)          $CXX -static "$HERE/$t.cpp" $PORT -o "$OUT/$t.exe" ;;
    esac
    echo "built $OUT/$t.exe"
done
