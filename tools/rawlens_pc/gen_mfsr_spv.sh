#!/usr/bin/env bash
# Compiles every SPIR-V module the RawLens MFSR port (core/rawlens/mfsr) loads into
# core/rawlens/srp/spv/<name>.spv, exactly as RawLens tools/sr-pipeline/host/CMakeLists.txt does
# (glslangValidator -V [-DX] -o out in; here glslc [-DX] -o out in, no other flags, which is
# what the RawLens desktop build used): plain modules, the -DSRP_HALF "_h" fp16-storage twins
# and the -DSRP_HALF_ACC "_a" packed-accumulator twins.
# GLSLC: glslc from the Android NDK shader-tools or the Vulkan SDK.
set -euo pipefail
RL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../core/rawlens" && pwd)"
GLSLC="${GLSLC:-glslc}"
SH="$RL/srp/shaders"; OUT="$RL/srp/spv"; mkdir -p "$OUT"
PLAIN="raw_image colour_diff kern_pre kern_cov ref_stats ref_hf motion_field rob_means rob_test rob_window
  unblocker noise_acc_img grey_fir_img green_gather merge_app merge_app_ref mfsr_finish mfsr_divide img_dump
  pyr_img hess_img flow_up align_l2_img align_l2_tie align_l2_tie64 align_l1_img align_l1_tie ica_img
  rexture_fit noise_even ca_warp green_normal_resident"
HALF="rob_means kern_cov ref_stats ref_hf rob_test rob_window kern_pre raw_image"
ACC="merge_app merge_app_ref mfsr_divide"
n=0
for s in $PLAIN; do "$GLSLC" -o "$OUT/$s.spv" "$SH/$s.comp"; n=$((n+1)); done
for s in $HALF; do "$GLSLC" -DSRP_HALF -o "$OUT/${s}_h.spv" "$SH/$s.comp"; n=$((n+1)); done
for s in $ACC; do "$GLSLC" -DSRP_HALF_ACC -o "$OUT/${s}_a.spv" "$SH/$s.comp"; n=$((n+1)); done
echo "compiled $n modules into $OUT"
