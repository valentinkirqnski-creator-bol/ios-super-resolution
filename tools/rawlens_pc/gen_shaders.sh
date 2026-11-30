#!/usr/bin/env bash
# Regenerates core/rawlens/lkrl/gen/*.inc (SPIR-V as numeric C arrays, included by lkrl_gpu.cpp)
# from the GLSL in core/rawlens/{lkrl,srp}/shaders, exactly as RawLens's lkr-lite CMakeLists does.
# GLSLC: glslc from the Android NDK shader-tools or the Vulkan SDK.
set -euo pipefail
RL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../core/rawlens" && pwd)"
GLSLC="${GLSLC:-glslc}"
L="$RL/lkrl/shaders"; G="$RL/lkrl/gen"; mkdir -p "$G"
c() { "$GLSLC" --target-env=vulkan1.1 -fshader-stage=compute -O -mfmt=num "$@"; }
for sh in resid werr wavg wminh wminv adj nes ne_apply ne_zupd zupd jac jacblk upfine rescue_e rescue_apply solveblk local_search gstats wguide wvalid lkfit hyb adj_wg fin edgeshift cdupd cdrow le_tensor le_blur le_apply dln_apply axn_apply gcf_apply canc_apply rcd_start prior_conv phase_fft phase_cross; do
  c -I "$L" -o "$G/$sh.inc" "$L/$sh.comp"
done
for sc in 1 2; do c -DADJ_SCALE=$sc -I "$L" -o "$G/adj_s$sc.inc" "$L/adj.comp"; done
c -DCUBIC -I "$L" -I "$L/lkr" -o "$G/adj_cubic.inc" "$L/adj_cubic.comp"
c -DCUBIC -I "$L" -I "$L/lkr" -o "$G/jac_cubic.inc" "$L/jac.comp"
c -DCUBIC -I "$L" -I "$L/lkr" -o "$G/jacblk_cubic.inc" "$L/jacblk.comp"
c -DCUBIC -I "$L" -I "$L/lkr" -o "$G/lkr_resid_cubic.inc" "$L/lkr/resid.comp"
for sh in resid weight_tdet weight_th weight_t weight_tv weight_td weight_guide weight_minh weight_min dct_x_y dct_x_u dct_x_v dct_yuv dct_xo_y dct_xo_u dct_xo_v; do
  c -I "$L/lkr" -o "$G/lkr_$sh.inc" "$L/lkr/$sh.comp"
done
c -o "$G/srp_align.inc" "$RL/srp/shaders/align.comp"
echo "regenerated $(ls "$G" | wc -l) modules in $G"
