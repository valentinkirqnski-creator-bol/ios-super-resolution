// rob63s_fetch_shared.h - the merge's read of the GCam-robustness frame weight (Config::rob63s_mask_uv), exactly as
// GCam 6.3.017's merge shader reads the dilated weight: sb_sample_u8(alu, dil, GW, GH, tc_x, tc_y) of
// core/gcam63/sabre/gpu/sb_passes.h (sb_merge_pixel's frame weight), where tc = the GPU's fragment texture coordinate
// of the output pixel (gpu::frag_tc), the coordinate is the GPU's 8-bit fixed point (sb_fixcoord), the four unorm8
// codes are combined with the integer bilinear rule (sb_unorm_q, 8 fractional bits, round to nearest even) and the
// result is the measured filtered-unorm8 value (the ALU blob's SB_ALU_UNORM8 table). Integer arithmetic and a table
// lookup only, so it is exact under fast math too. Dual-language: merge.cpp (C++) and HHSRKernels.metal (MSL).
//
// Buffer r: the mask, GH x GW floats (code / 255), followed by rob63s::merge_tail(OW, OH):
//   r[GW*GH + 0] = OW, r[GW*GH + 1] = OH            output grid
//   r[GW*GH + 2 ...]          65281 floats          filtered unorm8 value of q (SB_ALU_UNORM8)
//   then OW floats, then OH floats                  fixed-point coordinate q = i0 * 256 + k of each output column / row
//                                                   (sb_fixcoord(frag_tc(x, OW), GW)), stored as exact floats
//   with GCam 6.3's aligner (Config::gcam63_align_enabled; per frame, rob63s::texel_tail) then OW floats, then OH floats:
//                                                   the flow-texture texel column / row GCam 6.3's merge shader reads
//                                                   at each output column / row through THIS frame's flow_scale_offset
//                                                   (its grid jitter; sb_merge_pixel:
//                                                   sb_nearest_index(sb_mad(frag_tc(x, OW), fso.x, fso.z), tw), y alike)
#pragma once

#if defined(__METAL_VERSION__)
#define ROB63S_DEV device const
#define ROB63S_INLINE inline
#else
#define ROB63S_DEV const
#define ROB63S_INLINE inline
#endif

#define ROB63S_UNORM8_N 65281

ROB63S_INLINE int rob63s_code(ROB63S_DEV float *r, int GW, int GH, int x, int y) {
    x = x < 0 ? 0 : (x > GW - 1 ? GW - 1 : x);
    y = y < 0 ? 0 : (y > GH - 1 ? GH - 1 : y);
    return (int)(r[y * GW + x] * 255.0f + 0.5f);
}

// the frame weight at output pixel (x, y); m = the mask (GH x GW), t = the tail (merge_tail) -- one buffer on the GPU
// (t = m + GW * GH), two on the CPU (no copy of the mask)
ROB63S_INLINE float rob63s_fetch_mt(ROB63S_DEV float *m, ROB63S_DEV float *t, int GW, int GH, int x, int y) {
    const int OW = (int)t[0], OH = (int)t[1];
    ROB63S_DEV float *tab = t + 2;
    ROB63S_DEV float *xq = tab + ROB63S_UNORM8_N;
    ROB63S_DEV float *yq = xq + OW;
    x = x < 0 ? 0 : (x > OW - 1 ? OW - 1 : x);
    y = y < 0 ? 0 : (y > OH - 1 ? OH - 1 : y);
    const int qx = (int)xq[x], qy = (int)yq[y];
    // floor division by 256 / remainder (qx, qy >= -128: arithmetic shift and mask, as sb_fixcoord's i0 = q >> 8)
    const int i0 = qx >> 8, kx = qx & 255, j0 = qy >> 8, ky = qy & 255;
    // sb_unorm_q(na = (i0, j0), nb = (i0 + 1, j0), nc = (i0, j0 + 1), nd = (i0 + 1, j0 + 1), kx, ky, 8)
    const int na = rob63s_code(m, GW, GH, i0, j0), nb = rob63s_code(m, GW, GH, i0 + 1, j0);
    const int nc = rob63s_code(m, GW, GH, i0, j0 + 1), nd = rob63s_code(m, GW, GH, i0 + 1, j0 + 1);
    // exact weighted sum (< 2^24), round to nearest even at 8 fractional bits
    const int Sx = (na * (256 - kx) + nb * kx) * (256 - ky) + (nc * (256 - kx) + nd * kx) * ky;
    int q = Sx >> 8;
    const int rem = Sx - (q << 8);
    if (rem > 128 || (rem == 128 && (q & 1) != 0)) q++;
    return tab[q];
}
ROB63S_INLINE float rob63s_fetch(ROB63S_DEV float *r, int GW, int GH, int x, int y) {
    return rob63s_fetch_mt(r, r + GW * GH, GW, GH, x, y);
}

// GCam 6.3's aligner (the texel tables above, t = the tail): the flow texel of output column x / row y
ROB63S_INLINE int rob63s_texel_x(ROB63S_DEV float *t, int x) {
    const int OW = (int)t[0], OH = (int)t[1];
    x = x < 0 ? 0 : (x > OW - 1 ? OW - 1 : x);
    return (int)t[2 + ROB63S_UNORM8_N + OW + OH + x];
}
ROB63S_INLINE int rob63s_texel_y(ROB63S_DEV float *t, int y) {
    const int OW = (int)t[0], OH = (int)t[1];
    y = y < 0 ? 0 : (y > OH - 1 ? OH - 1 : y);
    return (int)t[2 + ROB63S_UNORM8_N + 2 * OW + OH + y];
}
