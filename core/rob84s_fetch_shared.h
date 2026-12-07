// rob84s_fetch_shared.h - the merge's read of the GCam-robustness frame weight (Config::rob84s_mask_uv), exactly as the
// SABRE replica's merge shader reads its dilated weight: sb84_sample_u8(dil, QW, QH, tc_x, tc_y) of
// core/gcam84/sabre/gpu/sb84_passes.h, where tc = the GPU's fragment texture coordinate of the output pixel
// (gpu::frag_tc), the coordinate is the GPU's 8-bit fixed point (sb84_fixcoord), the four unorm8 codes are combined
// with the integer bilinear rule (sb84_unorm_q) and the result is the replica's measured filtered-unorm8 value.
// Integer arithmetic and a table lookup only, so it is exact under fast math too. Dual-language: merge.cpp (C++) and
// HHSRKernels.metal (MSL).
//
// Buffer r: the mask, QH x QW floats (code / 255), followed by rob84s::merge_tail(OW, OH):
//   r[QW*QH + 0] = OW, r[QW*QH + 1] = OH            output grid
//   r[QW*QH + 2 ...]          65281 floats          filtered unorm8 value of q (the replica's UNORM8 table)
//   then OW floats, then OH floats                  fixed-point coordinate q = i0 * 256 + k of each output column / row
//                                                   (sb84_fixcoord(frag_tc(x, OW), QW)), stored as exact floats
#pragma once

#if defined(__METAL_VERSION__)
#define ROB84S_DEV device const
#define ROB84S_INLINE inline
#else
#define ROB84S_DEV const
#define ROB84S_INLINE inline
#endif

#define ROB84S_UNORM8_N 65281

ROB84S_INLINE int rob84s_code(ROB84S_DEV float *r, int QW, int QH, int x, int y) {
    x = x < 0 ? 0 : (x > QW - 1 ? QW - 1 : x);
    y = y < 0 ? 0 : (y > QH - 1 ? QH - 1 : y);
    return (int)(r[y * QW + x] * 255.0f + 0.5f);
}

// the frame weight at output pixel (x, y)
ROB84S_INLINE float rob84s_fetch(ROB84S_DEV float *r, int QW, int QH, int x, int y) {
    const int base = QW * QH;
    const int OW = (int)r[base], OH = (int)r[base + 1];
    ROB84S_DEV float *tab = r + base + 2;
    ROB84S_DEV float *xq = tab + ROB84S_UNORM8_N;
    ROB84S_DEV float *yq = xq + OW;
    x = x < 0 ? 0 : (x > OW - 1 ? OW - 1 : x);
    y = y < 0 ? 0 : (y > OH - 1 ? OH - 1 : y);
    const int qx = (int)xq[x], qy = (int)yq[y];
    const int i0 = qx >> 8, kx = qx & 255, j0 = qy >> 8, ky = qy & 255;
    const int na = rob84s_code(r, QW, QH, i0, j0), nb = rob84s_code(r, QW, QH, i0 + 1, j0);
    const int nc = rob84s_code(r, QW, QH, i0, j0 + 1), nd = rob84s_code(r, QW, QH, i0 + 1, j0 + 1);
    // sb84_unorm_q(na, nb, nc, nd, kx, ky, 8): exact weighted sum (< 2^24), round to nearest even at 8 fractional bits
    const int Sx = (na * (256 - kx) + nb * kx) * (256 - ky) + (nc * (256 - kx) + nd * kx) * ky;
    int q = Sx >> 8;
    const int rem = Sx - (q << 8);
    if (rem > 128 || (rem == 128 && (q & 1) != 0)) q++;
    return tab[q];
}
