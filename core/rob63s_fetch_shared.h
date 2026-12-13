// rob63s_fetch_shared.h - the merge's read of the RCam-robustness frame weight (Config::rob63s_mask_uv), exactly as
// RCam 6.3.017's merge shader reads the dilated weight: sb_sample_u8(alu, dil, GW, GH, tc_x, tc_y) of
// core/rcam63/mfm/gpu/sb_passes.h (sb_merge_pixel's frame weight), where tc = the GPU's fragment texture coordinate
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
//   with RCam 6.3's aligner (Config::rcam63_align_enabled; per frame, rob63s::texel_tail) then OW floats, then OH floats:
//                                                   the flow-texture texel column / row RCam 6.3's merge shader reads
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

// RCam 6.3's aligner (the texel tables above, t = the tail): the flow texel of output column x / row y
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

// Debug ("Save Debug Data", Config::rob63s_dump_dir; PC: ROB63S_FETCH_HASH): the merge's fetch per output row as three
// FNV-1a 64-bit hashes over the float bits of the frame weight, dx and dy (raw px) at x = 0 .. OW - 1, so the phone's
// Metal merge and the PC's CPU merge can be compared without writing 0.5 GB per frame. h = (h ^ bits) * prime.
#if defined(__METAL_VERSION__)
typedef ulong rob63s_u64;
ROB63S_INLINE rob63s_u64 rob63s_fnv(rob63s_u64 h, float v) {
    return (h ^ (rob63s_u64)as_type<uint>(v)) * ((((rob63s_u64)0x100u) << 32) | (rob63s_u64)0x1b3u);
}
#else
typedef unsigned long long rob63s_u64;
ROB63S_INLINE rob63s_u64 rob63s_fnv(rob63s_u64 h, float v) {
    unsigned int u;
    __builtin_memcpy(&u, &v, 4);
    return (h ^ (rob63s_u64)u) * ((((rob63s_u64)0x100u) << 32) | (rob63s_u64)0x1b3u);
}
#endif
#define ROB63S_FNV_INIT ((((rob63s_u64)0xcbf29ce4u) << 32) | (rob63s_u64)0x84222325u)

// One output row of the debug fetch probe: what merge_comp_contrib reads at output row hr_i with rob_output_res == 2 and
// rcam_texel -- r = the mask (rob_h x rob_w) + its tail + the frame's texel tables (as acquire_frame_gpu uploads it),
// flow = the FlowField's dx, dy per texel (raw px) -- hashed into h[0..2] (weight, dx, dy). Metal: merge_fetch_probe;
// PC: merge.cpp ROB63S_PROBE_EMU, on a buffer built the same way.
#if defined(__METAL_VERSION__)
#define ROB63S_THREAD thread
#else
#define ROB63S_THREAD
#endif
ROB63S_INLINE void rob63s_probe_row(ROB63S_DEV float *flow, ROB63S_DEV float *r, int rob_w, int rob_h, int flow_nx,
                                    int hr_i, ROB63S_THREAD rob63s_u64 *h) {
    ROB63S_DEV float *t63 = r + rob_w * rob_h;
    const int OW = (int)t63[0];
    const int py = rob63s_texel_y(t63, hr_i);
    h[0] = ROB63S_FNV_INIT;
    h[1] = ROB63S_FNV_INIT;
    h[2] = ROB63S_FNV_INIT;
    for (int hr_j = 0; hr_j < OW; ++hr_j) {
        const int px = rob63s_texel_x(t63, hr_j);
        const float flowx = flow[(py * flow_nx + px) * 2 + 0];
        const float flowy = flow[(py * flow_nx + px) * 2 + 1];
        const float w = rob63s_fetch(r, rob_w, rob_h, hr_j, hr_i);
        h[0] = rob63s_fnv(h[0], w);
        h[1] = rob63s_fnv(h[1], flowx);
        h[2] = rob63s_fnv(h[2], flowy);
    }
}
