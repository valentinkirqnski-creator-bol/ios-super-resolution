// l88_kernels.metal - the Metal kernels of commit 88759c3's on-device alignment (raw decode, align_metal and the
// per-level Metal entry points), for the GCam 8.4 app's "Alignment from 88759c3" option (Config::gcam84_align88, NOT
// Google's).
//
// Vendored verbatim from 88759c3 core/HHSRKernels.metal, lines
//   19-47, 970-973, 473-659, 3945-4200, 4202-4534, 4555-4593, 4598-4705;
// the ONLY change is the kernel names, which carry an l88_ prefix (so they cannot collide with any other kernel).
// Helpers and parameter structs keep their names; this file is its own translation unit.
//
// Built exactly as 88759c3 built HHSRKernels.metal: a build-time target source (project.yml) that Xcode compiles into
// the app's default.metallib with the project's default Metal compiler settings (88759c3 set no MTL_* option, nor does
// this project), so the kernels run in the same math mode they ran in on device in 88759c3. Loaded by
// l88_metal_gpu.mm (default.metallib). Not part of the GCam 8.4 SABRE / Wronski kernels, which are compiled at run
// time from source strings into their own libraries with fast math off.
//
// Kernels:
//   l88_raw16_to_float_bayer, l88_align_local_search_460, l88_ica_refine_tile, l88_pyr_conv_y,
//   l88_pyr_conv_x, l88_pyr_subsample, l88_align_sobel_x, l88_align_sobel_y,
//   l88_align_hessian, l88_lk_refine_fresh, l88_bm_subpixel_refine, l88_align_upscale_flow_bilinear,
//   l88_align_upscale_flow_460.

#include <metal_stdlib>
using namespace metal;

struct RawDecodeParams {
    // h, w are the OUTPUT (cropped) extent; src_y0/src_x0 are the crop origin in
    // the source plane. Both origins are forced even by the host, so the CFA
    // phase of the output matches the source and `site` below is the same colour
    // the uncropped decode would have read.
    uint h, w, stride_shorts, _pad0;
    float4 black;
    float4 denom;
    float4 wb;
    uint src_y0, src_x0, _pad1, _pad2;
};

kernel void l88_raw16_to_float_bayer(device const ushort* raw [[buffer(0)]],
                                 device float* out [[buffer(1)]],
                                 constant RawDecodeParams& p [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    uint site = ((gid.y & 1u) << 1u) | (gid.x & 1u);
    ushort rawv = raw[(p.src_y0 + gid.y) * p.stride_shorts + (p.src_x0 + gid.x)];
    // GCam ExtractBayer parity: +1e-4 on the SENSOR value before the (v-black)/denom
    // normalization and WB gain (a ~1e-7 floor in [0,1]) so nothing is exactly zero
    // before the guide sqrt/variance/division. Matches raw_io.cpp load_raw_dng (the
    // import/CPU path); applied here for the on-device capture GPU decode.
    float v = (float(rawv) + 1e-4f - p.black[site]) / p.denom[site];
    v *= p.wb[site];
    if (!isfinite(v)) v = 0.f;
    // No upper clip -- see load_raw_dng in raw_io.cpp.
    out[gid.y * p.w + gid.x] = max(v, 0.f);
}

// std::lround half-away-from-zero.
inline int lround_away(float x) {
    return (x >= 0.f) ? int(floor(x + 0.5f)) : int(ceil(x - 0.5f));
}

struct AlignLocalSearch460Params {
    uint ny, nx;
    int ts, R;
    int ref_h, ref_w, mov_h, mov_w;
    uint l1;
    float ambiguity_ratio;
    uint write_ambiguity;
    uint fallback_on_ambiguous;  // kunzmi: ambiguous -> keep seed, no shift
};

// One threadgroup per tile; threads split the candidate shifts.
//
// The previous form ran one thread per tile and looped every candidate serially,
// re-reading the whole reference tile from device memory (2R+1)^2 times. Here the
// reference tile is staged once in threadgroup memory and each candidate's SSD/SAD
// is still summed by a single thread in the original i-then-j order, so every
// `dist` is bit-identical. Candidates are visited in ascending index and accepted
// only on strict `<`, and the tree reduction breaks ties toward the lower index,
// which reproduces the original sdy-outer / sdx-inner first-minimum-wins scan.
//
// Threadgroup memory is supplied by the host: [0] = ts*ts floats for the tile,
// [1]/[2] = best float/int per lane, [3]/[4] = second-best float/int per lane.
// `lanes` must be a power of two (the host enforces this) for the tree
// reduction to cover every element.
kernel void l88_align_local_search_460(device const float* ref [[buffer(0)]],
                                   device const float* mov [[buffer(1)]],
                                   device float* flow [[buffer(2)]],
                                   constant AlignLocalSearch460Params& p [[buffer(3)]],
                                   device uint* ambiguity [[buffer(4)]],
                                   threadgroup float* ref_tile [[threadgroup(0)]],
                                   threadgroup float* red_dist [[threadgroup(1)]],
                                   threadgroup int* red_cand [[threadgroup(2)]],
                                   threadgroup float* red_second_dist [[threadgroup(3)]],
                                   threadgroup int* red_second_cand [[threadgroup(4)]],
                                   uint tile_id [[threadgroup_position_in_grid]],
                                   uint lane [[thread_position_in_threadgroup]],
                                   uint lanes [[threads_per_threadgroup]]) {
    // Uniform across the threadgroup, so every thread leaves together and the
    // barriers below stay well-formed.
    if (tile_id >= p.ny * p.nx) return;

    const int ts = p.ts;
    const int R = p.R;
    const int span = 2 * R + 1;
    const int ncand = span * span;
    const int kNone = 0x7FFFFFFF;

    const uint ty = tile_id / p.nx;
    const uint tx = tile_id % p.nx;
    const int ox = int(tx) * ts;
    const int oy = int(ty) * ts;
    const float local_fx = flow[tile_id * 2u + 0u];
    const float local_fy = flow[tile_id * 2u + 1u];

    // The original invalidated a candidate on its first out-of-bounds sample.
    // The sampled region is a full rectangle, so that is exactly rectangle
    // containment — testable up front without touching memory.
    const bool ref_in = (ox >= 0 && oy >= 0 &&
                         ox + ts <= p.ref_w && oy + ts <= p.ref_h);

    if (ref_in) {
        for (int k = int(lane); k < ts * ts; k += int(lanes)) {
            const int i = k / ts;
            const int j = k - i * ts;
            ref_tile[k] = ref[uint(oy + i) * uint(p.ref_w) + uint(ox + j)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_dist = INFINITY;
    float second_dist = INFINITY;
    int best_cand = kNone;
    int second_cand = kNone;

    if (ref_in) {
        // Round, do not truncate -- see block_match_level_direct_460 in
        // align.cpp. round() here matches std::lround: ties away from zero.
        const int ifx = int(round(local_fx));
        const int ify = int(round(local_fy));
        for (int c = int(lane); c < ncand; c += int(lanes)) {
            const int row = c / span;
            const int sdy = row - R;
            const int sdx = (c - row * span) - R;
            const int mx0 = ox + ifx + sdx;
            const int my0 = oy + ify + sdy;
            // Out-of-bounds candidates scored INFINITY and could never win a
            // strict `<`, so skipping them is equivalent.
            if (!(mx0 >= 0 && my0 >= 0 &&
                  mx0 + ts <= p.mov_w && my0 + ts <= p.mov_h))
                continue;

            float dist = 0.f;
            for (int i = 0; i < ts; ++i) {
                const uint mrow = uint(my0 + i) * uint(p.mov_w);
                const int trow = i * ts;
                for (int j = 0; j < ts; ++j) {
                    const float diff = ref_tile[trow + j] - mov[mrow + uint(mx0 + j)];
                    dist += (p.l1 != 0u) ? fabs(diff) : diff * diff;
                }
            }
            if (dist < best_dist) {
                second_dist = best_dist;
                second_cand = best_cand;
                best_dist = dist;
                best_cand = c;
            } else if (dist < second_dist) {
                second_dist = dist;
                second_cand = c;
            }
        }
    }

    red_dist[lane] = best_dist;
    red_cand[lane] = best_cand;
    red_second_dist[lane] = second_dist;
    red_second_cand[lane] = second_cand;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = lanes >> 1u; s > 0u; s >>= 1u) {
        if (lane < s) {
            float bd = red_dist[lane];
            int bc = red_cand[lane];
            float sd = red_second_dist[lane];
            int sc = red_second_cand[lane];

            const float od0 = red_dist[lane + s];
            const int oc0 = red_cand[lane + s];
            if (oc0 != kNone) {
                if (bc == kNone || od0 < bd || (od0 == bd && oc0 < bc)) {
                    sd = bd;
                    sc = bc;
                    bd = od0;
                    bc = oc0;
                } else if (oc0 != bc &&
                           (sc == kNone || od0 < sd || (od0 == sd && oc0 < sc))) {
                    sd = od0;
                    sc = oc0;
                }
            }

            const float od1 = red_second_dist[lane + s];
            const int oc1 = red_second_cand[lane + s];
            if (oc1 != kNone) {
                if (bc == kNone || od1 < bd || (od1 == bd && oc1 < bc)) {
                    sd = bd;
                    sc = bc;
                    bd = od1;
                    bc = oc1;
                } else if (oc1 != bc &&
                           (sc == kNone || od1 < sd || (od1 == sd && oc1 < sc))) {
                    sd = od1;
                    sc = oc1;
                }
            }
            red_dist[lane] = bd;
            red_cand[lane] = bc;
            red_second_dist[lane] = sd;
            red_second_cand[lane] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        const int c = red_cand[0];
        int sdx = 0, sdy = 0;   // no valid candidate -> unchanged flow, as before
        if (c != kNone) {
            const int row = c / span;
            sdy = row - R;
            sdx = (c - row * span) - R;
        }
        const float b = max(red_dist[0], 0.f);
        const float sec = max(red_second_dist[0], 0.f);
        const float denom = max(b, 1.0e-12f);
        const bool ambiguous =
            isfinite(b) && isfinite(sec) && (sec / denom) < p.ambiguity_ratio;
        if (p.fallback_on_ambiguous != 0u && ambiguous) {
            // ImageStackAlignator's rule: no precise shift determinable ->
            // apply NO shift; keep the upsampled previous-level seed.
            sdx = 0;
            sdy = 0;
        }
        flow[tile_id * 2u + 0u] = local_fx + float(sdx);
        flow[tile_id * 2u + 1u] = local_fy + float(sdy);
        if (p.write_ambiguity != 0u)
            ambiguity[tile_id] |= ambiguous ? 1u : 0u;
    }
}

struct IcaParams {
    uint ref_h, ref_w, mov_h, mov_w;
    uint ny, nx, ts, n_iter;
    uint clamp_edge; // 1 → ica_kernel_8 clamp; 0 → ica_kernel_16 zero-OOB
    float damp_ratio;  // LM damping toward this eigenvalue ratio; 0 disables
    float max_step;    // per-iteration displacement bound in px; 0 disables
    uint _pad0;        // 48 bytes for setBytes
};

inline float sample_mov(device const float* mov, int y, int x,
                        int H, int W, bool clamp_edge) {
    if (clamp_edge) {
        int yy = clamp(y, 0, H - 1);
        int xx = clamp(x, 0, W - 1);
        return mov[uint(yy) * uint(W) + uint(xx)];
    }
    if (y < 0 || y >= H || x < 0 || x >= W) return 0.f;
    return mov[uint(y) * uint(W) + uint(x)];
}

inline float bilinear_ica_metal(device const float* mov, int py, int px,
                                int floor_off_y, int floor_off_x,
                                float frac_x, float frac_y,
                                int H, int W, bool clamp_edge) {
    int floor_y = py + floor_off_y;
    int floor_x = px + floor_off_x;
    float m00, m01, m10, m11;
    if (clamp_edge) {
        int fy = clamp(floor_y, 0, H - 1);
        int fx = clamp(floor_x, 0, W - 1);
        int cy = clamp(fy + 1, 0, H - 1);
        int cx = clamp(fx + 1, 0, W - 1);
        m00 = mov[uint(fy) * uint(W) + uint(fx)];
        m01 = mov[uint(fy) * uint(W) + uint(cx)];
        m10 = mov[uint(cy) * uint(W) + uint(fx)];
        m11 = mov[uint(cy) * uint(W) + uint(cx)];
    } else {
        m00 = sample_mov(mov, floor_y + 0, floor_x + 0, H, W, false);
        m01 = sample_mov(mov, floor_y + 0, floor_x + 1, H, W, false);
        m10 = sample_mov(mov, floor_y + 1, floor_x + 0, H, W, false);
        m11 = sample_mov(mov, floor_y + 1, floor_x + 1, H, W, false);
    }
    float lerpx_top = m00 + (m01 - m00) * frac_x;
    float lerpx_bot = m10 + (m11 - m10) * frac_x;
    return lerpx_top + (lerpx_bot - lerpx_top) * frac_y;
}

// Same addition order as align.cpp butterfly_reduce_sum / CUDA shared tree.
inline float butterfly_reduce_sum_metal(thread float* s, int n) {
    for (int N = n / 2; N > 0; N /= 2) {
        for (int tid = 0; tid < N; ++tid)
            s[tid] += s[tid + N];
    }
    return s[0];
}

// One threadgroup per tile.
//
// The ts<=16 path previously declared two 256-float thread-private arrays and
// reduced them inside a single thread. That is 2KB of per-thread storage, well
// past what fits in registers, so it spilled to device memory and every element
// access became a round trip. Staging them in threadgroup memory with one lane
// per pixel removes the spill and parallelizes the fill.
//
// butterfly_reduce_sum_metal pairs s[t] += s[t + N] for t < N with N halving
// from n_pix/2, which is exactly a threadgroup tree reduction, so the addition
// order below is unchanged and the sums stay bit-identical. n_pix is 64 (ts=8)
// or 256 (ts=16) -- both powers of two, as the pairing requires.
//
// Host supplies threadgroup memory: [0] and [1] are n_pix floats each.
kernel void l88_ica_refine_tile(device const float* ref [[buffer(0)]],
                            device const float* gradx [[buffer(1)]],
                            device const float* grady [[buffer(2)]],
                            device const float* hess [[buffer(3)]],
                            device const float* mov [[buffer(4)]],
                            device float* flow [[buffer(5)]],
                            constant IcaParams& p [[buffer(6)]],
                            threadgroup float* s_B0 [[threadgroup(0)]],
                            threadgroup float* s_B1 [[threadgroup(1)]],
                            uint tile_id [[threadgroup_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]],
                            uint lanes [[threads_per_threadgroup]]) {
    // Every exit below this point is uniform across the threadgroup, so the
    // barriers further down stay well-formed.
    if (tile_id >= p.ny * p.nx) return;
    const uint tid = tile_id;
    uint ty = tid / p.nx;
    uint tx = tid % p.nx;
    int ts = int(p.ts);
    if (ts != 8 && ts != 16 && ts != 32 && ts != 64) return;
    int n_pix = ts * ts;
    int oy = int(ty) * ts;
    int ox = int(tx) * ts;
    bool clamp_edge = (p.clamp_edge != 0u);
    int RH = int(p.ref_h), RW = int(p.ref_w);
    int MH = int(p.mov_h), MW = int(p.mov_w);

    uint ho = tid * 4u;
    float h00 = hess[ho + 0u], h01 = hess[ho + 1u];
    float h10 = hess[ho + 2u], h11 = hess[ho + 3u];
    // Levenberg-Marquardt damping toward the aperture ratio -- see
    // ica_refine_level in align.cpp. The Hessian is fixed across the iterations
    // below, so this runs once per tile.
    if (p.damp_ratio > 0.f) {
        float tr = h00 + h11;
        float d0 = h00 * h11 - h01 * h10;
        float disc = sqrt(max(0.f, tr * tr * 0.25f - d0));
        float l1 = tr * 0.5f + disc;
        float l2 = tr * 0.5f - disc;
        float lam = p.damp_ratio * l1 - l2;   // > 0 only when l2/l1 < ratio
        if (lam > 0.f) { h00 += lam; h11 += lam; }
    }
    float det = h00 * h11 - h01 * h10;
    if (fabs(det) < 1e-10f) return; // leave flow unchanged; pure divide-by-zero preflight
    float det_inv = 1.f / det;

    float fx = flow[tid * 2u + 0u];
    float fy = flow[tid * 2u + 1u];

    if (ts == 32 || ts == 64) {
        // Unreachable with the shipped bm_tile_sizes ({16,16,16,8}); kept
        // verbatim and confined to one lane so behaviour is preserved if the
        // configuration ever selects these sizes.
        if (lane != 0u) return;
        for (uint it = 0u; it < p.n_iter; ++it) {
            // floor, not 460's trunc (biased for negative displacements) --
            // see ica_refine_level in align.cpp.
            float floor_fx = floor(fx);
            float floor_fy = floor(fy);
            float frac_x = fx - floor_fx;
            float frac_y = fy - floor_fy;
            int floor_off_x = int(floor_fx);
            int floor_off_y = int(floor_fy);

            float B0 = 0.f;
            float B1 = 0.f;
            if (ts == 32) {
                for (int i = 0; i < 32; ++i) {
                    int py = oy + i;
                    for (int j = 0; j < 32; ++j) {
                        int px = ox + j;
                        if (py >= RH || px >= RW) continue;
                        float mov_interp = bilinear_ica_metal(
                            mov, py, px, floor_off_y, floor_off_x, frac_x, frac_y,
                            MH, MW, false);
                        uint ro = uint(py) * p.ref_w + uint(px);
                        float gradt = mov_interp - ref[ro];
                        B0 += -gradx[ro] * gradt;
                        B1 += -grady[ro] * gradt;
                    }
                }
            } else {
                for (int tyy = 0; tyy < 16; ++tyy) {
                    for (int txx = 0; txx < 64; ++txx) {
                        int px = ox + txx;
                        int py0 = oy + tyy * 4;
                        int floor_x = px + floor_off_x;
                        int floor_y = py0 + floor_off_y;
                        float m10 = sample_mov(mov, floor_y, floor_x, MH, MW, false);
                        float m11 = sample_mov(mov, floor_y, floor_x + 1, MH, MW, false);
                        float lerpx_bot = m10 + (m11 - m10) * frac_x;
                        for (int k = 0; k < 4; ++k) {
                            int py = py0 + k;
                            floor_y += 1;
                            m10 = sample_mov(mov, floor_y + 1, floor_x, MH, MW, false);
                            m11 = sample_mov(mov, floor_y + 1, floor_x + 1, MH, MW, false);
                            float lerpx_top = lerpx_bot;
                            lerpx_bot = m10 + (m11 - m10) * frac_x;
                            float mov_interp = lerpx_top + (lerpx_bot - lerpx_top) * frac_y;
                            if (py < RH && px < RW) {
                                uint ro = uint(py) * p.ref_w + uint(px);
                                float gradt = mov_interp - ref[ro];
                                B0 += -gradx[ro] * gradt;
                                B1 += -grady[ro] * gradt;
                            }
                        }
                    }
                }
            }
            float dfx = det_inv * (h11 * B0 - h01 * B1);
            float dfy = det_inv * (-h10 * B0 + h00 * B1);
            if (p.max_step > 0.f) {
                float st = sqrt(dfx * dfx + dfy * dfy);
                if (st > p.max_step) { float k = p.max_step / st; dfx *= k; dfy *= k; }
            }
            fx += dfx;
            fy += dfy;
        }
        flow[tid * 2u + 0u] = fx;
        flow[tid * 2u + 1u] = fy;
        return;
    }

    // ts<=16: n_pix is 64 or 256, staged in threadgroup memory (see header note).
    for (uint it = 0u; it < p.n_iter; ++it) {
        // floor, not 460's trunc (math.modf + int()): trunc made the bilinear
        // sample an extrapolation for negative displacements and biased the
        // solution (see ica_refine_level in align.cpp).
        float floor_fx = floor(fx);
        float floor_fy = floor(fy);
        float frac_x = fx - floor_fx;
        float frac_y = fy - floor_fy;
        int floor_off_x = int(floor_fx);
        int floor_off_y = int(floor_fy);

        // Same per-pixel values as the serial i/j fill; only who writes changes.
        for (int tpix = int(lane); tpix < n_pix; tpix += int(lanes)) {
            int i = tpix / ts;
            int j = tpix - i * ts;
            int py = oy + i;
            int px = ox + j;
            if (py >= RH || px >= RW) {
                s_B0[tpix] = 0.f;
                s_B1[tpix] = 0.f;
                continue;
            }
            float mov_interp = bilinear_ica_metal(
                mov, py, px, floor_off_y, floor_off_x, frac_x, frac_y,
                MH, MW, clamp_edge);
            uint ro = uint(py) * p.ref_w + uint(px);
            float gradt = mov_interp - ref[ro];
            s_B0[tpix] = -gradx[ro] * gradt;
            s_B1[tpix] = -grady[ro] * gradt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // butterfly_reduce_sum_metal, unrolled across lanes: identical pairing
        // and identical addition order, therefore identical sums.
        for (int N = n_pix / 2; N > 0; N /= 2) {
            for (int t = int(lane); t < N; t += int(lanes)) {
                s_B0[t] += s_B0[t + N];
                s_B1[t] += s_B1[t + N];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Every lane derives the same fx/fy from the same reduced sums, so the
        // next iteration's fill is consistent without broadcasting them.
        float B0 = s_B0[0];
        float B1 = s_B1[0];
        float dfx = det_inv * (h11 * B0 - h01 * B1);
        float dfy = det_inv * (-h10 * B0 + h00 * B1);
        if (p.max_step > 0.f) {
            float st = sqrt(dfx * dfx + dfy * dfy);
            if (st > p.max_step) { float k = p.max_step / st; dfx *= k; dfy *= k; }
        }
        fx += dfx;
        fy += dfy;
        threadgroup_barrier(mem_flags::mem_threadgroup); // before the next refill
    }

    if (lane == 0u) {
        flow[tid * 2u + 0u] = fx;
        flow[tid * 2u + 1u] = fy;
    }
}

// ---------------------------------------------------------------------------
// Pyramid downsample — exact match of grey_pyramid.cpp downsample_by /
// Python cuda_downsample: scipy gaussian_kernel1d, valid separable conv, stride.
// ---------------------------------------------------------------------------
struct PyrDownParams {
    uint in_h, in_w;
    uint out_h, out_w;
    uint klen;
    uint factor;
    uint _pad0, _pad1; // 32 bytes for setBytes
};

// Valid vertical conv: out[y,x] = sum_i ker[i] * in[y+i, x]
kernel void l88_pyr_conv_y(device const float* in [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       device const float* ker [[buffer(2)]],
                       constant PyrDownParams& p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;
    float acc = 0.f;
    for (uint i = 0u; i < p.klen; ++i)
        acc += ker[i] * in[(gid.y + i) * p.in_w + gid.x];
    out[gid.y * p.out_w + gid.x] = acc;
}

// Valid horizontal conv: out[y,x] = sum_j ker[j] * in[y, x+j]
// in_w is the temp width (same as vertical out_w); out size is filt.
kernel void l88_pyr_conv_x(device const float* in [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       device const float* ker [[buffer(2)]],
                       constant PyrDownParams& p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;
    // p.in_w = temp width, p.in_h unused for addressing rows
    float acc = 0.f;
    const uint row = gid.y * p.in_w;
    for (uint j = 0u; j < p.klen; ++j)
        acc += ker[j] * in[row + gid.x + j];
    out[gid.y * p.out_w + gid.x] = acc;
}

// filtered[y*factor, x*factor] → out[y,x]
kernel void l88_pyr_subsample(device const float* in [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant PyrDownParams& p [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;
    out[gid.y * p.out_w + gid.x] =
        in[(gid.y * p.factor) * p.in_w + (gid.x * p.factor)];
}

// ---------------------------------------------------------------------------
// Align extras — 1:1 with align.cpp Sobel / Hessian / upscale_flow
// ---------------------------------------------------------------------------
struct AlignImgParams {
    uint h, w;
    uint _pad0, _pad1;
};

// compute_sobel_gradx: out = -I[y,x-1] + I[y,x+1], OOB → 0
kernel void l88_align_sobel_x(device const float* img [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant AlignImgParams& p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    float vm = (gid.x >= 1u) ? img[gid.y * p.w + (gid.x - 1u)] : 0.f;
    float vp = (gid.x + 1u < p.w) ? img[gid.y * p.w + (gid.x + 1u)] : 0.f;
    out[gid.y * p.w + gid.x] = -vm + vp;
}

// compute_sobel_grady: out = -I[y-1,x] + I[y+1,x], OOB → 0
kernel void l88_align_sobel_y(device const float* img [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant AlignImgParams& p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    float vm = (gid.y >= 1u) ? img[(gid.y - 1u) * p.w + gid.x] : 0.f;
    float vp = (gid.y + 1u < p.h) ? img[(gid.y + 1u) * p.w + gid.x] : 0.f;
    out[gid.y * p.w + gid.x] = -vm + vp;
}

struct AlignHessParams {
    uint h, w, ny, nx, ts;
    uint _pad0, _pad1, _pad2;
};

// compute_hessian: one thread per tile → hess[ty,tx] = Σ [gx², gx·gy, gx·gy, gy²]
kernel void l88_align_hessian(device const float* gx [[buffer(0)]],
                          device const float* gy [[buffer(1)]],
                          device float* hess [[buffer(2)]],
                          constant AlignHessParams& p [[buffer(3)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= p.ny * p.nx) return;
    uint ty = tid / p.nx;
    uint tx = tid - ty * p.nx;
    uint oy = ty * p.ts;
    uint ox = tx * p.ts;
    float h00 = 0.f, h01 = 0.f, h11 = 0.f;
    for (uint i = 0u; i < p.ts; ++i) {
        uint py = oy + i;
        if (py >= p.h) break;
        for (uint j = 0u; j < p.ts; ++j) {
            uint px = ox + j;
            if (px >= p.w) break;
            uint idx = py * p.w + px;
            float gxv = gx[idx];
            float gyv = gy[idx];
            h00 += gxv * gxv;
            h01 += gxv * gyv;
            h11 += gyv * gyv;
        }
    }
    uint o = tid * 4u;
    hess[o + 0u] = h00;
    hess[o + 1u] = h01;
    hess[o + 2u] = h01;
    hess[o + 3u] = h11;
}

struct AlignUpscaleParams {
    uint in_ny, in_nx;
    uint target_ny, target_nx;
    uint upsample_factor, repeat_factor;
    uint up_ny, up_nx;
    int ts;
    int ref_h, ref_w, mov_h, mov_w;
    uint carry_ambiguity;   // 1 = propagate the block-matching ambiguity flag
    uint fallback_on_ambiguous; // 1 = keep parent candidate on a near-tie
    float ambiguity_ratio;
    uint _pad0;
};

// upscale_flow nearest (default.yaml): repeat then scale by upsample_factor; pad 0
struct LkFreshParams {
    uint ref_h, ref_w, mov_h, mov_w;
    uint flow_ny, flow_nx;
    uint tile_size;
    uint n_iter;
};

// Fresh per-level Lucas-Kanade (Config::lk_every_level_enabled). Twin of
// lk_refine_level_fresh in align.cpp: inverse-compositional GN per tile with
// normalized central-difference template gradients, Levenberg damping, a
// 1.5 px per-iteration step clamp, and a per-tile SSD accept gate (a tile can
// never leave worse than its block-match seed). One thread per tile.
inline float lk_fresh_bilin(device const float* img, uint w, int h_limit,
                            int w_limit, float y, float x) {
    int y0 = int(y), x0 = int(x);
    int y1 = min(y0 + 1, h_limit - 1), x1 = min(x0 + 1, w_limit - 1);
    float fy = y - float(y0), fx = x - float(x0);
    float top = img[uint(y0) * w + uint(x0)] +
                (img[uint(y0) * w + uint(x1)] - img[uint(y0) * w + uint(x0)]) * fx;
    float bot = img[uint(y1) * w + uint(x0)] +
                (img[uint(y1) * w + uint(x1)] - img[uint(y1) * w + uint(x0)]) * fx;
    return top + (bot - top) * fy;
}

// Mean per-pixel SSD of displacement (ddx,ddy); OOB samples skipped.
inline float lk_fresh_cost(device const float* ref, device const float* mov,
                           constant LkFreshParams& p, int oy, int ox,
                           float ddx, float ddy, thread int& n_valid) {
    const int ts = int(p.tile_size);
    const int rh = int(p.ref_h), rw = int(p.ref_w);
    const int mh = int(p.mov_h), mw = int(p.mov_w);
    float ssd = 0.f; n_valid = 0;
    for (int v = 0; v < ts; ++v) {
        int py = oy + v;
        if (py >= rh) break;
        float wy = float(py) + ddy;
        if (wy < 0.f || wy > float(mh - 1)) continue;
        for (int u = 0; u < ts; ++u) {
            int px = ox + u;
            if (px >= rw) break;
            float wx = float(px) + ddx;
            if (wx < 0.f || wx > float(mw - 1)) continue;
            float r = lk_fresh_bilin(mov, p.mov_w, mh, mw, wy, wx) -
                      ref[uint(py) * p.ref_w + uint(px)];
            ssd += r * r;
            ++n_valid;
        }
    }
    return (n_valid > 0) ? ssd / float(n_valid) : INFINITY;
}

kernel void l88_lk_refine_fresh(device float* flow [[buffer(0)]],
                            device const float* ref [[buffer(1)]],
                            device const float* mov [[buffer(2)]],
                            constant LkFreshParams& p [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.flow_nx || gid.y >= p.flow_ny) return;
    uint fi = (gid.y * p.flow_nx + gid.x) * 2u;
    const int ts = int(p.tile_size);
    const int oy = int(gid.y) * ts, ox = int(gid.x) * ts;
    const int rh = int(p.ref_h), rw = int(p.ref_w);
    const int mh = int(p.mov_h), mw = int(p.mov_w);
    if (oy >= rh || ox >= rw) return;
    const float seed_x = flow[fi + 0u], seed_y = flow[fi + 1u];
    float dx = seed_x, dy = seed_y;

    // Template Hessian from normalized central-difference ref gradients.
    float Sxx = 0.f, Sxy = 0.f, Syy = 0.f;
    for (int v = 0; v < ts; ++v) {
        int py = oy + v;
        if (py >= rh) break;
        int yu = max(0, py - 1), yd = min(rh - 1, py + 1);
        for (int u = 0; u < ts; ++u) {
            int px = ox + u;
            if (px >= rw) break;
            int xl = max(0, px - 1), xr = min(rw - 1, px + 1);
            float gx = 0.5f * (ref[uint(py) * p.ref_w + uint(xr)] -
                               ref[uint(py) * p.ref_w + uint(xl)]);
            float gy = 0.5f * (ref[uint(yd) * p.ref_w + uint(px)] -
                               ref[uint(yu) * p.ref_w + uint(px)]);
            Sxx += gx * gx; Sxy += gx * gy; Syy += gy * gy;
        }
    }
    float lm = 1e-4f * (Sxx + Syy) + 1e-12f;
    float h00 = Sxx + lm, h11 = Syy + lm, h01 = Sxy;
    float det = h00 * h11 - h01 * h01;
    if (!(det > 0.f)) return;
    float idet = 1.f / det;

    int n_seed = 0;
    float cost_seed = lk_fresh_cost(ref, mov, p, oy, ox, seed_x, seed_y, n_seed);
    if (n_seed < ts * ts / 4) return;

    for (uint it = 0u; it < max(p.n_iter, 1u); ++it) {
        float bx = 0.f, by = 0.f;
        for (int v = 0; v < ts; ++v) {
            int py = oy + v;
            if (py >= rh) break;
            float wy = float(py) + dy;
            if (wy < 0.f || wy > float(mh - 1)) continue;
            int yu = max(0, py - 1), yd = min(rh - 1, py + 1);
            for (int u = 0; u < ts; ++u) {
                int px = ox + u;
                if (px >= rw) break;
                float wx = float(px) + dx;
                if (wx < 0.f || wx > float(mw - 1)) continue;
                float r = lk_fresh_bilin(mov, p.mov_w, mh, mw, wy, wx) -
                          ref[uint(py) * p.ref_w + uint(px)];
                int xl = max(0, px - 1), xr = min(rw - 1, px + 1);
                float gx = 0.5f * (ref[uint(py) * p.ref_w + uint(xr)] -
                                   ref[uint(py) * p.ref_w + uint(xl)]);
                float gy = 0.5f * (ref[uint(yd) * p.ref_w + uint(px)] -
                                   ref[uint(yu) * p.ref_w + uint(px)]);
                bx -= gx * r;
                by -= gy * r;
            }
        }
        float sx = idet * (h11 * bx - h01 * by);
        float sy = idet * (-h01 * bx + h00 * by);
        if (!isfinite(sx) || !isfinite(sy)) { dx = seed_x; dy = seed_y; break; }
        float mag = sqrt(sx * sx + sy * sy);
        if (mag > 1.5f) { sx *= 1.5f / mag; sy *= 1.5f / mag; }
        dx += sx; dy += sy;
    }

    int n_new = 0;
    float cost_new = lk_fresh_cost(ref, mov, p, oy, ox, dx, dy, n_new);
    if (n_new * 4 < n_seed * 3) return;
    // Relative margin (twin of lk_refine_level_fresh): a noise-level SSD win
    // must not move a tile that block matching already placed correctly.
    if (!(cost_new < 0.98f * cost_seed)) return;
    flow[fi + 0u] = dx;
    flow[fi + 1u] = dy;
}

struct BmSubpixelParams {
    uint ref_h, ref_w, mov_h, mov_w;
    uint flow_ny, flow_nx;
    uint tile_size;
    uint _pad0;
};

// HDR+ sub-pixel refinement of a level's integer block-match shifts
// (Config::bm_subpixel_enabled): recompute the 3x3 L2 cost neighbourhood around
// round(flow), fit the least-squares quadratic over x,y in {-1,0,1} and move to
// its analytic minimum -- positive-definite Hessian required, offset clamped to
// [-1,1], any out-of-bounds cost sample keeps the integer shift. Exact twin of
// bm_subpixel_refine_level in align.cpp. One thread per tile.
kernel void l88_bm_subpixel_refine(device float* flow [[buffer(0)]],
                               device const float* ref [[buffer(1)]],
                               device const float* mov [[buffer(2)]],
                               constant BmSubpixelParams& p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.flow_nx || gid.y >= p.flow_ny) return;
    uint fi = (gid.y * p.flow_nx + gid.x) * 2u;
    int ts = int(p.tile_size);
    int oy = int(gid.y) * ts, ox = int(gid.x) * ts;
    int bx = lround_away(flow[fi + 0u]);
    int by = lround_away(flow[fi + 1u]);
    float D[3][3];
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j) {
            float acc = 0.f;
            for (int v = 0; v < ts; ++v) {
                int ry = oy + v;
                int myy = ry + by + i;
                if (ry >= int(p.ref_h) || myy < 0 || myy >= int(p.mov_h)) return;
                for (int u = 0; u < ts; ++u) {
                    int rx = ox + u;
                    int mxx = rx + bx + j;
                    if (rx >= int(p.ref_w) || mxx < 0 || mxx >= int(p.mov_w)) return;
                    float d = ref[uint(ry) * p.ref_w + uint(rx)] -
                              mov[uint(myy) * p.mov_w + uint(mxx)];
                    acc += d * d;
                }
            }
            D[i + 1][j + 1] = acc;
        }
    float S0 = 0.f, Sx = 0.f, Sy = 0.f, Sxx = 0.f, Syy = 0.f, Sxy = 0.f;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j) {
            float val = D[i + 1][j + 1];
            S0 += val; Sx += float(j) * val; Sy += float(i) * val;
            Sxx += float(j * j) * val; Syy += float(i * i) * val;
            Sxy += float(i * j) * val;
        }
    float d1 = Sx / 6.f, e1 = Sy / 6.f, c1 = Sxy / 4.f;
    float T = (3.f * (Sxx + Syy) - 4.f * S0) / 6.f;
    float a1 = 0.5f * T + 0.25f * (Sxx - Syy);
    float b1 = 0.5f * T - 0.25f * (Sxx - Syy);
    float det = 4.f * a1 * b1 - c1 * c1;
    if (!(a1 > 0.f) || !(det > 0.f)) return;
    float mux = -(2.f * b1 * d1 - c1 * e1) / det;
    float muy = (c1 * d1 - 2.f * a1 * e1) / det;
    if (!isfinite(mux) || !isfinite(muy)) return;
    mux = clamp(mux, -1.f, 1.f);
    muy = clamp(muy, -1.f, 1.f);
    flow[fi + 0u] = float(bx) + mux;
    flow[fi + 1u] = float(by) + muy;
}

// upscale_lvl bilinear — Handheld-Multi-Frame-Super-Resolution-1.4.
// F.interpolate(mode="bilinear", align_corners=False) then scale by
// upsample_factor; pad the uncovered bottom/right strip with 0. Twin of
// upscale_flow_bilinear_14() in align.cpp. Only dispatched under align_match_14.
kernel void l88_align_upscale_flow_bilinear(device const float* in_flow [[buffer(0)]],
                                        device float* out_flow [[buffer(1)]],
                                        constant AlignUpscaleParams& p [[buffer(2)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.target_nx || gid.y >= p.target_ny) return;
    uint o = (gid.y * p.target_nx + gid.x) * 2u;
    if (gid.y < p.up_ny && gid.x < p.up_nx) {
        float inv_r = 1.f / float(p.repeat_factor);
        float sy = (float(gid.y) + 0.5f) * inv_r - 0.5f;
        if (sy < 0.f) sy = 0.f;
        float sx = (float(gid.x) + 0.5f) * inv_r - 0.5f;
        if (sx < 0.f) sx = 0.f;
        int y0 = int(floor(sy)); float wy1 = sy - float(y0);
        int x0 = int(floor(sx)); float wx1 = sx - float(x0);
        uint y0c = min(uint(y0),      p.in_ny - 1u);
        uint y1c = min(uint(y0 + 1),  p.in_ny - 1u);
        uint x0c = min(uint(x0),      p.in_nx - 1u);
        uint x1c = min(uint(x0 + 1),  p.in_nx - 1u);
        float wy0 = 1.f - wy1, wx0 = 1.f - wx1;
        uint s00 = (y0c * p.in_nx + x0c) * 2u;
        uint s01 = (y0c * p.in_nx + x1c) * 2u;
        uint s10 = (y1c * p.in_nx + x0c) * 2u;
        uint s11 = (y1c * p.in_nx + x1c) * 2u;
        float sfac = float(p.upsample_factor);
        float dx = wy0 * (wx0 * in_flow[s00 + 0u] + wx1 * in_flow[s01 + 0u])
                 + wy1 * (wx0 * in_flow[s10 + 0u] + wx1 * in_flow[s11 + 0u]);
        float dy = wy0 * (wx0 * in_flow[s00 + 1u] + wx1 * in_flow[s01 + 1u])
                 + wy1 * (wx0 * in_flow[s10 + 1u] + wx1 * in_flow[s11 + 1u]);
        out_flow[o + 0u] = dx * sfac;
        out_flow[o + 1u] = dy * sfac;
    } else {
        out_flow[o + 0u] = 0.f;
        out_flow[o + 1u] = 0.f;
    }
}

kernel void l88_align_upscale_flow_460(device const float* in_flow [[buffer(0)]],
                                   device const float* ref [[buffer(1)]],
                                   device const float* mov [[buffer(2)]],
                                   device float* out_flow [[buffer(3)]],
                                   constant AlignUpscaleParams& p [[buffer(4)]],
                                   device const uint* in_amb [[buffer(5)]],
                                   device uint* out_amb [[buffer(6)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.target_nx || gid.y >= p.target_ny) return;
    uint o = (gid.y * p.target_nx + gid.x) * 2u;

    // target_n* always exceeds repeat_factor * in_n* (see upscale_flow_460 in
    // align.cpp for why), leaving a strip of tiles along the bottom and right
    // edges with no coarse tile above them. 460-parity: those tiles get ZERO
    // motion, as cuda_upsample_alignments (block_matching.py:298-302) does.
    // (A clamp-to-nearest-covered-tile variant recovered the strip better --
    // the finest level's search radius is 1 and cannot fix a zeroed strip --
    // but 460 does not do it, so the reference match leaves the strip at zero.)
    if (gid.x >= p.repeat_factor * p.in_nx || gid.y >= p.repeat_factor * p.in_ny) {
        out_flow[o + 0u] = 0.f;
        out_flow[o + 1u] = 0.f;
        if (p.carry_ambiguity != 0u)
            out_amb[gid.y * p.target_nx + gid.x] = 0u;
        return;
    }
    uint prev_x = min(gid.x / p.repeat_factor, p.in_nx - 1u);
    uint prev_y = min(gid.y / p.repeat_factor, p.in_ny - 1u);
    uint ups_x = gid.x % p.repeat_factor;
    uint ups_y = gid.y % p.repeat_factor;
    int x_shift = (2u * ups_x + 1u > p.repeat_factor) ? 1 : -1;
    int y_shift = (2u * ups_y + 1u > p.repeat_factor) ? 1 : -1;
    uint cand_y = uint(clamp(int(prev_y) + y_shift, 0, int(p.in_ny) - 1));
    uint cand_x = uint(clamp(int(prev_x) + x_shift, 0, int(p.in_nx) - 1));

    float sfac = float(p.upsample_factor);
    float2 cand0 = float2(in_flow[(prev_y * p.in_nx + prev_x) * 2u + 0u] * sfac,
                          in_flow[(prev_y * p.in_nx + prev_x) * 2u + 1u] * sfac);
    float2 cand1 = float2(in_flow[(cand_y * p.in_nx + prev_x) * 2u + 0u] * sfac,
                          in_flow[(cand_y * p.in_nx + prev_x) * 2u + 1u] * sfac);
    float2 cand2 = float2(in_flow[(prev_y * p.in_nx + cand_x) * 2u + 0u] * sfac,
                          in_flow[(prev_y * p.in_nx + cand_x) * 2u + 1u] * sfac);

    int ox = int(gid.x) * p.ts;
    int oy = int(gid.y) * p.ts;
    float best = INFINITY;
    float second = INFINITY;
    float2 best_flow = cand0;
    uint best_ci = 0u;
    for (uint ci = 0u; ci < 3u; ++ci) {
        float2 c = (ci == 0u) ? cand0 : ((ci == 1u) ? cand1 : cand2);
        // The sampled region is a full ts x ts rectangle in both images, so
        // "invalidate on the first out-of-bounds sample" is exactly rectangle
        // containment. Hoisting it removes eight comparisons per pixel from the
        // inner loop and drops the loop entirely for candidates that cannot
        // win: those scored INFINITY, and INFINITY < INFINITY is false, so they
        // could never take `best` anyway. best_flow still defaults to cand0
        // when every candidate is out of bounds, as before.
        const int cx = int(c.x);
        const int cy = int(c.y);
        const bool inside =
            (ox >= 0 && oy >= 0 &&
             ox + p.ts <= p.ref_w && oy + p.ts <= p.ref_h &&
             ox + cx >= 0 && oy + cy >= 0 &&
             ox + cx + p.ts <= p.mov_w && oy + cy + p.ts <= p.mov_h);
        if (!inside) continue;

        float dist = 0.f;
        for (int i = 0; i < p.ts; ++i) {
            const uint rrow = uint(oy + i) * uint(p.ref_w) + uint(ox);
            const uint mrow = uint(oy + cy + i) * uint(p.mov_w) + uint(ox + cx);
            for (int j = 0; j < p.ts; ++j)
                dist += fabs(ref[rrow + uint(j)] - mov[mrow + uint(j)]);
        }
        if (dist < best) {
            second = best;
            best = dist;
            best_flow = c;
            best_ci = ci;
        } else if (dist < second) {
            second = dist;
        }
    }
    // ImageStackAlignator's rule extended to the candidate test: when a
    // NEIGHBOUR tile's flow wins over the parent's by less than the ambiguity
    // ratio, the cost surface cannot tell them apart -- keep the parent (the
    // previous level's own estimate) instead of inheriting a neighbour's
    // unrelated motion.
    if (p.fallback_on_ambiguous != 0u && best_ci != 0u) {
        const float b = max(best, 0.f);
        const float sec = max(second, 0.f);
        const float denom = max(b, 1.0e-12f);
        if (isfinite(b) && isfinite(sec) && (sec / denom) < p.ambiguity_ratio) {
            best_flow = cand0;
            best_ci = 0u;
        }
    }
    out_flow[o + 0u] = best_flow.x;
    out_flow[o + 1u] = best_flow.y;
    // Carry the ambiguity flag from whichever coarse tile supplied the winning
    // candidate, exactly as upscale_flow_460 does on the CPU. A wrong match at
    // the coarsest level is 8px x 32 abs factor = 256 raw px, so the flag has to
    // survive from there down to where the mask is applied.
    if (p.carry_ambiguity != 0u) {
        uint sy = (best_ci == 1u) ? cand_y : prev_y;
        uint sx = (best_ci == 2u) ? cand_x : prev_x;
        out_amb[gid.y * p.target_nx + gid.x] = in_amb[sy * p.in_nx + sx];
    }
}
