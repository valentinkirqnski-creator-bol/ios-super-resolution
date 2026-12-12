// Metal kernels for HHSR grey-FFT + L2 BM + merge accumulate.
// 1D DFT matches grey_pyramid.cpp fft1d_pow2_inplace_ref + fft1d_bluestein
// (same bit-reversal, iterative twiddles w*=wlen, Bluestein scaling).
// Merge matches merge.cpp accumulate_comp / accumulate_ref (Alg. 4 / 11).

#include <metal_stdlib>
using namespace metal;

// The refinement network's arithmetic, shared verbatim with robustness.cpp so
// the CPU mask and the GPU mask cannot drift. See rob_refine_mask below.
#include "robustness_refine_shared.h"
// tools/robust_nn: learned refinement of the robustness mask (rnn_refine_mask).
#include "robust_nn_shared.h"
// 16-gradient merge-kernel structure tensor (Config::kernel_tensor16), shared with kernels.cpp.
#include "tensor16_shared.h"
// RCam robustness (core/rob63s): RCam 6.3's merge-shader read of its dilated frame weight (CPU twin: merge.cpp).
#include "rob63s_fetch_shared.h"

// Config::align_grid_offset_enabled: tile of coordinate v on a grid shifted by off (raw px), clamped (CPU twin:
// offset_tile in core/grid_offset.h).
inline int offset_tile(float v, int off, int ts, int n) {
    return clamp(int(floor((v + float(off)) / float(ts))), 0, n - 1);
}

constant float PI = 3.14159265358979323846f;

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

kernel void raw16_to_float_bayer(device const ushort* raw [[buffer(0)]],
                                 device float* out [[buffer(1)]],
                                 constant RawDecodeParams& p [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    uint site = ((gid.y & 1u) << 1u) | (gid.x & 1u);
    ushort rawv = raw[(p.src_y0 + gid.y) * p.stride_shorts + (p.src_x0 + gid.x)];
    // RCam ExtractBayer parity: +1e-4 on the SENSOR value before the (v-black)/denom
    // normalization and WB gain (a ~1e-7 floor in [0,1]) so nothing is exactly zero
    // before the guide sqrt/variance/division. Matches raw_io.cpp load_raw_dng (the
    // import/CPU path); applied here for the on-device capture GPU decode.
    float v = (float(rawv) + 1e-4f - p.black[site]) / p.denom[site];
    v *= p.wb[site];
    if (!isfinite(v)) v = 0.f;
    // No upper clip -- see load_raw_dng in raw_io.cpp.
    out[gid.y * p.w + gid.x] = max(v, 0.f);
}

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
inline float2 cconj(float2 a) { return float2(a.x, -a.y); }

// Exact port of fft1d_pow2_inplace_ref — one thread per batch vector.
// Does NOT divide by n (C++ ref / vDSP zip also leave scaling to the caller).
kernel void fft1d_pow2_cpp(device float2* data [[buffer(0)]],
                           constant uint& n [[buffer(1)]],
                           constant uint& stride [[buffer(2)]],
                           constant uint& batch_count [[buffer(3)]],
                           constant int& inverse [[buffer(4)]],
                           uint batch [[thread_position_in_grid]]) {
    if (batch >= batch_count || n <= 1u) return;
    device float2* a = data + batch * stride;

    // Numerical Recipes bit-reversal (same as C++)
    uint j = 0;
    for (uint i = 1; i < n; ++i) {
        uint bit = n >> 1;
        for (; (j & bit) != 0u; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float2 tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    for (uint len = 2; len <= n; len <<= 1) {
        float ang = (inverse != 0 ? 2.f : -2.f) * PI / float(len);
        float2 wlen = float2(cos(ang), sin(ang));
        for (uint i = 0; i < n; i += len) {
            float2 w = float2(1.f, 0.f);
            uint half_n = len >> 1;
            for (uint k = 0; k < half_n; ++k) {
                float2 u = a[i + k];
                float2 v = cmul(a[i + k + half_n], w);
                a[i + k] = u + v;
                a[i + k + half_n] = u - v;
                w = cmul(w, wlen);
            }
        }
    }
}

// Parallel pow2 FFT (same math as fft1d_pow2_cpp): bit-reverse + butterfly stages.
// ---------------------------------------------------------------------------
// Mixed-radix Stockham FFT.
//
// The pipeline's transform lengths factor into small primes (3024 = 7*4*4*3*3*3,
// 4032 = 7*4*4*4*3*3), so Bluestein is unnecessary for them. Bluestein inflated a
// 4032-point transform into an 8192-point one and ran a forward *and* inverse
// inside it: 26 butterfly passes over twice the data, where this needs 6 stages
// over the real length. That is roughly 8x less memory traffic, and these
// kernels are bandwidth-bound.
//
// Stockham is autosort: it ping-pongs between two buffers and needs no bit or
// digit reversal pass. Index math here is a direct transcription of a host
// prototype checked against a naive DFT at every length the pipeline uses.
//
// One dispatch per stage; thread t handles one radix-R butterfly, gid.y selects
// the batch row.
// ---------------------------------------------------------------------------
struct StockhamParams {
    uint N;            // transform length
    uint R;            // radix of this stage
    uint Ns;           // product of radices already applied
    uint NR;           // N / R  == number of threads per batch
    uint stride;       // distance between batch vectors
    uint batch_count;
    uint inverse;
    uint _pad0;        // 32 bytes for setBytes
};

kernel void fft_stockham_stage(device const float2* src [[buffer(0)]],
                               device float2* dst [[buffer(1)]],
                               constant StockhamParams& p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.x;
    const uint batch = gid.y;
    if (t >= p.NR || batch >= p.batch_count) return;
    const uint R = p.R;
    if (R < 2u || R > 7u) return;

    device const float2* x = src + batch * p.stride;
    device float2* y = dst + batch * p.stride;

    const float sgn = (p.inverse != 0u) ? 2.f : -2.f;
    const uint j = t % p.Ns;

    // Load R inputs, each pre-multiplied by its stage twiddle.
    const float ang = sgn * PI * float(j) / float(p.Ns * R);
    float2 v[7];
    for (uint r = 0u; r < R; ++r) {
        const float a = ang * float(r);
        v[r] = cmul(x[t + r * p.NR], float2(cos(a), sin(a)));
    }

    // Radix-R DFT. W holds the R distinct roots, so the (k*m)%R lookup gives the
    // same values the host prototype computed, in the same summation order.
    float2 W[7];
    for (uint i = 0u; i < R; ++i) {
        const float a = sgn * PI * float(i) / float(R);
        W[i] = float2(cos(a), sin(a));
    }
    float2 tv[7];
    for (uint i = 0u; i < R; ++i) tv[i] = v[i];
    for (uint k = 0u; k < R; ++k) {
        float2 s = float2(0.f, 0.f);
        for (uint m = 0u; m < R; ++m) s += cmul(tv[m], W[(k * m) % R]);
        v[k] = s;
    }

    const uint base = (t / p.Ns) * p.Ns * R + j;
    for (uint r = 0u; r < R; ++r) y[base + r * p.Ns] = v[r];
}

// Copy a batch of vectors; used when an odd stage count leaves the Stockham
// result in the ping-pong buffer.
kernel void fft_copy_batch(device float2* dst [[buffer(0)]],
                           device const float2* src [[buffer(1)]],
                           constant uint& n [[buffer(2)]],
                           constant uint& stride [[buffer(3)]],
                           constant uint& batch_count [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= n || gid.y >= batch_count) return;
    const uint off = gid.y * stride + gid.x;
    dst[off] = src[off];
}

kernel void fft1d_bitrev(device float2* data [[buffer(0)]],
                         constant uint& n [[buffer(1)]],
                         constant uint& stride [[buffer(2)]],
                         constant uint& batch_count [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint batch = gid.y;
    uint i = gid.x;
    if (batch >= batch_count || i >= n || n <= 1u) return;
    uint j = 0;
    uint x = i;
    for (uint bit = n >> 1; bit != 0u; bit >>= 1) {
        j = (j << 1) | (x & 1u);
        x >>= 1;
    }
    if (i < j) {
        device float2* a = data + batch * stride;
        float2 tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
}

kernel void fft1d_butterfly(device float2* data [[buffer(0)]],
                            constant uint& n [[buffer(1)]],
                            constant uint& stride [[buffer(2)]],
                            constant uint& batch_count [[buffer(3)]],
                            constant uint& len [[buffer(4)]],
                            constant int& inverse [[buffer(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint batch = gid.y;
    uint id = gid.x; // 0 .. n/2 - 1
    uint half_n = len >> 1;
    if (batch >= batch_count || id >= (n >> 1) || half_n == 0u) return;
    uint group = id / half_n;
    uint k = id % half_n;
    uint i = group * len;

    // Twiddle w = exp(sign * 2*pi*i*k/len), evaluated directly.
    //
    // This previously built wlen = exp(sign*2*pi*i/len) and raised it to the
    // k-th power by binary exponentiation: up to ~13 complex multiplies plus
    // ~13 squarings per thread. That is roughly 26 complex multiplies to set up
    // a butterfly that performs exactly one, so the kernel spent most of its
    // arithmetic generating twiddles rather than transforming data, and this is
    // the innermost kernel of every FFT stage in the pipeline.
    //
    // wlen^k is exp(i*ang*k) by definition, so evaluating the angle directly is
    // mathematically the same value. It is also more accurate: repeated squaring
    // compounds rounding at every step, while this is a single trig evaluation.
    // Results move in the last few ULPs, well under one 16-bit LSB.
    //
    // k < len/2, so the angle stays within [-pi, pi] and needs no reduction.
    float ang = (inverse != 0 ? 2.f : -2.f) * PI * (float(k) / float(len));
    float2 w = float2(cos(ang), sin(ang));

    device float2* a = data + batch * stride;
    float2 u = a[i + k];
    float2 v = cmul(a[i + k + half_n], w);
    a[i + k] = u + v;
    a[i + k + half_n] = u - v;
}

kernel void fft_scale_inv(device float2* data [[buffer(0)]],
                          constant uint& n [[buffer(1)]],
                          constant uint& stride [[buffer(2)]],
                          constant uint& batch_count [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint batch = gid.y;
    uint i = gid.x;
    if (batch >= batch_count || i >= n) return;
    data[batch * stride + i] /= float(n);
}

kernel void cbuf_mul_broadcast_B(device float2* A [[buffer(0)]],
                                 device const float2* B [[buffer(1)]],
                                 constant uint& m [[buffer(2)]],
                                 constant uint& batch [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint b = gid.y;
    uint i = gid.x;
    if (b >= batch || i >= m) return;
    A[b * m + i] = cmul(A[b * m + i], B[i]);
}

kernel void bluestein_pack_A(device float2* A [[buffer(0)]],
                             device const float2* in [[buffer(1)]],
                             device const float2* chirp [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             constant uint& m [[buffer(4)]],
                             constant uint& in_stride [[buffer(5)]],
                             constant uint& batch_count [[buffer(6)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint batch = gid.y;
    uint i = gid.x;
    if (batch >= batch_count || i >= m) return;
    uint out_i = batch * m + i;
    if (i < n)
        A[out_i] = cmul(in[batch * in_stride + i], chirp[i]);
    else
        A[out_i] = float2(0.f, 0.f);
}

// Clear B then fill — avoid race that zeroed mirrored taps (old bug).
kernel void bluestein_clear_B(device float2* B [[buffer(0)]],
                              constant uint& m [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= m) return;
    B[i] = float2(0.f, 0.f);
}

kernel void bluestein_fill_B(device float2* B [[buffer(0)]],
                             device const float2* chirp [[buffer(1)]],
                             constant uint& n [[buffer(2)]],
                             constant uint& m [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    // Only i in [0,n) write; mirrored index m-i is written here too.
    if (i >= n) return;
    float2 v = cconj(chirp[i]);
    B[i] = v;
    if (i > 0u) B[m - i] = v;
}

kernel void bluestein_extract(device float2* out [[buffer(0)]],
                              device const float2* A [[buffer(1)]],
                              device const float2* chirp [[buffer(2)]],
                              constant uint& n [[buffer(3)]],
                              constant uint& m [[buffer(4)]],
                              constant uint& out_stride [[buffer(5)]],
                              constant uint& batch_count [[buffer(6)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint batch = gid.y;
    uint i = gid.x;
    if (batch >= batch_count || i >= n) return;
    out[batch * out_stride + i] = cmul(A[batch * m + i], chirp[i]);
}

kernel void make_chirp(device float2* chirp [[buffer(0)]],
                       constant uint& n [[buffer(1)]],
                       constant int& inverse [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float dir = inverse != 0 ? 1.f : -1.f;
    float ang = dir * PI * float(i) * float(i) / float(n);
    chirp[i] = float2(cos(ang), sin(ang));
}

kernel void pack_rows_real(device float2* out [[buffer(0)]],
                           device const float* in [[buffer(1)]],
                           constant uint& h [[buffer(2)]],
                           constant uint& w [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.y, x = gid.x;
    if (y >= h || x >= w) return;
    out[y * w + x] = float2(in[y * w + x], 0.f);
}

kernel void transpose_c(device float2* out [[buffer(0)]],
                        device const float2* in [[buffer(1)]],
                        constant uint& h [[buffer(2)]],
                        constant uint& w [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.y, x = gid.x;
    if (y >= h || x >= w) return;
    out[x * h + y] = in[y * w + x];
}

// Pack/scatter column strips so 2D FFT needs only one full-frame complex buffer.
kernel void gather_cols(device float2* out [[buffer(0)]],
                        device const float2* in [[buffer(1)]],
                        constant uint& h [[buffer(2)]],
                        constant uint& w [[buffer(3)]],
                        constant uint& col0 [[buffer(4)]],
                        constant uint& ncol [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.y, y = gid.x;
    if (c >= ncol || y >= h) return;
    out[c * h + y] = in[y * w + (col0 + c)];
}

kernel void scatter_cols(device float2* out [[buffer(0)]],
                         device const float2* in [[buffer(1)]],
                         constant uint& h [[buffer(2)]],
                         constant uint& w [[buffer(3)]],
                         constant uint& col0 [[buffer(4)]],
                         constant uint& ncol [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.y, y = gid.x;
    if (c >= ncol || y >= h) return;
    out[y * w + (col0 + c)] = in[c * h + y];
}

// In-place fftshift for even h,w (swap halves). Involutory — inv unused.
kernel void fftshift_swap_x(device float2* data [[buffer(0)]],
                            constant uint& h [[buffer(1)]],
                            constant uint& w [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.y, x = gid.x;
    uint half_w = w / 2u;
    if (y >= h || x >= half_w) return;
    uint i0 = y * w + x;
    uint i1 = y * w + x + half_w;
    float2 t = data[i0];
    data[i0] = data[i1];
    data[i1] = t;
}

kernel void fftshift_swap_y(device float2* data [[buffer(0)]],
                            constant uint& h [[buffer(1)]],
                            constant uint& w [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.y, x = gid.x;
    uint half_h = h / 2u;
    if (y >= half_h || x >= w) return;
    uint i0 = y * w + x;
    uint i1 = (y + half_h) * w + x;
    float2 t = data[i0];
    data[i0] = data[i1];
    data[i1] = t;
}

kernel void fftshift2d_c(device float2* out [[buffer(0)]],
                         device const float2* in [[buffer(1)]],
                         constant uint& h [[buffer(2)]],
                         constant uint& w [[buffer(3)]],
                         constant int& inv [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.y, x = gid.x;
    if (y >= h || x >= w) return;
    uint shy = h / 2u, shx = w / 2u;
    if (inv == 0) {
        out[y * w + x] = in[((y + shy) % h) * w + ((x + shx) % w)];
    } else {
        out[y * w + x] = in[((y + h - shy) % h) * w + ((x + w - shx) % w)];
    }
}

// Natural-order equivalent of: fftshift_swap_x -> fftshift_swap_y ->
// zero_fft_borders -> fftshift_swap_x -> fftshift_swap_y.
//
// The two swaps are pairwise element exchanges, so each is its own inverse and
// the pair is a permutation of the buffer. Zeroing a set of positions in
// permuted space and then undoing the permutation is exactly zeroing the
// preimages of those positions in natural space -- the surviving values are
// carried through untouched either way. So this kernel reproduces the same
// buffer while touching it once instead of five times.
//
// X()/Y() below replicate fftshift_swap_x/y verbatim rather than simplifying to
// (x + w/2) % w. For odd w that swap leaves the final element in place, which
// is not what the modular form gives, and the grey FFT pads to whatever size
// the mixed-radix factorization wants -- not necessarily even.
kernel void zero_fft_borders_natural(device float2* data [[buffer(0)]],
                                     constant uint& h [[buffer(1)]],
                                     constant uint& w [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.y, x = gid.x;
    if (y >= h || x >= w) return;
    const uint half_w = w / 2u, half_h = h / 2u;
    // Where this element ends up after the two swaps.
    const uint xs = (x < half_w) ? (x + half_w)
                                 : ((x < 2u * half_w) ? (x - half_w) : x);
    const uint ys = (y < half_h) ? (y + half_h)
                                 : ((y < 2u * half_h) ? (y - half_h) : y);
    const uint y0 = h / 4u, x0 = w / 4u;
    if (ys < y0 || ys >= h - y0 || xs < x0 || xs >= w - x0)
        data[y * w + x] = float2(0.f, 0.f);
}

kernel void zero_fft_borders(device float2* data [[buffer(0)]],
                             constant uint& h [[buffer(1)]],
                             constant uint& w [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.y, x = gid.x;
    if (y >= h || x >= w) return;
    uint y0 = h / 4u, x0 = w / 4u;
    if (y < y0 || y >= h - y0 || x < x0 || x >= w - x0)
        data[y * w + x] = float2(0.f, 0.f);
}

kernel void extract_real(device float* out [[buffer(0)]],
                         device const float2* in [[buffer(1)]],
                         constant uint& count [[buffer(2)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    out[id] = in[id].x;
}

struct L2Params {
    uint ny, nx;
    int ts, R, N;
    int ref_h, ref_w, mov_h, mov_w;
    uint tile_base, tile_count;
};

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
kernel void align_local_search_460(device const float* ref [[buffer(0)]],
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

kernel void l2_pack_tiles(device float* ref_pad [[buffer(0)]],
                          device float* mov_patch [[buffer(1)]],
                          device const float* ref [[buffer(2)]],
                          device const float* mov [[buffer(3)]],
                          device const float* flow [[buffer(4)]],
                          constant L2Params& P [[buffer(5)]],
                          uint local [[thread_position_in_grid]]) {
    if (local >= P.tile_count) return;
    uint tid = P.tile_base + local;
    uint ntiles = P.ny * P.nx;
    if (tid >= ntiles) return;
    uint ty = tid / P.nx;
    uint tx = tid % P.nx;
    int ts = P.ts, R = P.R, N = P.N;
    int oy = int(ty) * ts;
    int ox = int(tx) * ts;
    float fdx = flow[tid * 2u + 0u];
    float fdy = flow[tid * 2u + 1u];
    int flow_dx = int(rint(fdx));
    int flow_dy = int(rint(fdy));

    uint base = local * uint(N * N);
    for (int i = 0; i < N * N; ++i)
        ref_pad[base + uint(i)] = 0.f;

    for (int i = 0; i < ts; ++i) {
        for (int j = 0; j < ts; ++j) {
            int ry = oy + i, rx = ox + j;
            if (ry >= 0 && ry < P.ref_h && rx >= 0 && rx < P.ref_w)
                ref_pad[base + uint((i + R) * N + (j + R))] =
                    ref[uint(ry) * uint(P.ref_w) + uint(rx)];
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int my = clamp(oy + flow_dy + i - R, 0, P.mov_h - 1);
            int mx = clamp(ox + flow_dx + j - R, 0, P.mov_w - 1);
            mov_patch[base + uint(i * N + j)] =
                mov[uint(my) * uint(P.mov_w) + uint(mx)];
        }
    }
}

kernel void l2_conj_mul(device float2* F [[buffer(0)]],
                        device const float2* Fmov [[buffer(1)]],
                        constant uint& count [[buffer(2)]],
                        uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    F[id] = cmul(cconj(F[id]), Fmov[id]);
}

kernel void l2_argmin(device float* flow [[buffer(0)]],
                      device const float* corr [[buffer(1)]],
                      device const float* mov_patch [[buffer(2)]],
                      constant L2Params& P [[buffer(3)]],
                      uint local [[thread_position_in_grid]]) {
    if (local >= P.tile_count) return;
    uint tid = P.tile_base + local;
    uint ntiles = P.ny * P.nx;
    if (tid >= ntiles) return;
    int N = P.N, ts = P.ts, R = P.R;
    int corr_size = 2 * R + 1;
    int crop = (N - 1 - corr_size) / 2;
    int crop0 = crop + 1;
    uint base = local * uint(N * N);

    float best = 1e30f;
    int best_dy = 0, best_dx = 0;
    for (int i = 0; i < corr_size; ++i) {
        for (int j = 0; j < corr_size; ++j) {
            float sum_sq = 0.f;
            for (int ki = 0; ki < ts; ++ki)
                for (int kj = 0; kj < ts; ++kj) {
                    float v = mov_patch[base + uint((i + ki) * N + (j + kj))];
                    sum_sq += v * v;
                }
            float c = corr[base + uint((crop0 + i) * N + (crop0 + j))];
            float err = sum_sq - 2.f * c;
            if (err < best) {
                best = err;
                best_dy = i - corr_size / 2;
                best_dx = j - corr_size / 2;
            }
        }
    }
    flow[tid * 2u + 0u] += float(best_dx);
    flow[tid * 2u + 1u] += float(best_dy);
}

kernel void fftshift2d_real(device float* out [[buffer(0)]],
                            device const float* in [[buffer(1)]],
                            constant uint& h [[buffer(2)]],
                            constant uint& w [[buffer(3)]],
                            constant uint& batch_count [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint batch = gid.y;
    uint idx = gid.x;
    if (batch >= batch_count || idx >= h * w) return;
    uint y = idx / w, x = idx % w;
    uint shy = h / 2u, shx = w / 2u;
    out[batch * h * w + y * w + x] =
        in[batch * h * w + ((y + shy) % h) * w + ((x + shx) % w)];
}

kernel void pack_tile_rows(device float2* out [[buffer(0)]],
                           device const float* in [[buffer(1)]],
                           constant uint& N [[buffer(2)]],
                           constant uint& ntiles [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint x = gid.x;
    if (row >= ntiles * N || x >= N) return;
    out[row * N + x] = float2(in[row * N + x], 0.f);
}

kernel void take_rfft_half(device float2* out [[buffer(0)]],
                           device const float2* in [[buffer(1)]],
                           constant uint& N [[buffer(2)]],
                           constant uint& wh [[buffer(3)]],
                           constant uint& nrows [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint x = gid.x;
    if (row >= nrows || x >= wh) return;
    out[row * wh + x] = in[row * N + x];
}

kernel void write_rfft_cols_from_half(device float2* cols [[buffer(0)]],
                                      device const float2* rfft_pack [[buffer(1)]],
                                      constant uint& N [[buffer(2)]],
                                      constant uint& wh [[buffer(3)]],
                                      constant uint& ntiles [[buffer(4)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    uint tile = gid.y;
    uint idx = gid.x;
    if (tile >= ntiles || idx >= N * wh) return;
    uint y = idx / wh;
    uint xf = idx % wh;
    cols[(tile * wh + xf) * N + y] = rfft_pack[(tile * N + y) * wh + xf];
}

kernel void write_half_from_cols(device float2* rfft_pack [[buffer(0)]],
                                 device const float2* cols [[buffer(1)]],
                                 constant uint& N [[buffer(2)]],
                                 constant uint& wh [[buffer(3)]],
                                 constant uint& ntiles [[buffer(4)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint tile = gid.y;
    uint idx = gid.x;
    if (tile >= ntiles || idx >= N * wh) return;
    uint y = idx / wh;
    uint xf = idx % wh;
    rfft_pack[(tile * N + y) * wh + xf] = cols[(tile * wh + xf) * N + y];
}

kernel void expand_half_to_full_rows(device float2* full [[buffer(0)]],
                                     device const float2* rfft_pack [[buffer(1)]],
                                     constant uint& N [[buffer(2)]],
                                     constant uint& wh [[buffer(3)]],
                                     constant uint& ntiles [[buffer(4)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    uint tile = gid.y;
    uint idx = gid.x;
    if (tile >= ntiles || idx >= N * N) return;
    uint y = idx / N;
    uint x = idx % N;
    uint base_h = (tile * N + y) * wh;
    uint base_f = (tile * N + y) * N;
    if (x < wh)
        full[base_f + x] = rfft_pack[base_h + x];
    else {
        uint k = N - x;
        full[base_f + x] = cconj(rfft_pack[base_h + k]);
    }
}

kernel void extract_real_tiles(device float* out [[buffer(0)]],
                               device const float2* in [[buffer(1)]],
                               constant uint& N [[buffer(2)]],
                               constant uint& ntiles [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint tile = gid.y;
    uint i = gid.x;
    if (tile >= ntiles || i >= N * N) return;
    out[tile * N * N + i] = in[tile * N * N + i].x;
}

// ---- Merge (Alg. 4 / Alg. 11) — faithful port of merge.cpp -----------------

// Layout must match MergeCompParamsCPU / MergeRefParamsCPU in metal_gpu.mm.
// Padded to a multiple of 16 bytes for constant-buffer setBytes alignment.
struct MergeCompParams {
    uint band_h;
    uint Ws;
    uint y0;
    uint lr_h;
    uint lr_w;
    uint rob_h;
    uint rob_w;
    uint flow_ny;
    uint flow_nx;
    uint cov_h;
    uint cov_w;
    uint nch;
    uint bayer;
    uint iso;
    uint tile_size;
    float scale;
    uint cfa00;
    uint cfa01;
    uint cfa10;
    uint cfa11;
    // 1 = robustness is raw resolution this run (Config::
    // robustness_raw_resolution_active), not guide -- skip the guide-scale
    // conversion below (was _pad0).
    uint raw_res_robustness;
    uint flow_bilinear;  // 1 = interpolate the tile flow (was _pad1)
    // Number of floats in one covariance entry: 4 for the legacy xx,xy,yx,yy
    // layout, 3 for xx,xy,yy. yx was written as a duplicate of xy and never
    // read, so dropping it is a stride change with identical values.
    uint cov_stride;
    // 1 = sample R bilinearly rather than nearest (was _pad3). See
    // Config::merge_robustness_bilinear.
    uint rob_bilinear;
    // Element (not byte) offsets into the burst-wide image / flow / covariance /
    // robustness buffers. Every comparison frame writes its analysis output into
    // a slice of one allocation, so the merge binds four buffers however long the
    // burst is and reaches each frame by offset -- which is what lets all of them
    // share a single accumulation in registers.
    uint img_off;
    uint flow_off;
    uint cov_off;
    uint rob_off;
    // Per-tile affine motion model (Config::affine_flow_enabled). affine_off is
    // the element offset into the affines slice (4 floats/tile), analogous to
    // flow_off (2 floats/tile).
    uint affine_flow;
    uint affine_off;
    // Global homography (Config::global_homography_enabled). Row-major 3x3 in
    // lr/raw coords; composed onto the comp sample position when use_homography.
    float hmat[9];
    uint use_homography;
    uint rob_nch;   // channels in the robustness buffer (ISA per-channel: 3, else 1)
    // Dense per-pixel flow (Config::dense_flow_enabled). When dense_flow, the
    // comp sample position comes from the fp16 dense buffer (flow_sample_dense)
    // instead of the tile/affine path; dense_w/h are the grey-pixel dims and
    // dense_sx/sy the raw/grey scale.
    uint dense_flow;
    uint dense_w;
    uint dense_h;
    float dense_sx;
    float dense_sy;
    // 1 = the robustness mask is at the merge-OUTPUT grid (rcam_mfm_merge_res):
    // read it 1:1 (nearest) at the output pixel, bypassing the guide/raw rescale
    // and rob_bilinear. (was implicit padding at struct end.)
    // 2 = RCam 6.3 robustness (core/rob63s, Config::rob63s_mask_uv): the guide-resolution dilated weight followed by
    // its fetch table (rob63s_fetch_shared.h), read as RCam 6.3's merge shader does.
    uint rob_output_res;
    // 1 = RCam merge kernel (Config::rcam_mfm_kernel): add the +5e-5 kernel epsilon
    // and MirrorUVs the warped sample at the border instead of skipping it.
    uint rcam_kernel;
    // the frame's flow-grid offset (raw px; Config::align_grid_offset_enabled): tile of raw x = floor((x + off) / ts)
    int tile_off_x;
    int tile_off_y;
    uint center_sample;   // 1 = pixel-centre sample point (Config::merge_center_sample). was _pad_to0
    // 1 = RCam 6.3's own flow texture (Config::rcam63_align_enabled; needs rob_output_res == 2): the flow tile of an
    // output pixel is the texel RCam 6.3's merge shader reads, from the texel tables after the fetch table
    // (rob63s_fetch_shared.h rob63s_texel_x / _y). was _pad_to1
    uint rcam_texel;
};

struct MergeRefParams {
    uint band_h;
    uint Ws;
    uint y0;
    uint lr_h;
    uint lr_w;
    uint cov_h;
    uint cov_w;
    uint acc_h;
    uint acc_w;
    uint nch;
    uint bayer;
    uint iso;
    uint robustness_denoise;
    uint rad_max;
    float scale;
    float max_multiplier;
    float burst_frames;
    uint cfa00;
    uint cfa01;
    uint cfa10;
    uint cfa11;
    uint adaptive;
    float max_frame_count;
    // 1 = acc_rob is raw resolution this run (Config::
    // robustness_raw_resolution_active) -- skip the guide-scale conversion
    // below (was _pad0).
    uint raw_res_robustness;
    uint cov_stride;    // see MergeCompParams::cov_stride
    uint rcam_kernel;   // 1 = RCam merge kernel (precision cov, floor anchor, +eps). was _pad1
    // Demosaiced-reference fallback (Config::ref_demosaic_fallback; core/ref_demosaic.h):
    // 1 = blend the reference's contribution toward the kernel-weighted demosaiced RGB
    // (half RGB plane, lr_h x lr_w x 3) by smoothstep(fb_lo, fb_hi, reference share).
    uint ref_fallback;  // was _pad2
    float fb_lo;        // was _pad3
    float fb_hi;
    uint center_sample; // 1 = pixel-centre sample point (Config::merge_center_sample). was _pad4
    uint fb_hard;       // bits: 1 = hard rule (Config::ref_demosaic_hard), 2 = soft share rule (ref_demosaic_fallback),
                        // 4 = clamped Catmull-Rom resampling (ref_demosaic_bicubic), 8 = steered upscale
                        // (ref_demosaic_steered; wins over 4). was _pad5
    float fb_steer_h;   // steered upscale size h (Config::ref_demosaic_steer_h). was _pad6; 128 bytes for setBytes
};

// Catmull-Rom weights + the clamped bicubic read of the half-RGB demosaic -- twins of catmull_rom_w /
// demo_bicubic_clamped in merge.cpp.
inline void catmull_rom_w(float t, thread float* w) {
    w[0] = ((-t + 2.f) * t - 1.f) * t * 0.5f;
    w[1] = ((3.f * t - 5.f) * t * t + 2.f) * 0.5f;
    w[2] = ((-3.f * t + 4.f) * t + 1.f) * t * 0.5f;
    w[3] = (t - 1.f) * t * t * 0.5f;
}
inline float3 demo_bicubic_clamped(device const half* demo, uint h, uint w, float y, float x) {
    float fy = floor(y), fx = floor(x);
    int y0 = int(fy), x0 = int(fx);
    float wy[4], wx[4];
    catmull_rom_w(y - fy, wy);
    catmull_rom_w(x - fx, wx);
    int ys[4], xs[4];
    for (int i = 0; i < 4; ++i) {
        ys[i] = clamp(y0 - 1 + i, 0, int(h) - 1);
        xs[i] = clamp(x0 - 1 + i, 0, int(w) - 1);
    }
    float3 s = float3(0.f);
    for (int i = 0; i < 4; ++i) {
        float3 r = float3(0.f);
        for (int j = 0; j < 4; ++j) {
            uint o = (uint(ys[i]) * w + uint(xs[j])) * 3u;
            r += wx[j] * float3(float(demo[o]), float(demo[o + 1u]), float(demo[o + 2u]));
        }
        s += wy[i] * r;
    }
    uint oa = (uint(ys[1]) * w + uint(xs[1])) * 3u, ob = (uint(ys[1]) * w + uint(xs[2])) * 3u;
    uint oc = (uint(ys[2]) * w + uint(xs[1])) * 3u, oe = (uint(ys[2]) * w + uint(xs[2])) * 3u;
    float3 a = float3(float(demo[oa]), float(demo[oa + 1u]), float(demo[oa + 2u]));
    float3 b = float3(float(demo[ob]), float(demo[ob + 1u]), float(demo[ob + 2u]));
    float3 c = float3(float(demo[oc]), float(demo[oc + 1u]), float(demo[oc + 2u]));
    float3 e = float3(float(demo[oe]), float(demo[oe + 1u]), float(demo[oe + 2u]));
    return clamp(s, min(min(a, b), min(c, e)), max(max(a, b), max(c, e)));
}

// Steered upscale (fb_hard bit 8) -- twins of steer_shape (core/ref_demosaic.h) and demo_steered (merge.cpp):
// second-order steering-kernel regression of the half-RGB demosaic over the 7x7 raw pixels around (y, x), the kernel
// oriented and elongated from the merge kernel's precision, one solve for R, G and B, clamped to the 2x2 nearest.
constant float kSteerGamma = 2.5f;
constant float kSteerMaxRatio = 16.f;
constant int   kSteerRadius = 3;
constant float kSteerRidge = 1e-3f;
inline float3 steer_shape(bool have_p, float ixx, float ixy, float iyy, float h) {
    float rho = 1.f, c = 1.f, s = 0.f;
    if (have_p) {
        float tr = ixx + iyy, det = ixx * iyy - ixy * ixy;
        if (tr > 0.f && det > 0.f && isfinite(tr) && isfinite(det)) {
            float hd = 0.5f * (ixx - iyy);
            float disc = sqrt(hd * hd + ixy * ixy);
            float mu1 = 0.5f * tr + disc, mu2 = 0.5f * tr - disc;
            if (mu2 > 0.f) {
                rho = mu1 / mu2;
                float th = 0.5f * atan2(2.f * ixy, ixx - iyy);
                c = cos(th);
                s = sin(th);
            }
        }
    }
    float rp = min(pow(max(rho, 1.f), kSteerGamma), kSteerMaxRatio);
    float q = sqrt(sqrt(rp));
    float hh = max(h, 0.05f);
    float sc = hh / q, sa = hh * q;
    float pc = 1.f / (sc * sc), pa = 1.f / (sa * sa);
    return float3(pc * c * c + pa * s * s, (pc - pa) * c * s, pc * s * s + pa * c * c);   // qxx, qxy, qyy
}
inline float3 demo_rgb(device const half* demo, uint w, int i, int j) {
    uint o = (uint(i) * w + uint(j)) * 3u;
    return float3(float(demo[o]), float(demo[o + 1u]), float(demo[o + 2u]));
}
inline float3 demo_steered(device const half* demo, uint h, uint w, float y, float x, float off, bool have_p,
                           float ixx, float ixy, float iyy, float sh) {
    float3 q = steer_shape(have_p, ixx, ixy, iyy, sh);
    int ci = int(floor(y - off + 0.5f)), cj = int(floor(x - off + 0.5f));
    float M[6][6];
    float3 R[6];
    for (int r = 0; r < 6; ++r) {
        R[r] = float3(0.f);
        for (int c = 0; c < 6; ++c) M[r][c] = 0.f;
    }
    for (int di = -kSteerRadius; di <= kSteerRadius; ++di) {
        int i = ci + di;
        if (i < 0 || i >= int(h)) continue;
        for (int dj = -kSteerRadius; dj <= kSteerRadius; ++dj) {
            int j = cj + dj;
            if (j < 0 || j >= int(w)) continue;
            float dx = (float(j) + off) - x, dy = (float(i) + off) - y;
            float wt = exp(-0.5f * (q.x * dx * dx + 2.f * q.y * dx * dy + q.z * dy * dy));
            if (!(wt > 1e-6f)) continue;
            float b[6] = {1.f, dx, dy, dx * dx, dx * dy, dy * dy};
            float3 v = demo_rgb(demo, w, i, j);
            for (int r = 0; r < 6; ++r) {
                float wb = wt * b[r];
                for (int c = r; c < 6; ++c) M[r][c] += wb * b[c];
                R[r] += wb * v;
            }
        }
    }
    int y0 = min(int(h) - 1, max(0, int(floor(y - off))));
    int x0 = min(int(w) - 1, max(0, int(floor(x - off))));
    int y1 = min(int(h) - 1, y0 + 1), x1 = min(int(w) - 1, x0 + 1);
    float S0 = M[0][0];
    float3 v = float3(0.f);
    bool ok = S0 > 0.f;
    if (ok) {
        for (int r = 1; r < 6; ++r) M[r][r] += kSteerRidge * S0;
        float L[6][6];
        for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) L[r][c] = 0.f;
        for (int r = 0; r < 6 && ok; ++r) {
            for (int c = 0; c <= r; ++c) {
                float sum = M[c][r];
                for (int k = 0; k < c; ++k) sum -= L[r][k] * L[c][k];
                if (r == c) {
                    if (!(sum > 1e-7f * S0)) { ok = false; break; }
                    L[r][r] = sqrt(sum);
                } else {
                    L[r][c] = sum / L[c][c];
                }
            }
        }
        if (ok) {
            float3 z[6], a[6];
            for (int r = 0; r < 6; ++r) {
                float3 sum = R[r];
                for (int c = 0; c < r; ++c) sum -= L[r][c] * z[c];
                z[r] = sum / L[r][r];
            }
            for (int r = 5; r >= 0; --r) {
                float3 sum = z[r];
                for (int c = r + 1; c < 6; ++c) sum -= L[c][r] * a[c];
                a[r] = sum / L[r][r];
            }
            v = a[0];
        }
    }
    if (!ok) v = (S0 > 0.f) ? R[0] / S0 : demo_rgb(demo, w, y0, x0);
    float3 A = demo_rgb(demo, w, y0, x0), B = demo_rgb(demo, w, y0, x1);
    float3 C = demo_rgb(demo, w, y1, x0), E = demo_rgb(demo, w, y1, x1);
    return clamp(v, min(min(A, B), min(C, E)), max(max(A, B), max(C, E)));
}

// smoothstep(lo, hi, share) -- twin of ref_fallback_t in core/ref_demosaic.h.
inline float ref_fallback_t(float share, float lo, float hi) {
    if (!(hi > lo)) return share >= lo ? 1.f : 0.f;
    float t = clamp((share - lo) / (hi - lo), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

// std::lround half-away-from-zero.
inline int lround_away(float x) {
    return (x >= 0.f) ? int(floor(x + 0.5f)) : int(ceil(x - 0.5f));
}

// idx is the LOGICAL index into xx,xy,yx,yy. With stride 3 the stored layout is
// xx,xy,yy, so yy moves from 3 to 2 and yx (2) resolves to xy (1) -- which is
// what it always held.
inline float cov_at(device const float* covs, uint cov_w, uint stride,
                    int y, int x, int idx) {
    uint slot = uint(idx);
    if (stride == 3u) slot = (idx == 3) ? 2u : ((idx == 2) ? 1u : uint(idx));
    return covs[(uint(y) * cov_w + uint(x)) * stride + slot];
}

inline void soften_inv_cov(thread float& ixx, thread float& ixy, thread float& iyy) {
    const float k_max_abs = 32.f;
    float m = max(fabs(ixx), max(fabs(iyy), fabs(ixy)));
    if (!(m > k_max_abs) || !isfinite(m)) {
        if (!isfinite(ixx) || !isfinite(ixy) || !isfinite(iyy)) {
            ixx = 2.f;
            ixy = 0.f;
            iyy = 2.f;
        }
        return;
    }
    float s = k_max_abs / m;
    ixx *= s;
    ixy *= s;
    iyy *= s;
}

inline float cov_lerp2(device const float* covs, uint cov_w, uint stride,
                       int fy, int fx, int cy, int cx,
                       float frac_x, float frac_y, int idx) {
    float tl = cov_at(covs, cov_w, stride, fy, fx, idx);
    float tr = cov_at(covs, cov_w, stride, fy, cx, idx);
    float bl = cov_at(covs, cov_w, stride, cy, fx, idx);
    float br = cov_at(covs, cov_w, stride, cy, cx, idx);
    float top = tl + frac_x * (tr - tl);
    float bot = bl + frac_x * (br - bl);
    return top + frac_y * (bot - top);
}

// raw_det=true -> accumulate (comp); false -> accumulate_ref
inline void interp_inv_cov(device const float* covs, uint cov_h, uint cov_w,
                           uint cov_stride,
                           float kmap_i, float kmap_j,
                           thread float& ixx, thread float& ixy, thread float& iyy,
                           bool raw_det, bool no_invert = false) {
    const uint stride = (cov_stride == 3u) ? 3u : 4u;
    float frac_x = kmap_j - trunc(kmap_j);
    float frac_y = kmap_i - trunc(kmap_i);
    int fx, fy;
    if (raw_det) {
        fx = max(int(kmap_j), 0);
        fy = max(int(kmap_i), 0);
    } else {
        fx = max(int(floor(kmap_j)), 0);
        fy = max(int(floor(kmap_i)), 0);
    }
    int cx = min(fx + 1, int(cov_w) - 1);
    int cy = min(fy + 1, int(cov_h) - 1);

    float xx = cov_lerp2(covs, cov_w, stride, fy, fx, cy, cx, frac_x, frac_y, 0);
    float xy = cov_lerp2(covs, cov_w, stride, fy, fx, cy, cx, frac_x, frac_y, 1);
    float yy = cov_lerp2(covs, cov_w, stride, fy, fx, cy, cx, frac_x, frac_y, 3);
    if (no_invert) {
        // RCam merge kernel: field holds the PRECISION; interpolate and use directly
        // (no inversion, no soften). Twin of merge.cpp interp_inv_cov no_invert.
        ixx = xx; ixy = xy; iyy = yy;
        return;
    }
    if (raw_det) {
        float det = xx * yy - xy * xy;
        if (fabs(det) > 1e-10f) {
            float inv_det = 1.f / det;
            ixx =  inv_det * yy;
            ixy = -inv_det * xy;
            iyy =  inv_det * xx;
        } else {
            ixx = 1.f; ixy = 0.f; iyy = 1.f;
        }
    } else {
        // invert_sym_2x2 / invert_2x2 with EPSILON_DIV
        float det = xx * yy - xy * xy;
        if (fabs(det) > 1e-10f) {
            float det_i = 1.f / det;
            ixx =  yy * det_i;
            ixy = -xy * det_i;
            iyy =  xx * det_i;
        } else {
            ixx = 1.f; ixy = 0.f; iyy = 1.f;
        }
    }
    soften_inv_cov(ixx, ixy, iyy);
}

inline int cfa_channel(constant MergeCompParams& p, int i, int j) {
    if (!p.bayer) return 0;
    int ii = i & 1, jj = j & 1;
    if (ii == 0 && jj == 0) return int(p.cfa00);
    if (ii == 0 && jj == 1) return int(p.cfa01);
    if (ii == 1 && jj == 0) return int(p.cfa10);
    return int(p.cfa11);
}

inline int cfa_channel_ref(constant MergeRefParams& p, int i, int j) {
    if (!p.bayer) return 0;
    int ii = i & 1, jj = j & 1;
    if (ii == 0 && jj == 0) return int(p.cfa00);
    if (ii == 0 && jj == 1) return int(p.cfa01);
    if (ii == 1 && jj == 0) return int(p.cfa10);
    return int(p.cfa11);
}

// Bilinear sample of the per-tile flow at a RAW position. Twin of
// FlowField::sample_bilinear in core/types.h -- keep them in step. Block
// matching gives one vector per tile; consuming it nearest makes the warp
// piecewise constant, which rotation turns into a visible tile grid because
// the true field varies continuously with position. Tile t spans raw
// [t*ts,(t+1)*ts) so its centre is (t+0.5)*ts, hence tile coord = p/ts - 0.5.
inline void flow_sample_bilinear(device const float* flow, uint fny, uint fnx,
                                 float raw_y, float raw_x, float ts,
                                 thread float& odx, thread float& ody) {
    float tcy = raw_y / ts - 0.5f, tcx = raw_x / ts - 0.5f;
    int y0 = int(floor(tcy)), x0 = int(floor(tcx));
    float ay = tcy - float(y0), ax = tcx - float(x0);
    int iy0 = clamp(y0, 0, int(fny) - 1), iy1 = clamp(y0 + 1, 0, int(fny) - 1);
    int ix0 = clamp(x0, 0, int(fnx) - 1), ix1 = clamp(x0 + 1, 0, int(fnx) - 1);
    uint i00 = (uint(iy0) * fnx + uint(ix0)) * 2u, i01 = (uint(iy0) * fnx + uint(ix1)) * 2u;
    uint i10 = (uint(iy1) * fnx + uint(ix0)) * 2u, i11 = (uint(iy1) * fnx + uint(ix1)) * 2u;
    float tx = flow[i00 + 0u] + (flow[i01 + 0u] - flow[i00 + 0u]) * ax;
    float bx = flow[i10 + 0u] + (flow[i11 + 0u] - flow[i10 + 0u]) * ax;
    float ty = flow[i00 + 1u] + (flow[i01 + 1u] - flow[i00 + 1u]) * ax;
    float by = flow[i10 + 1u] + (flow[i11 + 1u] - flow[i10 + 1u]) * ax;
    odx = tx + (bx - tx) * ay;
    ody = ty + (by - ty) * ay;
}

// Per-tile affine displacement (Config::affine_flow_enabled). Mirror of
// FlowField::sample_affine in types.h: owning tile = floor(raw/ts), offset in
// tile units centred, so at a tile centre it returns the plain vector. jac is
// 4 floats per tile [Jxx,Jxy,Jyx,Jyy].
inline void flow_sample_affine(device const float* flow, device const float* jac,
                               uint fny, uint fnx, float raw_y, float raw_x, float ts,
                               thread float& odx, thread float& ody) {
    int px = clamp(int(floor(raw_x / ts)), 0, int(fnx) - 1);
    int py = clamp(int(floor(raw_y / ts)), 0, int(fny) - 1);
    uint fi = (uint(py) * fnx + uint(px)) * 2u;
    uint ji = (uint(py) * fnx + uint(px)) * 4u;
    float offx = raw_x / ts - 0.5f - float(px);
    float offy = raw_y / ts - 0.5f - float(py);
    odx = flow[fi + 0u] + jac[ji + 0u] * offx + jac[ji + 1u] * offy;
    ody = flow[fi + 1u] + jac[ji + 2u] * offx + jac[ji + 3u] * offy;
}

// Dense per-pixel flow (Config::dense_flow_enabled). Mirror of
// FlowField::sample_dense in types.h: raw (lr) coord -> grey via the raw/grey
// scale (grey g at raw (s-1)/2 + s*g), bilinear on the fp16 grey-pixel
// displacement, scaled back to raw. The buffer is half pairs [dx,dy] per grey
// pixel, row-major dw wide. fp16: a per-pixel field for every burst frame is
// held resident through the merge, so half storage keeps it affordable; the
// sub-pixel precision near 1 px is ~0.001, well under the merge's needs.
inline void flow_sample_dense(device const half* dense, uint dw, uint dh,
                              float sx, float sy, float raw_y, float raw_x,
                              thread float& odx, thread float& ody) {
    float gy = (raw_y - 0.5f * (sy - 1.f)) / sy;
    float gx = (raw_x - 0.5f * (sx - 1.f)) / sx;
    int y0 = int(floor(gy)), x0 = int(floor(gx));
    float ay = gy - float(y0), ax = gx - float(x0);
    int iy0 = clamp(y0, 0, int(dh) - 1), iy1 = clamp(y0 + 1, 0, int(dh) - 1);
    int ix0 = clamp(x0, 0, int(dw) - 1), ix1 = clamp(x0 + 1, 0, int(dw) - 1);
    uint i00 = (uint(iy0) * dw + uint(ix0)) * 2u, i01 = (uint(iy0) * dw + uint(ix1)) * 2u;
    uint i10 = (uint(iy1) * dw + uint(ix0)) * 2u, i11 = (uint(iy1) * dw + uint(ix1)) * 2u;
    float tx = float(dense[i00 + 0u]) + (float(dense[i01 + 0u]) - float(dense[i00 + 0u])) * ax;
    float bx = float(dense[i10 + 0u]) + (float(dense[i11 + 0u]) - float(dense[i10 + 0u])) * ax;
    float ty = float(dense[i00 + 1u]) + (float(dense[i01 + 1u]) - float(dense[i00 + 1u])) * ax;
    float by = float(dense[i10 + 1u]) + (float(dense[i11 + 1u]) - float(dense[i10 + 1u])) * ax;
    odx = (tx + (bx - tx) * ay) * sx;
    ody = (ty + (by - ty) * ay) * sy;
}

inline float sample_robustness_bilinear(device const float* robustness,
                                        uint h, uint w,
                                        float y, float x,
                                        uint nch = 1u, uint ch = 0u) {
    if (h == 0u || w == 0u) return 0.f;
    if (ch >= nch) ch = nch - 1u;
    y = clamp(y, 0.f, float(h - 1u));
    x = clamp(x, 0.f, float(w - 1u));
    int y0 = int(floor(y));
    int x0 = int(floor(x));
    int y1 = min(y0 + 1, int(h) - 1);
    int x1 = min(x0 + 1, int(w) - 1);
    float fy = y - float(y0);
    float fx = x - float(x0);
    float top = robustness[(uint(y0) * w + uint(x0)) * nch + ch] +
                (robustness[(uint(y0) * w + uint(x1)) * nch + ch] -
                 robustness[(uint(y0) * w + uint(x0)) * nch + ch]) * fx;
    float bot = robustness[(uint(y1) * w + uint(x0)) * nch + ch] +
                (robustness[(uint(y1) * w + uint(x1)) * nch + ch] -
                 robustness[(uint(y1) * w + uint(x0)) * nch + ch]) * fx;
    return top + (bot - top) * fy;
}

// Alg. 4 — merge.cpp accumulate_comp
// One comparison frame's contribution at one output pixel.
//
// Extracted verbatim from merge_accumulate_comp so the single-frame and fused
// kernels below cannot drift apart -- there is exactly one copy of the math.
//
// The nine taps accumulate into locals and are added to the caller's running
// totals once, at the end. That ordering is what makes fusion exact: the
// caller sees the same per-frame val/acc it would have added had this frame
// been its own dispatch.
static inline void merge_comp_contrib(device const float* img,
                                      device const float* flow,
                                      device const float* affine_jac,
                                      device const half* dense,
                                      device const float* covs,
                                      device const float* robustness,
                                      constant MergeCompParams& p,
                                      uint hr_j, uint local_i,
                                      thread float& n0, thread float& n1, thread float& n2,
                                      thread float& d0, thread float& d1, thread float& d2) {
    int hr_i = int(p.y0 + local_i);
    // Output pixel -> raw pixel-centre coordinates (CPU twin: accumulate_comp). p.center_sample (default): the
    // output pixel's centre, (hr + 0.5) / scale - 0.5; off: the Python reference's hr / scale.
    const bool ctr_s = (p.center_sample != 0u);
    float lr_x = ctr_s ? (float(hr_j) + 0.5f) / p.scale - 0.5f : float(hr_j) / p.scale;
    float lr_y = ctr_s ? (float(hr_i) + 0.5f) / p.scale - 0.5f : float(hr_i) / p.scale;

    // Tile seam (CPU twin: seam_tile in merge.cpp accumulate_comp): the nearest flow
    // tile is the tile of the MASK PIXEL read below, so the last output row/column of a
    // tile is merged with the same vector its mask value (and FB confidence) graded.
    // A bilinear mask fetch: the tile of the raw pixel the sample point lies in,
    // floor((lr + 0.5 + off) / ts) (lr is a pixel-centre coordinate).
    int px, py;
    if (p.rob_output_res == 2u && p.rcam_texel != 0u) {
        // RCam 6.3's flow texture (Config::rcam63_align_enabled): the texel RCam 6.3's merge shader reads at this output
        // pixel (the host's tables after the fetch table; CPU twin: accumulate_comp)
        device const float* t63 = robustness + p.rob_w * p.rob_h;
        px = rob63s_texel_x(t63, int(hr_j));
        py = rob63s_texel_y(t63, hr_i);
    } else
    // RCam 6.3 robustness (rob_output_res == 2) reads its mask bilinearly too: the same tile rule
    if ((p.rob_bilinear != 0u && p.rob_output_res == 0u) || p.rob_output_res == 2u) {
        px = offset_tile(lr_x + 0.5f, p.tile_off_x, int(p.tile_size), int(p.flow_nx));
        py = offset_tile(lr_y + 0.5f, p.tile_off_y, int(p.tile_size), int(p.flow_ny));
    } else {
        float rawx, rawy;
        if (p.rob_output_res != 0u) {
            rawx = (float(hr_j) + 0.5f) / p.scale - 0.5f;
            rawy = (float(hr_i) + 0.5f) / p.scale - 0.5f;
        } else if (p.raw_res_robustness == 0u && p.bayer != 0u) {
            int gx = clamp(int(floor((lr_x - 0.5f) / 2.f + 0.5f)), 0, int(p.rob_w) - 1);
            int gy = clamp(int(floor((lr_y - 0.5f) / 2.f + 0.5f)), 0, int(p.rob_h) - 1);
            rawx = 2.f * float(gx) + 0.5f;
            rawy = 2.f * float(gy) + 0.5f;
        } else {
            rawx = float(clamp(int(floor(lr_x + 0.5f)), 0, int(p.rob_w) - 1));
            rawy = float(clamp(int(floor(lr_y + 0.5f)), 0, int(p.rob_h) - 1));
        }
        px = offset_tile(rawx, p.tile_off_x, int(p.tile_size), int(p.flow_nx));
        py = offset_tile(rawy, p.tile_off_y, int(p.tile_size), int(p.flow_ny));
    }
    float flowx, flowy;
    if (p.dense_flow != 0u) {
        // Dense per-pixel flow takes precedence (the mask warp below samples
        // it the same way, so parity holds).
        flow_sample_dense(dense, p.dense_w, p.dense_h, p.dense_sx, p.dense_sy,
                          lr_y, lr_x, flowx, flowy);
    } else if (p.affine_flow != 0u) {
        flow_sample_affine(flow, affine_jac, p.flow_ny, p.flow_nx, lr_y, lr_x,
                           float(p.tile_size), flowx, flowy);
    } else if (p.flow_bilinear != 0u) {
        flow_sample_bilinear(flow, p.flow_ny, p.flow_nx, lr_y, lr_x,
                             float(p.tile_size), flowx, flowy);
    } else {
        flowx = flow[(uint(py) * p.flow_nx + uint(px)) * 2u + 0u];
        flowy = flow[(uint(py) * p.flow_nx + uint(px)) * 2u + 1u];
    }

    // p.raw_res_robustness: robustness is raw resolution this run (Config::
    // robustness_raw_resolution_active), same coordinate space as lr_y/lr_x
    // already -- skip the guide-scale conversion. See CPU accumulate_comp
    // (merge.cpp) for the mirrored fix.
    // p.rob_output_res: the mask is at the MERGE-OUTPUT grid (rcam_mfm_merge_res),
    // one weight per output pixel -> read it 1:1 (nearest) at this output pixel.
    float rob_y, rob_x;
    if (p.rob_output_res != 0u) {
        rob_y = float(hr_i);
        rob_x = float(hr_j);
    } else {
        rob_y = lr_y; rob_x = lr_x;
        if (p.raw_res_robustness == 0u && p.bayer != 0u) {
            rob_y = (lr_y - 0.5f) / 2.f;
            rob_x = (lr_x - 0.5f) / 2.f;
        }
    }
    // Driven by its OWN bit, not p.flow_bilinear: interpolating the mask and
    // interpolating the tile flow are different decisions, and sharing a flag
    // would have made turning one on silently change the alignment the merge
    // fetches with. See Config::merge_robustness_bilinear.
    // Per-channel robustness (ISA, Config::robustness_per_channel): p.rob_nch==3
    // => one weight per R/G/B, indexed by the gathered sample's CFA channel.
    // p.rob_nch==1 => all three equal (the single Wronski Eq.6 weight), so the
    // default path is unchanged.
    const uint rnc = max(p.rob_nch, 1u);
    float local_r0, local_r1, local_r2;
    if (p.rob_output_res == 2u) {
        // RCam robustness (rob63s): RCam 6.3's merge-shader read of its dilated weight -- the GPU's fixed-point
        // coordinate of this output pixel + the filtered-unorm8 table, which the host appended after the mask
        // (rob63s_fetch_shared.h; CPU twin: accumulate_comp). Integer arithmetic and a table lookup: exact under fast math.
        local_r0 = rob63s_fetch(robustness, int(p.rob_w), int(p.rob_h), int(hr_j), hr_i);
        local_r1 = local_r0;
        local_r2 = local_r0;
    } else if (p.rob_bilinear != 0u && p.rob_output_res == 0u) {
        local_r0 = sample_robustness_bilinear(robustness, p.rob_h, p.rob_w, rob_y, rob_x, rnc, 0u);
        local_r1 = sample_robustness_bilinear(robustness, p.rob_h, p.rob_w, rob_y, rob_x, rnc, 1u);
        local_r2 = sample_robustness_bilinear(robustness, p.rob_h, p.rob_w, rob_y, rob_x, rnc, 2u);
    } else {
        int iy = clamp(int(floor(rob_y + 0.5f)), 0, int(p.rob_h) - 1);
        int ix = clamp(int(floor(rob_x + 0.5f)), 0, int(p.rob_w) - 1);
        uint rbase = (uint(iy) * p.rob_w + uint(ix)) * rnc;
        local_r0 = robustness[rbase + min(0u, rnc - 1u)];
        local_r1 = robustness[rbase + min(1u, rnc - 1u)];
        local_r2 = robustness[rbase + min(2u, rnc - 1u)];
    }
    // Nothing to accumulate where the frame is fully rejected. Every
    // contribution is w * local_r * c or w * local_r, so all nine taps produce
    // exactly zero and the caller's running totals are unchanged.
    //
    // Exact, including in floating point: num and den start at +0 (blit-filled)
    // and every term added is non-negative, since w = exp(...) > 0, local_r >= 0
    // and the normalized Bayer samples are >= 0. So no -0 can arise, and x + 0
    // is bit-identical to x for every value these accumulators can hold.
    if (local_r0 <= 0.f && local_r1 <= 0.f && local_r2 <= 0.f) return;

    float lr_mov_x = lr_x + flowx;
    float lr_mov_y = lr_y + flowy;
    // Global homography warp-then-refine: compose H*(lr + residual_flow) as the
    // comp sample position (CPU twin in merge.cpp). lr coords -> no scaling.
    if (p.use_homography != 0u) {
        float wq = p.hmat[6] * lr_mov_x + p.hmat[7] * lr_mov_y + p.hmat[8];
        float iwq = (wq != 0.f) ? 1.f / wq : 0.f;
        float hx = (p.hmat[0] * lr_mov_x + p.hmat[1] * lr_mov_y + p.hmat[2]) * iwq;
        float hy = (p.hmat[3] * lr_mov_x + p.hmat[4] * lr_mov_y + p.hmat[5]) * iwq;
        lr_mov_x = hx; lr_mov_y = hy;
    }
    if (p.rcam_kernel != 0u) {
        // RCam Merge MirrorUVs: reflect the warped sample into the frame ([1, lr-2])
        // instead of skipping, so border pixels still merge. Reads the real pixel.
        // [1, lr-2] is RCam's pixel-edge frame; centre coordinates: edge = lr + 0.5 (CPU twin: accumulate_comp)
        const float e = ctr_s ? 0.5f : 0.f;
        lr_mov_x += e; lr_mov_y += e;
        float hx2 = float(p.lr_w) - 2.f, hy2 = float(p.lr_h) - 2.f;
        if (lr_mov_x < 1.f) lr_mov_x = 2.f - lr_mov_x;
        if (lr_mov_x > hx2) lr_mov_x = 2.f * hx2 - lr_mov_x;
        if (lr_mov_y < 1.f) lr_mov_y = 2.f - lr_mov_y;
        if (lr_mov_y > hy2) lr_mov_y = 2.f * hy2 - lr_mov_y;
        lr_mov_x = clamp(lr_mov_x, 1.f, hx2) - e;
        lr_mov_y = clamp(lr_mov_y, 1.f, hy2) - e;
    } else if (!(lr_mov_x >= (ctr_s ? -0.5f : 0.f) && lr_mov_x < float(p.lr_w) - (ctr_s ? 0.5f : 0.f) &&
                 lr_mov_y >= (ctr_s ? -0.5f : 0.f) && lr_mov_y < float(p.lr_h) - (ctr_s ? 0.5f : 0.f))) {
        return;
    }

    float ixx = 0.f, ixy = 0.f, iyy = 0.f;
    if (!p.iso) {
        float kmap_j, kmap_i;
        if (p.bayer) {
            // 460-parity: grey cell g sits at coarse 2g+0.5, so g=(x-0.5)/2
            // (merge.py accumulate / the ref path). Was x/2 - 0.5, a 0.25-cell
            // (0.5 raw-px) offset on every comparison-frame covariance fetch.
            kmap_j = (lr_mov_x - 0.5f) / 2.f;
            kmap_i = (lr_mov_y - 0.5f) / 2.f;
        } else {
            kmap_j = lr_mov_x - 0.5f;
            kmap_i = lr_mov_y - 0.5f;
        }
        interp_inv_cov(covs, p.cov_h, p.cov_w, p.cov_stride,
                       kmap_i, kmap_j, ixx, ixy, iyy, true,
                       /*no_invert=*/p.rcam_kernel != 0u);
    }

    // RCam merge (SampleNeighborhoodRBF, pixel-edge coordinates): floor anchor + (j+0.5) offset; in centre
    // coordinates (edge = lr + 0.5) that is anchor floor(lr + 0.5), offset j - lr (CPU twin: accumulate_comp).
    bool gk = (p.rcam_kernel != 0u);
    float ctr = (gk && !ctr_s) ? 0.5f : 0.f;
    float anc = ctr_s ? 0.5f : 0.f;
    int center_j = gk ? int(floor(lr_mov_x + anc)) : lround_away(lr_mov_x);
    int center_i = gk ? int(floor(lr_mov_y + anc)) : lround_away(lr_mov_y);

    float val0 = 0.f, val1 = 0.f, val2 = 0.f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            int j = center_j + dj;
            int i = center_i + di;
            if (!(j >= 0 && j < int(p.lr_w) && i >= 0 && i < int(p.lr_h))) continue;

            int channel = cfa_channel(p, i, j);
            float c = img[uint(i) * p.lr_w + uint(j)];
            float dist_x = (float(j) + ctr) - lr_mov_x;
            float dist_y = (float(i) + ctr) - lr_mov_y;
            float z;
            if (p.iso) z = 2.f * (dist_x * dist_x + dist_y * dist_y);
            else       z = ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
            z = max(0.f, z);
            // fast::exp maps to the hardware exp2 unit (a few ULP) instead of
            // precise range reduction. Called 9x per output pixel per frame, so
            // it is a measurable share of this kernel. The relative error is
            // ~1e-7, far below one 16-bit LSB; tools/compare_dng.py gates it.
            float w = fast::exp(-0.5f * z) + (p.rcam_kernel != 0u ? 5e-5f : 0.f);

            float lr_c = (channel == 0) ? local_r0 : (channel == 1) ? local_r1 : local_r2;
            float contrib_v = w * lr_c * c;
            float contrib_a = w * lr_c;
            if (channel == 0)      { val0 += contrib_v; acc0 += contrib_a; }
            else if (channel == 1) { val1 += contrib_v; acc1 += contrib_a; }
            else                   { val2 += contrib_v; acc2 += contrib_a; }
        }
    }

    n0 += val0; n1 += val1; n2 += val2;
    d0 += acc0; d1 += acc1; d2 += acc2;
}

kernel void merge_accumulate_comp(device float* num [[buffer(0)]],
                                  device float* den [[buffer(1)]],
                                  device const float* img [[buffer(2)]],
                                  device const float* flow [[buffer(3)]],
                                  device const float* covs [[buffer(4)]],
                                  device const float* robustness [[buffer(5)]],
                                  constant MergeCompParams& p [[buffer(6)]],
                                  device const float* affine_jac [[buffer(7)]],
                                  device const half* dense [[buffer(8)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint hr_j = gid.x;
    uint local_i = gid.y;
    if (hr_j >= p.Ws || local_i >= p.band_h) return;

    float v0 = 0.f, v1 = 0.f, v2 = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f;
    merge_comp_contrib(img, flow, affine_jac, dense, covs, robustness, p, hr_j, local_i, v0, v1, v2, a0, a1, a2);

    uint base = (local_i * p.Ws + hr_j) * p.nch;
    if (p.nch >= 1) { num[base + 0] += v0; den[base + 0] += a0; }
    if (p.nch >= 2) { num[base + 1] += v1; den[base + 1] += a1; }
    if (p.nch >= 3) { num[base + 2] += v2; den[base + 2] += a2; }
}

// Up to MERGE_FUSE_MAX frames per dispatch.
//
// The accumulators are read once into registers, every frame adds into them in
// the same order the separate dispatches used, and they are written back once.
// A float32 stored to memory and reloaded is bit-exact, so dropping the
// intermediate round trips cannot change the result -- the sequence of
// additions is identical. The band is far larger than cache, so those round
// trips were real DRAM traffic: 48 bytes per output pixel per frame.
//
// Frames beyond a group boundary simply store and reload, which is why any
// group size stays exact and the tail group can be short.
kernel void merge_accumulate_comp_x4(device float* num [[buffer(0)]],
                                     device float* den [[buffer(1)]],
                                     constant MergeCompParams* ps [[buffer(2)]],
                                     constant uint& nframes [[buffer(3)]],
                                     device const float* img0 [[buffer(4)]],
                                     device const float* img1 [[buffer(5)]],
                                     device const float* img2 [[buffer(6)]],
                                     device const float* img3 [[buffer(7)]],
                                     device const float* flow0 [[buffer(8)]],
                                     device const float* flow1 [[buffer(9)]],
                                     device const float* flow2 [[buffer(10)]],
                                     device const float* flow3 [[buffer(11)]],
                                     device const float* cov0 [[buffer(12)]],
                                     device const float* cov1 [[buffer(13)]],
                                     device const float* cov2 [[buffer(14)]],
                                     device const float* cov3 [[buffer(15)]],
                                     device const float* rob0 [[buffer(16)]],
                                     device const float* rob1 [[buffer(17)]],
                                     device const float* rob2 [[buffer(18)]],
                                     device const float* rob3 [[buffer(19)]],
                                     device const float* aff0 [[buffer(20)]],
                                     device const float* aff1 [[buffer(21)]],
                                     device const float* aff2 [[buffer(22)]],
                                     device const float* aff3 [[buffer(23)]],
                                     device const half* dns0 [[buffer(24)]],
                                     device const half* dns1 [[buffer(25)]],
                                     device const half* dns2 [[buffer(26)]],
                                     device const half* dns3 [[buffer(27)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    uint hr_j = gid.x;
    uint local_i = gid.y;
    if (hr_j >= ps[0].Ws || local_i >= ps[0].band_h) return;

    device const float* imgs[4] = {img0, img1, img2, img3};
    device const float* flows[4] = {flow0, flow1, flow2, flow3};
    device const float* covss[4] = {cov0, cov1, cov2, cov3};
    device const float* robs[4] = {rob0, rob1, rob2, rob3};
    device const float* affs[4] = {aff0, aff1, aff2, aff3};
    device const half* dnss[4] = {dns0, dns1, dns2, dns3};

    const uint nch = ps[0].nch;
    uint base = (local_i * ps[0].Ws + hr_j) * nch;

    float n0 = 0.f, n1 = 0.f, n2 = 0.f, e0 = 0.f, e1 = 0.f, e2 = 0.f;
    if (nch >= 1) { n0 = num[base + 0]; e0 = den[base + 0]; }
    if (nch >= 2) { n1 = num[base + 1]; e1 = den[base + 1]; }
    if (nch >= 3) { n2 = num[base + 2]; e2 = den[base + 2]; }

    for (uint g = 0; g < nframes && g < 4u; ++g) {
        merge_comp_contrib(imgs[g], flows[g], affs[g], dnss[g], covss[g], robs[g], ps[g],
                           hr_j, local_i, n0, n1, n2, e0, e1, e2);
    }

    if (nch >= 1) { num[base + 0] = n0; den[base + 0] = e0; }
    if (nch >= 2) { num[base + 1] = n1; den[base + 1] = e1; }
    if (nch >= 3) { num[base + 2] = n2; den[base + 2] = e2; }
}

// Alg. 11 -- merge.cpp accumulate_ref, for one output pixel.
//
// Extracted verbatim from merge_accumulate_ref so the single-frame kernel and
// the fused band kernel share one copy of the math, exactly as
// merge_comp_contrib does for the comparison side. The nine (or (2rad+1)^2)
// taps land in locals and are added to the caller's running totals once, at
// the end, so the caller sees the same val/acc it would have had from a
// separate dispatch.
//
// overwrite_out carries accumulate_ref's overwrite rule back to the caller; it
// can only be true when p.robustness_denoise != 0, which the host never sets.
// demo / dc0..dc2 (demosaiced-reference fallback, p.ref_fallback): the half RGB
// demosaic of the reference and the comparison frames' den totals at this pixel
// (the reference is always merged last). Unread when p.ref_fallback == 0.
static inline void merge_ref_contrib(device const float* img,
                                     device const float* covs,
                                     device const float* acc_rob,
                                     constant MergeRefParams& p,
                                     uint hr_j, uint local_i,
                                     thread float& n0, thread float& n1, thread float& n2,
                                     thread float& d0, thread float& d1, thread float& d2,
                                     thread bool& overwrite_out,
                                     device const half* demo,
                                     float dc0, float dc1, float dc2) {
    int hr_i = int(p.y0 + local_i);
    // Same output -> raw mapping as merge_comp_contrib (CPU twin: accumulate_ref)
    const bool ctr_s = (p.center_sample != 0u);
    float coarse_x = ctr_s ? (float(hr_j) + 0.5f) / p.scale - 0.5f : float(hr_j) / p.scale;
    float coarse_y = ctr_s ? (float(hr_i) + 0.5f) / p.scale - 0.5f : float(hr_i) / p.scale;

    float local_acc_r = 0.f;
    float additional_denoise_power = 1.f;
    int rad = 1;
    // The accumulated-robustness adaptive denoiser was removed; the host now
    // always passes p.robustness_denoise == 0, so this whole block is dead and
    // the reference merge runs at a fixed radius-1 kernel (matches merge.cpp).
    if (p.robustness_denoise) {
        // C++ std::lround — Metal round() is half-away-from-zero (same for >=0)
        float acc_y = coarse_y, acc_x = coarse_x;
        if (p.raw_res_robustness == 0u && p.bayer != 0u) {
            acc_y = (coarse_y - 0.5f) / 2.f;
            acc_x = (coarse_x - 0.5f) / 2.f;
        }
        int ay = min(max(lround_away(acc_y), 0), int(p.acc_h) - 1);
        int ax = min(max(lround_away(acc_x), 0), int(p.acc_w) - 1);
        local_acc_r = acc_rob[uint(ay) * p.acc_w + uint(ax)];
        if (p.adaptive != 0u) {
            // Must match denoise_power_merge / denoise_range_merge in merge.cpp.
            // m = N / (r_acc + 1): kernel area scales as m, merging k frames cuts
            // noise variance by 1/k, and the reference always contributes so the
            // effective count here is r_acc + 1. No threshold, and it normalises
            // itself to burst length.
            if (p.burst_frames > 1.f) {
                float effective = max(1.f, local_acc_r + 1.f);
                float cap = max(1.f, p.max_multiplier);
                additional_denoise_power = min(max(p.burst_frames / effective, 1.f), cap);
            } else {
                additional_denoise_power = 1.f;
            }
            // sigma grows as sqrt(m), so the window must too or the widened
            // kernel is truncated. Floored under two contributing frames:
            // chroma is a sampling problem, not a noise one, and a 3x3 Bayer
            // window can hold a single red sample however short the burst was.
            int r = int(round(sqrt(max(1.f, additional_denoise_power))));
            if (local_acc_r + 1.f < 2.f) r = max(r, int(p.rad_max));
            rad = min(max(r, 1), max(1, int(p.rad_max)));
        } else {
            // Reference behaviour: step at the frame-count threshold.
            additional_denoise_power =
                (local_acc_r <= p.max_frame_count) ? p.max_multiplier : 1.f;
            rad = (local_acc_r <= p.max_frame_count) ? int(p.rad_max) : 1;
        }
    }

    float ixx = 0.f, ixy = 0.f, iyy = 0.f;
    if (!p.iso) {
        float kmap_j, kmap_i;
        if (p.bayer) {
            kmap_j = (coarse_x - 0.5f) / 2.f;
            kmap_i = (coarse_y - 0.5f) / 2.f;
        } else {
            kmap_j = coarse_x;
            kmap_i = coarse_y;
        }
        interp_inv_cov(covs, p.cov_h, p.cov_w, p.cov_stride,
                       kmap_i, kmap_j, ixx, ixy, iyy, false,
                       /*no_invert=*/p.rcam_kernel != 0u);
    }

    // RCam merge for the base frame too: centre coordinates -> anchor floor(coarse + 0.5), offset j - coarse.
    bool gk = (p.rcam_kernel != 0u);
    float ctr = (gk && !ctr_s) ? 0.5f : 0.f;
    float anc = ctr_s ? 0.5f : 0.f;
    int center_j = gk ? int(floor(coarse_x + anc)) : int(round(coarse_x));
    int center_i = gk ? int(floor(coarse_y + anc)) : int(round(coarse_y));

    float val0 = 0.f, val1 = 0.f, val2 = 0.f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    float ds0 = 0.f, ds1 = 0.f, ds2 = 0.f, wsum = 0.f;   // demosaiced-reference fallback
    const bool fb = (p.ref_fallback != 0u);
    for (int di = -rad; di <= rad; ++di) {
        for (int dj = -rad; dj <= rad; ++dj) {
            int j = center_j + dj;
            int i = center_i + di;
            if (!(j >= 0 && j < int(p.lr_w) && i >= 0 && i < int(p.lr_h))) continue;

            int channel = cfa_channel_ref(p, i, j);
            float c = img[uint(i) * p.lr_w + uint(j)];
            float dist_x = (float(j) + ctr) - coarse_x;
            float dist_y = (float(i) + ctr) - coarse_y;
            float y;
            if (p.iso) y = max(0.f, 2.f * (dist_x * dist_x + dist_y * dist_y));
            else       y = max(0.f, ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y +
                                    iyy * dist_y * dist_y);
            y /= additional_denoise_power;
            float w = fast::exp(-0.5f * y) + (gk ? 5e-5f : 0.f); // see merge_accumulate_comp

            if (channel == 0)      { val0 += c * w; acc0 += w; }
            else if (channel == 1) { val1 += c * w; acc1 += w; }
            else                   { val2 += c * w; acc2 += w; }
            if (fb) {
                uint o3 = (uint(i) * p.lr_w + uint(j)) * 3u;
                ds0 += w * float(demo[o3 + 0u]);
                ds1 += w * float(demo[o3 + 1u]);
                ds2 += w * float(demo[o3 + 2u]);
                wsum += w;
            }
        }
    }

    // Demosaiced-reference fallback -- twin of the block in merge.cpp accumulate_ref.
    if (fb && p.nch == 3u && wsum > 0.f) {
        float sacc = acc0 + acc1 + acc2;
        float share = sacc / max(1e-30f, dc0 + dc1 + dc2 + sacc);
        // hard rule (fb_hard bit 1): fully demosaiced exactly where no comparison frame contributed any weight;
        // soft rule (bit 2): by the reference's share. The larger wins.
        float t = ((p.fb_hard & 1u) != 0u && (dc0 + dc1 + dc2) <= 0.f) ? 1.f : 0.f;
        if ((p.fb_hard & 2u) != 0u) t = max(t, ref_fallback_t(share, p.fb_lo, p.fb_hi));
        if (t > 0.f) {
            float3 rgb = ((p.fb_hard & 8u) != 0u)
                ? demo_steered(demo, p.lr_h, p.lr_w, coarse_y, coarse_x, ctr, p.iso == 0u, ixx, ixy, iyy,
                               p.fb_steer_h)
                : ((p.fb_hard & 4u) != 0u)
                ? demo_bicubic_clamped(demo, p.lr_h, p.lr_w, coarse_y, coarse_x)
                : float3(ds0 / wsum, ds1 / wsum, ds2 / wsum);
            float A = sacc / 3.f;
            val0 = (1.f - t) * val0 + t * A * rgb.x;
            val1 = (1.f - t) * val1 + t * A * rgb.y;
            val2 = (1.f - t) * val2 + t * A * rgb.z;
            acc0 = (1.f - t) * acc0 + t * A;
            acc1 = (1.f - t) * acc1 + t * A;
            acc2 = (1.f - t) * acc2 + t * A;
        }
    }

    // See the matching note in accumulate_ref: the overwrite belongs to the
    // reference's step, and the adaptive path always accumulates.
    overwrite_out = p.adaptive == 0u && p.robustness_denoise &&
                    (local_acc_r < p.max_frame_count);
    n0 += val0; n1 += val1; n2 += val2;
    d0 += acc0; d1 += acc1; d2 += acc2;
}

kernel void merge_accumulate_ref(device float* num [[buffer(0)]],
                                 device float* den [[buffer(1)]],
                                 device const float* img [[buffer(2)]],
                                 device const float* covs [[buffer(3)]],
                                 device const float* acc_rob [[buffer(4)]],
                                 constant MergeRefParams& p [[buffer(5)]],
                                 device const half* demo [[buffer(6)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint hr_j = gid.x;
    uint local_i = gid.y;
    if (hr_j >= p.Ws || local_i >= p.band_h) return;

    uint base = (local_i * p.Ws + hr_j) * p.nch;
    float dc0 = 0.f, dc1 = 0.f, dc2 = 0.f;   // comparison frames' den so far
    if (p.ref_fallback != 0u && p.nch >= 3u) {
        dc0 = den[base + 0]; dc1 = den[base + 1]; dc2 = den[base + 2];
    }
    float val0 = 0.f, val1 = 0.f, val2 = 0.f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    bool overwrite = false;
    merge_ref_contrib(img, covs, acc_rob, p, hr_j, local_i,
                      val0, val1, val2, acc0, acc1, acc2, overwrite,
                      demo, dc0, dc1, dc2);

    if (overwrite) {
        if (p.nch >= 1) { num[base + 0] = val0; den[base + 0] = acc0; }
        if (p.nch >= 2) { num[base + 1] = val1; den[base + 1] = acc1; }
        if (p.nch >= 3) { num[base + 2] = val2; den[base + 2] = acc2; }
    } else {
        if (p.nch >= 1) { num[base + 0] += val0; den[base + 0] += acc0; }
        if (p.nch >= 2) { num[base + 1] += val1; den[base + 1] += acc1; }
        if (p.nch >= 3) { num[base + 2] += val2; den[base + 2] += acc2; }
    }
}

// =============================================================================
// Alg. 5 — estimate_kernels (matches kernels.cpp exactly)
// =============================================================================

struct KernelEstParams {
    uint raw_h, raw_w, grey_h, grey_w;
    uint bayer;     // 1 = decimate 2x2 raw to grey before GAT
    uint selection; // 0 = hard_threshold (460-main), 1 = linear (1.4 default)
    float alpha, beta;
    float k_detail, k_denoise, D_th, D_tr, k_stretch, k_shrink;
    uint cov_stride;   // 3 = xx,xy,yy (default); 4 = legacy xx,xy,yx,yy
    uint _pad1;        // 64 bytes total for setBytes
};

inline float gat_sample(float v, float alpha, float beta) {
    // apply_gat: c = 0.375*alpha^2 + beta; out = (2/alpha)*sqrt(max(0, alpha*v+c))
    float c = 0.375f * alpha * alpha + beta;
    float t = alpha * v + c;
    return (2.f / alpha) * sqrt(max(0.f, t));
}

// linalg.h real_polyroots_2 / eigen_val / eigen_vect / eigen_elmts
inline void real_polyroots_2(float a, float b, float c, thread float roots[2]) {
    float delta = b * b - 4.f * a * c;
    float r1 = (-b + sqrt(delta)) / (2.f * a);
    float r2 = (-b - sqrt(delta)) / (2.f * a);
    if (fabs(r1) >= fabs(r2)) { roots[0] = r1; roots[1] = r2; }
    else                      { roots[0] = r2; roots[1] = r1; }
}

inline void eigen_elmts_2x2(float m00, float m01, float m10, float m11,
                            thread float l[2], thread float e1[2], thread float e2[2]) {
    float b = -(m00 + m11);
    float c = m00 * m11 - m01 * m10;
    real_polyroots_2(1.f, b, c, l);

    if (m01 == 0.f && m00 == m11) {
        e1[0] = 1.f; e1[1] = 0.f;
        e2[0] = 0.f; e2[1] = 1.f;
        return;
    }
    e1[0] = m00 + m01 - l[1];
    e1[1] = m10 + m11 - l[1];
    if (e1[0] == 0.f) {
        e1[1] = 1.f;
        e2[0] = 1.f;
        e2[1] = 0.f;
    } else if (e1[1] == 0.f) {
        e1[0] = 1.f;
        e2[0] = 0.f;
        e2[1] = 1.f;
    } else {
        float norm_ = sqrt(e1[0] * e1[0] + e1[1] * e1[1]);
        e1[0] /= norm_;
        e1[1] /= norm_;
        float sign = copysign(1.f, e1[0]);
        e2[1] = fabs(e1[0]);
        e2[0] = -e1[1] * sign;
    }
}

// kernels.py compute_k. p.selection: 0 = hard_threshold (460-main), else linear
// (1.4 default). Twin of the CPU compute_k in kernels.cpp.
inline void compute_k_cpu(float l1, float l2, thread float& k1, thread float& k2,
                          constant KernelEstParams& p) {
    float A = 1.f + sqrt((l1 - l2) / (l1 + l2));
    float D = min(1.f, max(0.f, 1.f - sqrt(l1) / p.D_tr + p.D_th));
    float kk1, kk2;
    if (p.selection == 0u) {
        // hard_threshold: snap past A=1.95, else isotropic (NaN A -> isotropic).
        if (A > 1.95f) { kk1 = 1.f / p.k_shrink; kk2 = p.k_stretch; }
        else           { kk1 = 1.f; kk2 = 1.f; }
    } else {
        // linear (1.4 default): continuous ramp; guard the flat patch (A NaN when
        // l1+l2==0) to isotropic, matching the CPU path.
        if (l1 + l2 > 0.f && isfinite(A)) {
            kk1 = (2.f - A) + (A - 1.f) / p.k_shrink;
            kk2 = (2.f - A) + (A - 1.f) * p.k_stretch;
        } else { kk1 = 1.f; kk2 = 1.f; }
    }
    k1 = p.k_detail * ((1.f - D) * kk1 + D * p.k_denoise);
    k2 = p.k_detail * ((1.f - D) * kk2 + D * p.k_denoise);
}

kernel void kernel_gat(device float* out [[buffer(0)]],
                       device const float* grey [[buffer(1)]],
                       constant KernelEstParams& p [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.grey_w || gid.y >= p.grey_h) return;
    uint i = gid.y * p.grey_w + gid.x;
    out[i] = gat_sample(grey[i], p.alpha, p.beta);
}

kernel void kernel_decimate_grey(device float* grey [[buffer(0)]],
                                 device const float* raw [[buffer(1)]],
                                 constant KernelEstParams& p [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.grey_w || gid.y >= p.grey_h) return;
    uint y = gid.y, x = gid.x;
    if (p.bayer) {
        uint y0 = y * 2u, x0 = x * 2u;
        float s = raw[y0 * p.raw_w + x0] + raw[y0 * p.raw_w + x0 + 1u] +
                  raw[(y0 + 1u) * p.raw_w + x0] + raw[(y0 + 1u) * p.raw_w + x0 + 1u];
        grey[y * p.grey_w + x] = 0.25f * s;
    } else {
        grey[y * p.grey_w + x] = raw[y * p.raw_w + x];
    }
}

kernel void kernel_gradients(device float* grad [[buffer(0)]],
                             device const float* grey [[buffer(1)]],
                             constant KernelEstParams& p [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint gh = p.grey_h - 1u, gw = p.grey_w - 1u;
    if (gid.x >= gw || gid.y >= gh) return;
    uint y = gid.y, x = gid.x;
    float tl = grey[y * p.grey_w + x];
    float tr = grey[y * p.grey_w + x + 1u];
    float bl = grey[(y + 1u) * p.grey_w + x];
    float br = grey[(y + 1u) * p.grey_w + x + 1u];
    uint o = (y * gw + x) * 2u;
    grad[o + 0u] = 0.25f * ((tr - tl) + (br - bl));
    grad[o + 1u] = 0.25f * ((bl - tl) + (br - tr));
}

kernel void kernel_estimate_cov(device float* covs [[buffer(0)]],
                                device const float* grad [[buffer(1)]],
                                constant KernelEstParams& p [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.grey_w || gid.y >= p.grey_h) return;
    int y = int(gid.y), x = int(gid.x);
    int grad_h = int(p.grey_h) - 1;
    int grad_w = int(p.grey_w) - 1;

    float s00 = 0.f, s01 = 0.f, s11 = 0.f;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int gy = y - 1 + i, gx = x - 1 + j;
            if (gy < 0 || gy >= grad_h || gx < 0 || gx >= grad_w) continue;
            uint gi = (uint(gy) * uint(grad_w) + uint(gx)) * 2u;
            float gxv = grad[gi + 0u];
            float gyv = grad[gi + 1u];
            s00 += gxv * gxv;
            s01 += gxv * gyv;
            s11 += gyv * gyv;
        }
    }

    float l[2], e1[2], e2[2];
    eigen_elmts_2x2(s00, s01, s01, s11, l, e1, e2);

    float k1, k2;
    compute_k_cpu(l[0], l[1], k1, k2, p);

    float k1s = k1 * k1, k2s = k2 * k2;
    const uint stride = (p.cov_stride == 3u) ? 3u : 4u;
    uint base = (gid.y * p.grey_w + gid.x) * stride;
    const float xx = k1s * e1[0] * e1[0] + k2s * e2[0] * e2[0];
    const float xy = k1s * e1[0] * e1[1] + k2s * e2[0] * e2[1];
    const float yy = k1s * e1[1] * e1[1] + k2s * e2[1] * e2[1];
    covs[base + 0u] = xx;
    covs[base + 1u] = xy;
    if (stride == 4u) {
        covs[base + 2u] = xy;   // yx, a duplicate of xy; never read
        covs[base + 3u] = yy;
    } else {
        covs[base + 2u] = yy;
    }
}

// kernel_estimate_cov with the 16-gradient Bayer structure tensor (t16_structure, the
// same text kernels.cpp runs) in place of the 4 grey gradients; reads the raw directly.
// t16 = (ry, rx, by, bx, blue_top, diag, 0, 0).
kernel void kernel_estimate_cov16(device float* covs [[buffer(0)]],
                                  device const float* raw [[buffer(1)]],
                                  constant KernelEstParams& p [[buffer(2)]],
                                  constant int* t16 [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.grey_w || gid.y >= p.grey_h) return;
    float S[3];
    t16_structure(raw, int(p.raw_w), int(p.grey_h), int(p.grey_w),
                  t16[0], t16[1], t16[2], t16[3], t16[4], t16[5],
                  p.alpha, p.beta, int(gid.y), int(gid.x), S);

    float l[2], e1[2], e2[2];
    eigen_elmts_2x2(S[0], S[1], S[1], S[2], l, e1, e2);

    float k1, k2;
    compute_k_cpu(l[0], l[1], k1, k2, p);

    float k1s = k1 * k1, k2s = k2 * k2;
    const uint stride = (p.cov_stride == 3u) ? 3u : 4u;
    uint base = (gid.y * p.grey_w + gid.x) * stride;
    const float xx = k1s * e1[0] * e1[0] + k2s * e2[0] * e2[0];
    const float xy = k1s * e1[0] * e1[1] + k2s * e2[0] * e2[1];
    const float yy = k1s * e1[1] * e1[1] + k2s * e2[1] * e2[1];
    covs[base + 0u] = xx;
    covs[base + 1u] = xy;
    if (stride == 4u) {
        covs[base + 2u] = xy;
        covs[base + 3u] = yy;
    } else {
        covs[base + 2u] = yy;
    }
}

// =============================================================================
// Robustness — 1:1 with robustness.cpp (noise curves stay on CPU / uploaded LUT)
// =============================================================================

struct RobGuideParams {
    uint raw_h, raw_w, guide_h, guide_w;
    uint bayer; // 1 = Bayer → RGB guide
    uint cfa00, cfa01, cfa10, cfa11;
    float wb0, wb1, wb2;  // WB-undo factors (Algorithm 7 camera-native recovery)
    uint perceptual_sqrt; // 1 = map the guide to sqrt(max(x,0)) (perceptual/VST)
};

struct RobStatsParams {
    uint h, w, nch;
    // 1 = RCam dilate: grow rejection by a weighted 5x5 sum of (1-R) / 3 and
    // re-invert (Super Res Zoom's dilate pass), instead of the Eq.9 5x5 MIN.
    // Only rob_local_min_5x5 reads it (was _pad0).
    uint rcam_dilate;
    // Soft 5x5 dilation strength for the RCam path (Config::rcam_dilate_soft):
    // 1 = full dilation (hard min, or the RCam grow when rcam_dilate), <1 blends
    // it with the pre-dilation value. Only rob_local_min_5x5 reads it.
    float dilate_soft;
};

struct RobDogsonParams {
    uint in_h, in_w, out_h, out_w, nch;
    uint is_ref;      // 1 = no flow
    uint tile_size;
    uint flow_ny, flow_nx;
    float s;          // always 2.f (Python CUDA hardcode)
    uint flow_bilinear;  // 1 = interpolate the tile flow (was _pad0)
    // Global pre-align homography (ISA / homography warp-then-refine): the comp
    // statistics must be warped by comp_pos = H*(raw+flow) to match the comp
    // pixels the merge fetches, else a warped comp is scored at the wrong place
    // and R goes dark. Composed only for the comparison stats (is_ref==0).
    float hmat[9];        // row-major 3x3, lr/raw coords
    uint use_homography;  // 1 = apply hmat (was _pad1)
    // 1 = sample the per-tile AFFINE flow (Config::affine_flow_enabled) when
    // warping the comparison statistics, so the mask scores exactly the
    // correspondence the merge fetches (flow_sample_affine, same as the merge).
    uint affine_flow;
    // Dense per-pixel flow (Config::dense_flow_enabled): warp the comparison
    // statistics by the dense field, the same correspondence the merge fetches.
    uint dense_flow;
    uint dense_w, dense_h;
    float dense_sx, dense_sy;
    // 1 = sample the guide stats with a cubic B-spline (MFM SampleBicubic)
    // instead of Dodgson quadratic (Config::robustness_bicubic_guide).
    uint bicubic;
    // 1 = sample the guide stats with a bicubic Catmull-Rom (RCam SampleBicubic).
    // Takes precedence over `bicubic`. Set for the RCam path so the raw-res stats
    // upscale/warp matches Super Res Zoom's interpolant.
    uint catmull;
    // the frame's flow-grid offset (raw px; Config::align_grid_offset_enabled): tile of raw x = floor((x + off) / ts)
    int tile_off_x;
    int tile_off_y;
};

struct RobMaskParams {
    uint h, w, nch;
    uint tile_size;
    uint flow_ny;
    uint flow_nx;
    uint curve_n;     // 1001
    uint bayer;
    float r_t;
    uint hf_enabled;
    float hf_variance_loss_threshold;
    float alpha, beta;
    // Field order and size must stay in lockstep with RobMaskParamsCPU in
    // metal_gpu.mm, which static_asserts the size.
    float flow_reject_1d_residual_threshold;
    uint aperture_reject_enabled;
    float r_s1;   // motion prior applied to aperture-limited tiles (was _pad0)
    uint save_s_select;  // 1 = also emit the per-pixel s1/s2 selector
    uint ambiguous_enabled;  // 1 = demote tiles whose BM match was ambiguous
    uint flow_bilinear;  // 1 = interpolate the tile flow (was _pad1)
    uint sqrt_index;  // 1 = index the noise curve by mean^2 (sqrt guide, 1.4)
    uint per_pixel_s;  // 1 = sample s bilinearly per pixel (Wronski per-pixel M)
    uint geom_reject_enabled;   // 1 = geometry-aware rejection (Config::motion_geom_reject)
    float geom_reject_threshold;
    // Exposure-invariant geom rejection (Config::motion_geom_relative): weight |E|
    // by contrast |grad g|/g (noise-floor-subtracted) instead of absolute |grad g|.
    uint geom_relative;
    float geom_noise_floor_mult;
    float geom_reject_threshold_relative;
    // Edge-misalignment rejection (Config::edge_misalign_*). comp_means is NOT
    // warped in this path, so the kernel samples it at the per-tile flow offset.
    uint edge_misalign_enabled;
    uint edge_misalign_radius;
    float edge_misalign_edge_snr;
    float edge_misalign_shift_z;
    float edge_misalign_ghost_z;
    float edge_misalign_min_conf;
    uint affine_flow;  // 1 = per-tile affine flow (Config::affine_flow_enabled)
    // Global homography (Config::global_homography_enabled). Row-major 3x3 in
    // lr/raw coords; composed onto the comp sample position when use_homography.
    // Named hmat (not h) because RobMaskParams::h is the guide height.
    float hmat[9];
    uint use_homography;
    uint per_channel;  // 1 = write a separate R per guide channel (ISA per-channel)
    // RCam-form robustness (Config::robustness_rcam_enabled). Multiplies the
    // standard mask's exponent by rcam_boost only where the tile flow is irregular
    // AND the region is textured; 1 elsewhere (identical to the default mask).
    uint rcam_enabled;
    float rcam_boost;
    float rcam_tex_gate;
    float rcam_irr_gate;
    float rcam_mult;
    float rcam_thresh;
    // Green-difference aliasing tolerance (Config::rcam_green_k): raises std_dev
    // from the green channel's local high-frequency content. 0 = off.
    float rcam_green_k;
    // 1 = sample the comparison stats SMOOTHLY (Dodgson) at the exact sub-pixel
    // flow position instead of nearest, so the mask's correspondence matches the
    // merge's (Config::robustness_guide_res_bilinear). Keep in lockstep with
    // RobMaskParamsCPU.
    uint guide_res_bilinear;
    // RCam per-channel noise variance (noise_var_rgb): the robustness-scaled
    // noise model Var = rcam_na * clamp(luma,0,1) + rcam_nb, halved on the green
    // guide channel (it is the average of two Bayer greens). Twin of
    // guide_noise_var() in robustness.cpp; used only by the rcam branch.
    float rcam_na;
    float rcam_nb;
    // kFilterVarianceScale (Config::rcam_filter_var_scale): scales the noise AND the
    // measured variances (not d^2) in the rcam distance. Keep in lockstep with
    // RobMaskParamsCPU.
    float rcam_fvs;
    // the frame's flow-grid offset (raw px; Config::align_grid_offset_enabled): tile of raw x = floor((x + off) / ts)
    int tile_off_x;
    int tile_off_y;
};

// Bilinear sample of the per-tile motion scale S at a tile coordinate (already
// tile-centred). Twin of sample_s_bilinear in robustness.cpp.
inline float rob_sample_s_bilinear(device const float* S, uint fny, uint fnx,
                                   float tcy, float tcx) {
    int y0 = int(floor(tcy)), x0 = int(floor(tcx));
    float ay = tcy - float(y0), ax = tcx - float(x0);
    uint iy0 = uint(clamp(y0,     0, int(fny) - 1));
    uint iy1 = uint(clamp(y0 + 1, 0, int(fny) - 1));
    uint ix0 = uint(clamp(x0,     0, int(fnx) - 1));
    uint ix1 = uint(clamp(x0 + 1, 0, int(fnx) - 1));
    float s00 = S[iy0 * fnx + ix0], s01 = S[iy0 * fnx + ix1];
    float s10 = S[iy1 * fnx + ix0], s11 = S[iy1 * fnx + ix1];
    float top = s00 + (s01 - s00) * ax;
    float bot = s10 + (s11 - s10) * ax;
    return top + (bot - top) * ay;
}

inline float dogson_quadratic(float x) {
    float ax = fabs(x);
    if (ax <= 0.5f) return -2.f * ax * ax + 1.f;
    if (ax <= 1.5f) return ax * ax - 2.5f * ax + 1.5f;
    return 0.f;
}

// Cubic B-spline basis weights (MFM SampleBicubic w0..w3) for fractional a.
// Twin of cubic_bspline_w in robustness.cpp. All non-negative, sum to 1.
inline void cubic_bspline_w(float a, thread float w[4]) {
    w[0] = (1.f / 6.f) * (a * (a * (-a + 3.f) - 3.f) + 1.f);
    w[1] = (1.f / 6.f) * (a * a * (3.f * a - 6.f) + 4.f);
    w[2] = (1.f / 6.f) * (a * (a * (-3.f * a + 3.f) + 3.f) + 1.f);
    w[3] = (1.f / 6.f) * (a * a * a);
}

// Catmull-Rom cubic weights (a = -0.5 cubic convolution): the INTERPOLATING
// bicubic that passes through the sample points, sums to 1, can go slightly
// negative. NOTE: this is NOT RCam's SampleBicubic -- the recovered shader uses
// the cubic B-SPLINE (cubic_bspline_w). Retained only for experiments. Taps at
// offsets {-1,0,1,2}; `a` is the fractional position past tap 1. Twin of
// cubic_catmull_w in robustness.cpp.
inline void cubic_catmull_w(float a, thread float w[4]) {
    float a2 = a * a, a3 = a2 * a;
    w[0] = 0.5f * (-a3 + 2.f * a2 - a);
    w[1] = 0.5f * (3.f * a3 - 5.f * a2 + 2.f);
    w[2] = 0.5f * (-3.f * a3 + 4.f * a2 + a);
    w[3] = 0.5f * (a3 - a2);
}

inline int clamp_edge(int v, int hi) {
    float f = clamp(float(v), 0.f, float(hi));
    return int(f);
}

inline float rob_brightness(device const float* means,
                            uint h, uint w, uint nch,
                            int y, int x) {
    if (y < 0 || y >= int(h) || x < 0 || x >= int(w) || nch == 0u) return 0.f;
    float sum = 0.f;
    for (uint ch = 0u; ch < nch; ++ch)
        sum += means[(uint(y) * w + uint(x)) * nch + ch];
    return clamp(sum / float(nch), 0.f, 1.f);
}

inline float rob_sample_bilinear_or_inf(device const float* img,
                                        uint h, uint w, uint nch,
                                        float y, float x, uint ch) {
    if (!(y >= 0.f && y < float(h) && x >= 0.f && x < float(w))) return INFINITY;
    int y0 = int(floor(y));
    int x0 = int(floor(x));
    int y1 = min(y0 + 1, int(h) - 1);
    int x1 = min(x0 + 1, int(w) - 1);
    float fy = y - float(y0);
    float fx = x - float(x0);
    uint o00 = (uint(y0) * w + uint(x0)) * nch + ch;
    uint o01 = (uint(y0) * w + uint(x1)) * nch + ch;
    uint o10 = (uint(y1) * w + uint(x0)) * nch + ch;
    uint o11 = (uint(y1) * w + uint(x1)) * nch + ch;
    float top = img[o00] + (img[o01] - img[o00]) * fx;
    float bot = img[o10] + (img[o11] - img[o10]) * fx;
    return top + (bot - top) * fy;
}

// 460-parity robustness color-distance sampling: 460 takes the comp local-mean
// at round(idx+flow) (nearest), with an inbound test on the rounded index; out
// of bounds -> +inf so R = 0. 460's round() is numba-CUDA device round, which
// rounds halfway away from zero (same as CPU sample_dogson's std::lround note),
// and Metal round() matches that tie rule. See cuda_compute_patch_dist in
// robustness.py.
inline float rob_sample_nearest_or_inf(device const float* img,
                                       uint h, uint w, uint nch,
                                       float y, float x, uint ch) {
    int yi = int(round(y));
    int xi = int(round(x));
    if (!(yi >= 0 && yi < int(h) && xi >= 0 && xi < int(w))) return INFINITY;
    return img[(uint(yi) * w + uint(xi)) * nch + ch];
}

// Smooth (Dodgson quadratic) sample of a stat buffer at the exact sub-pixel
// position, +inf out of bounds -- exact twin of sample_dogson in robustness.cpp.
// Used by the guide-res robustness path (robustness_guide_res_bilinear) so the
// mask scores the comparison at the SAME exact-flow position the merge fetches,
// instead of the quantized nearest-pixel the 460-parity path used.
inline float rob_sample_dogson_or_inf(device const float* img,
                                      uint h, uint w, uint nch,
                                      float y, float x, uint ch) {
    if (!(y >= 0.f && y < float(h) && x >= 0.f && x < float(w))) return INFINITY;
    int cy = int(round(y)), cx = int(round(x));
    float acc = 0.f, buf = 0.f;
    for (int i = -1; i <= 1; ++i) {
        int y_ = clamp_edge(cy + i, int(h) - 1);
        float wy = dogson_quadratic(float(y_) - y);
        for (int j = -1; j <= 1; ++j) {
            int x_ = clamp_edge(cx + j, int(w) - 1);
            float wgt = wy * dogson_quadratic(float(x_) - x);
            buf += img[(uint(y_) * w + uint(x_)) * nch + ch] * wgt;
            acc += wgt;
        }
    }
    return buf / acc;
}

// Catmull-Rom bicubic sample of a stat buffer at the exact sub-pixel position,
// +inf out of bounds -- RCam's SampleBicubic. Twin of sample_catmull in
// robustness.cpp. Used by the rcam branch so the comparison stats are sampled
// exactly as Super Res Zoom samples the guide.
inline float rob_sample_catmull_or_inf(device const float* img,
                                       uint h, uint w, uint nch,
                                       float y, float x, uint ch) {
    if (!(y >= 0.f && y < float(h) && x >= 0.f && x < float(w))) return INFINITY;
    int iy = int(floor(y)), ix = int(floor(x));
    float wy[4], wx[4];
    cubic_catmull_w(y - float(iy), wy);
    cubic_catmull_w(x - float(ix), wx);
    float buf = 0.f;
    for (int m = 0; m < 4; ++m) {
        int y_ = clamp_edge(iy - 1 + m, int(h) - 1);
        for (int n = 0; n < 4; ++n) {
            int x_ = clamp_edge(ix - 1 + n, int(w) - 1);
            buf += img[(uint(y_) * w + uint(x_)) * nch + ch] * (wy[m] * wx[n]);
        }
    }
    return buf;  // Catmull-Rom weights sum to 1 exactly, so no renormalisation.
}

// Cubic B-spline bicubic sample of a stat buffer at the exact sub-pixel position,
// +inf out of bounds -- RCam's SampleBicubic. Twin of sample_bicubic in
// robustness.cpp (the 16-tap form; RCam folds it into 4 bilinear fetches). Used by
// the rcam branch so the comparison stats are sampled exactly as Super Res Zoom
// samples the guide. Renormalises by the accumulated weight for edge-clamp parity.
inline float rob_sample_bspline_or_inf(device const float* img,
                                       uint h, uint w, uint nch,
                                       float y, float x, uint ch) {
    if (!(y >= 0.f && y < float(h) && x >= 0.f && x < float(w))) return INFINITY;
    int iy = int(floor(y)), ix = int(floor(x));
    float wy[4], wx[4];
    cubic_bspline_w(y - float(iy), wy);
    cubic_bspline_w(x - float(ix), wx);
    float buf = 0.f, w_acc = 0.f;
    for (int m = 0; m < 4; ++m) {
        int y_ = clamp_edge(iy - 1 + m, int(h) - 1);
        for (int n = 0; n < 4; ++n) {
            int x_ = clamp_edge(ix - 1 + n, int(w) - 1);
            float wgt = wy[m] * wx[n];
            buf += img[(uint(y_) * w + uint(x_)) * nch + ch] * wgt;
            w_acc += wgt;
        }
    }
    return buf / w_acc;
}

// ===================== RCam MFM exact operator =====================
// Parameters for rob_rcam_mfm. Twin of RcamMfmParamsCPU in metal_gpu.mm
// (identical field order and types -- all 4-byte scalars, so no padding). The
// guides are the 4-channel sqrt guide (rgb + signed variance) built on the host.
struct RcamMfmParams {
    uint  h;              // guide height
    uint  w;              // guide width
    uint  tile_size;
    uint  flow_ny;
    uint  flow_nx;
    uint  use_homography;
    float hmat[9];
    float k_rgb;
    float k_green;
    float rob_noise;
    float mult_rgb;
    float mult_green;
    float boost;
    float boost_var_mult;
    float motion_thresh;  // raw-px (= uv threshold * raw width), precomputed on host
    float na;             // noise model alpha (robustness-scaled)
    float nb;             // noise model beta  (robustness-scaled)
    uint  noise_model;    // §3: 1 = subtract the Monte-Carlo LUT noise (buffer 6)
    // rcam_mfm_raw_res: evaluate on the input-frame (raw) grid (out_h x out_w),
    // Dodgson-upsampling the stats. raw_res==0 => out==h/w and the guide-res path runs.
    uint  out_h;
    uint  out_w;
    uint  raw_res;
    // RCam REJECTION_ONLY (guide-res only): sample ref+comp with the biquadratic
    // (rob_sample_biquad_abs) instead of the B-spline. The host passes the matching
    // biquadratic k in k_rgb/k_green, so only the sampler selection lives here.
    uint  rejection_only;
    // rcam_mfm_flow_bilinear: 1 = bilinear tile flow + motion extent (the merge reads
    // the same field); 0 = the containing tile's vector (= the merge's nearest fetch).
    uint  flow_bilinear;
    // MFM Unblocker: 1 = buffer 7 holds the per-tile map (host rcam_unblocker_map);
    // fused as min(1 - unblocker, weight) where motion_extent > motion_thresh.
    uint  unblocker;    // 128 bytes
    // the frame's flow-grid offset (raw px; Config::align_grid_offset_enabled): tile of raw x = floor((x + off) / ts)
    int   tile_off_x;
    int   tile_off_y;
};

// §5 LUT read: uv.x = luma*0.9+0.05 -> texel position 9*luma over 10 columns;
// bilinear. row 0 = reference, row 1 = comparison. 10 cols x 4 ch per row. Twin
// of rcam_lut_sample in robustness.cpp.
inline float rcam_lut_sample(device const float* lut, float luma, uint row, uint ch) {
    float tx = clamp(9.f * luma, 0.f, 9.f);
    int i0 = int(floor(tx));
    int i1 = min(i0 + 1, 9);
    float f = tx - float(i0);
    float a = lut[(row * 10u + uint(i0)) * 4u + ch];
    float b = lut[(row * 10u + uint(i1)) * 4u + ch];
    return a + (b - a) * f;
}

// §5.4 SampleBicubicAbsolute: cubic B-spline with abs() taps, edge-clamped (the
// caller mirrors first). Twin of sample_bicubic_abs in robustness.cpp. Weights
// sum to 1; renormalised for edge-clamp parity.
inline float rob_sample_bspline_abs(device const float* img,
                                    uint h, uint w, uint nch,
                                    float y, float x, uint ch) {
    int iy = int(floor(y)), ix = int(floor(x));
    float wy[4], wx[4];
    cubic_bspline_w(y - float(iy), wy);
    cubic_bspline_w(x - float(ix), wx);
    float buf = 0.f, w_acc = 0.f;
    for (int m = 0; m < 4; ++m) {
        int y_ = clamp_edge(iy - 1 + m, int(h) - 1);
        for (int n = 0; n < 4; ++n) {
            int x_ = clamp_edge(ix - 1 + n, int(w) - 1);
            float wgt = wy[m] * wx[n];
            buf += fabs(img[(uint(y_) * w + uint(x_)) * nch + ch]) * wgt;
            w_acc += wgt;
        }
    }
    return (w_acc != 0.f) ? buf / w_acc : buf;
}

// Edge-clamped bilinear tap (one of the four SampleBiquadraticAbsolute reads).
inline float rob_bilin_clamp(device const float* img, uint h, uint w, uint nch,
                             float y, float x, uint ch) {
    y = clamp(y, 0.f, float(h) - 1.f);
    x = clamp(x, 0.f, float(w) - 1.f);
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1 = min(y0 + 1, int(h) - 1), x1 = min(x0 + 1, int(w) - 1);
    float fy = y - float(y0), fx = x - float(x0);
    float a = img[(uint(y0) * w + uint(x0)) * nch + ch];
    float b = img[(uint(y0) * w + uint(x1)) * nch + ch];
    float c = img[(uint(y1) * w + uint(x0)) * nch + ch];
    float d = img[(uint(y1) * w + uint(x1)) * nch + ch];
    float top = a + (b - a) * fx, bot = c + (d - c) * fx;
    return top + (bot - top) * fy;
}

// §5.4 SampleBiquadraticAbsolute (RCam REJECTION_ONLY): Dodgson biquadratic as 4
// abs()'d bilinear taps at uv +- c, c = f*f - f + 0.5. Twin of sample_biquad_abs in
// robustness.cpp (same tap order). OOB -> INFINITY (matches the B-spline/Dodgson twins).
inline float rob_sample_biquad_abs(device const float* img, uint h, uint w, uint nch,
                                   float gy, float gx, uint ch) {
    if (!(gy >= 0.f && gy < float(h) && gx >= 0.f && gx < float(w))) return INFINITY;
    float Py = gy + 0.5f, Px = gx + 0.5f;
    float fy = Py - floor(Py), fx = Px - floor(Px);
    float cy = fy * fy - fy + 0.5f, cx = fx * fx - fx + 0.5f;
    float y0 = gy - cy, y1 = gy + cy, x0 = gx - cx, x1 = gx + cx;
    float s = fabs(rob_bilin_clamp(img, h, w, nch, y0, x0, ch))
            + fabs(rob_bilin_clamp(img, h, w, nch, y1, x0, ch))
            + fabs(rob_bilin_clamp(img, h, w, nch, y1, x1, ch))
            + fabs(rob_bilin_clamp(img, h, w, nch, y0, x1, ch));
    return s * 0.25f;
}

// §5.3 MirrorUVs in guide-pixel space: reflect a coordinate back into [0, n-1].
inline float rcam_mirror(float v, float n) {
    float hi = n - 1.f;
    if (v < 0.f) v = -v;
    if (v > hi)  v = 2.f * hi - v;
    return clamp(v, 0.f, hi);
}

// §5 the ComputeFrameWeight operator (guide resolution, sqrt space). Writes the
// pre-dilation KEEP weight; the host applies §7 (robustness_rcam_dilate). Twin of
// compute_robustness_rcam_mfm in robustness.cpp. Uses the piecewise per-tile
// flow (§4.3) -- no affine/dense (rcam-faithful flow is per-tile) -- plus the
// optional global homography.
kernel void rob_rcam_mfm(device float* R [[buffer(0)]],
                           device const float* refg [[buffer(1)]],   // 4ch ref guide (pre-filtered)
                           device const float* compg [[buffer(2)]],  // 4ch comp guide
                           device const float* flow [[buffer(3)]],   // 2 per tile
                           device const float* irr [[buffer(4)]],    // 1 per tile (local motion extent, raw px)
                           constant RcamMfmParams& p [[buffer(5)]],
                           device const float* lut [[buffer(6)]],    // §3 MC noise LUT (2x10x4); dummy if noise_model==0
                           device const float* unb [[buffer(7)]],    // MFM Unblocker per tile; dummy if unblocker==0
                           uint2 gid [[thread_position_in_grid]]) {
    uint out_h = (p.raw_res != 0u) ? p.out_h : p.h;
    uint out_w = (p.raw_res != 0u) ? p.out_w : p.w;
    if (gid.x >= out_w || gid.y >= out_h) return;
    uint tx = gid.x, ty = gid.y;
    // Guide coordinate of this pixel. Resample (raw_res != 0 => raw OR merge grid):
    // Dodgson guide->target, g = (t+0.5)*(guide_dim/target_dim) - 0.5 (x0.5 for raw,
    // x0.25 for the 48MP merge grid), clamped. Guide-res: the integer guide pixel.
    float gy, gx;
    if (p.raw_res != 0u) {
        float gpt_y = float(p.h) / float(max(out_h, 1u));
        float gpt_x = float(p.w) / float(max(out_w, 1u));
        gy = clamp((float(ty) + 0.5f) * gpt_y - 0.5f, 0.f, float(p.h) - 1.f);
        gx = clamp((float(tx) + 0.5f) * gpt_x - 0.5f, 0.f, float(p.w) - 1.f);
    } else { gy = float(ty); gx = float(tx); }
    // §5.1 flow + motion extent. p.flow_bilinear (rcam_mfm_flow_bilinear): blend the 4
    // tiles around this raw position (tile centre at (i+0.5)*tile -> tile coord =
    // raw/tile - 0.5, edge-clamped; twin of rcam_tile_bilinear) = the merge's smooth
    // field. Off: the containing tile (weights forced to 0 -> exactly tile fy0/fx0 below,
    // computed from the un-shifted coordinate) = the merge's nearest fetch.
    const float tbias = (p.flow_bilinear != 0u) ? 0.5f : 0.f;
    // through the frame's flow-grid offset (tile t covers raw [t ts - off, (t + 1) ts - off))
    float t_y = (2.f * gy + 0.5f + float(p.tile_off_y)) / float(max(p.tile_size, 1u)) - tbias;
    float t_x = (2.f * gx + 0.5f + float(p.tile_off_x)) / float(max(p.tile_size, 1u)) - tbias;
    int fy0 = int(floor(t_y)), fx0 = int(floor(t_x));
    float wfy = t_y - float(fy0), wfx = t_x - float(fx0);
    if (p.flow_bilinear == 0u) { wfy = 0.f; wfx = 0.f; }   // nearest: tile (fy0, fx0) only
    int ny1 = max(int(p.flow_ny) - 1, 0), nx1 = max(int(p.flow_nx) - 1, 0);
    uint ay = uint(clamp(fy0, 0, ny1)), byy = uint(clamp(fy0 + 1, 0, ny1));
    uint axx = uint(clamp(fx0, 0, nx1)), bxx = uint(clamp(fx0 + 1, 0, nx1));
    uint i00 = (ay * p.flow_nx + axx) * 2u, i01 = (ay * p.flow_nx + bxx) * 2u;
    uint i10 = (byy * p.flow_nx + axx) * 2u, i11 = (byy * p.flow_nx + bxx) * 2u;
    float fdx = mix(mix(flow[i00 + 0u], flow[i01 + 0u], wfx), mix(flow[i10 + 0u], flow[i11 + 0u], wfx), wfy);
    float fdy = mix(mix(flow[i00 + 1u], flow[i01 + 1u], wfx), mix(flow[i10 + 1u], flow[i11 + 1u], wfx), wfy);
    float sx = gx + 0.5f * fdx;
    float sy = gy + 0.5f * fdy;
    if (p.use_homography != 0u) {
        float X = 2.f * sx, Y = 2.f * sy;
        float hx = p.hmat[0] * X + p.hmat[1] * Y + p.hmat[2];
        float hy = p.hmat[3] * X + p.hmat[4] * Y + p.hmat[5];
        float hw = p.hmat[6] * X + p.hmat[7] * Y + p.hmat[8];
        if (hw != 0.f) { hx /= hw; hy /= hw; }
        sx = 0.5f * hx; sy = 0.5f * hy;
    }
    sx = rcam_mirror(sx, float(p.w));                 // §5.3
    sy = rcam_mirror(sy, float(p.h));
    // §5.4 reference (unwarped) + comparison (warped). Raw-res: both signed Dodgson from
    // the guide, abs only on the variance (ch 3). Guide-res (RCam BaseFrameRefColor +
    // Rejection, non-REJECTION_ONLY bicubic variant -- the one our kFilterVarianceScale
    // targets): BOTH ref and comp are bicubic-B-spline-abs sampled, green-only flag from
    // a POINT sample of the variance sign. Twin of compute_robustness_rcam_mfm's CPU
    // guide-res branch (shared kernel + prefilter-both keeps identical frames at d==0).
    // RCam BaseFrameRefColor + Rejection current_values, IDENTICAL on every path:
    // SampleBicubicAbsolute (rj=0) or SampleBiquadraticAbsolute (rj=1 = REJECTION_ONLY) of
    // ref (unwarped) + comp (warped), abs taps, green-only sign from a POINT sample. Only
    // gy/gx/sy/sx differ (integer guide vs Dodgson-upsampled). Twin of the CPU operator.
    float ref_var_signed, refc[3], curc[3], cur_a;
    {
        bool rj = (p.rejection_only != 0u);   // biquadratic (REJECTION_ONLY) vs B-spline
        uint iyy = uint(clamp(float(int(round(gy))), 0.f, float(p.h) - 1.f));
        uint ixx = uint(clamp(float(int(round(gx))), 0.f, float(p.w) - 1.f));
        bool green_pt = refg[(iyy * p.w + ixx) * 4u + 3u] < 0.f;
        float ref_mag = fabs(rj ? rob_sample_biquad_abs(refg, p.h, p.w, 4u, gy, gx, 3u)
                                : rob_sample_bspline_abs(refg, p.h, p.w, 4u, gy, gx, 3u));
        ref_var_signed = green_pt ? -ref_mag : ref_mag;
        for (uint ch = 0u; ch < 3u; ++ch) {
            refc[ch] = rj ? rob_sample_biquad_abs(refg, p.h, p.w, 4u, gy, gx, ch)
                          : rob_sample_bspline_abs(refg, p.h, p.w, 4u, gy, gx, ch);
            curc[ch] = rj ? rob_sample_biquad_abs(compg, p.h, p.w, 4u, sy, sx, ch)
                          : rob_sample_bspline_abs(compg, p.h, p.w, 4u, sy, sx, ch);
        }
        cur_a = rj ? rob_sample_biquad_abs(compg, p.h, p.w, 4u, sy, sx, 3u)
                   : rob_sample_bspline_abs(compg, p.h, p.w, 4u, sy, sx, 3u);
    }
    bool green_only = ref_var_signed < 0.f;
    float ref_a = fabs(ref_var_signed);
    // §5.5 noise at reference luma. MC model on: ref/cur from the LUT rows at full
    // strength (paper subtraction). Off: affine stand-in (green halved) x rob_noise.
    float luma = green_only ? refc[1] : (refc[0] + refc[1] + refc[2]) / 3.f;
    float ref_noise[3], cur_noise[3];
    if (p.noise_model != 0u) {
        for (uint ch = 0u; ch < 3u; ++ch) {
            ref_noise[ch] = rcam_lut_sample(lut, luma, 0u, ch);
            cur_noise[ch] = rcam_lut_sample(lut, luma, 1u, ch);
        }
    } else {
        float nbase = max(p.na * clamp(luma, 0.f, 1.f) + p.nb, 0.f);
        float nl[3]; nl[0] = nbase; nl[1] = 0.5f * nbase; nl[2] = nbase;
        for (uint ch = 0u; ch < 3u; ++ch) { ref_noise[ch] = p.rob_noise * nl[ch]; cur_noise[ch] = p.rob_noise * nl[ch]; }
    }
    // §5.6 filter-variance scale.
    float k = green_only ? p.k_green : p.k_rgb;
    for (uint ch = 0u; ch < 3u; ++ch) { ref_noise[ch] *= k; cur_noise[ch] *= k; }
    ref_a *= k; cur_a *= k;
    // §5.7 variances.
    float pixel_variance = 2.f * min(ref_a, cur_a);
    float noise_variance[3];
    for (uint ch = 0u; ch < 3u; ++ch) noise_variance[ch] = ref_noise[ch] + cur_noise[ch];
    // §5.8 motion-aware boost.
    float min_variance = green_only ? ref_noise[1] : (ref_noise[0] + ref_noise[1] + ref_noise[2]) / 3.f;
    float motion_extent = mix(mix(irr[ay * p.flow_nx + axx], irr[ay * p.flow_nx + bxx], wfx),
                              mix(irr[byy * p.flow_nx + axx], irr[byy * p.flow_nx + bxx], wfx), wfy);
    bool motion_prior = motion_extent > p.motion_thresh;
    float boost = 1.f;
    if (ref_a > p.boost_var_mult * min_variance && motion_prior) boost = p.boost;
    // §5.9 noise-corrected normalized distance -> weight.
    float diff2n[3];
    for (uint ch = 0u; ch < 3u; ++ch) {
        float d = curc[ch] - refc[ch];
        float diff2 = max(0.f, d * d - noise_variance[ch]);
        float var_rgb = max(pixel_variance, noise_variance[ch]) + 1e-20f;
        diff2n[ch] = diff2 / var_rgb;
    }
    float distance = green_only ? p.mult_green * diff2n[1]
                                : p.mult_rgb * (diff2n[0] + diff2n[1] + diff2n[2]) / 3.f;
    distance *= boost;
    float arg = -distance; if (arg > 0.f) arg = 0.f;
    float wv = exp2(arg);
    if (!isfinite(wv)) wv = 0.f;
    wv = clamp(wv, 0.f, 1.f);                          // keep weight
    // MFM Unblocker (twin of the CPU operator): off where the flow is smooth (the boost's
    // flow.z threshold); elsewhere min(1 - unblocker, w), unblocker of the CONTAINING tile.
    if (p.unblocker != 0u && motion_extent > p.motion_thresh) {
        int uy = clamp(int((2.f * gy + 0.5f) / float(max(p.tile_size, 1u))), 0, ny1);
        int ux = clamp(int((2.f * gx + 0.5f) / float(max(p.tile_size, 1u))), 0, nx1);
        wv = min(wv, 1.f - unb[uint(uy) * p.flow_nx + uint(ux)]);
    }
    R[ty * out_w + tx] = wv;
}

// §2 RCam comparison guide on the GPU (Config::rcam_mfm_gpu_guide). Line-for-line
// twin of compute_rcam_guide's Bayer branch in robustness.cpp: per half-res guide
// pixel, the 3x3 neighbourhood of RGGB quads (edge-clamped), sqrt-space rgb =
// (sR, mean(sGr, sGb), sB), the 1-2-1 weighted mean colour, the unweighted 3x3 colour
// variance, the 18-sample green variance, the green-only sign flag (noise from the
// MC LUT or the affine stand-in), and the clipped-highlight guard. Same operation
// order as the CPU; precise::sqrt. Output [gh][gw][4] (rgb, signed variance).
struct RcamGuideParams {
    uint gh, gw, raw_w, use_mc;
    uint cfa00, cfa01, cfa10, cfa11;
    float green_factor, clip_point, na, nb;
    float _p0, _p1, _p2, _p3;
};  // 64 bytes
kernel void rob_rcam_guide(device float* guide [[buffer(0)]],
                           device const float* raw [[buffer(1)]],
                           device const float* lut [[buffer(2)]],
                           constant RcamGuideParams& p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.gw || gid.y >= p.gh) return;
    const int x = int(gid.x), y = int(gid.y);
    const float W[3] = {0.25f, 0.5f, 0.25f};
    const uint cfa[4] = {p.cfa00, p.cfa01, p.cfa10, p.cfa11};
    float avg[3] = {0.f, 0.f, 0.f};
    float m0[3] = {0.f, 0.f, 0.f}, m1[3] = {0.f, 0.f, 0.f};
    float gm0 = 0.f, gm1 = 0.f;
    float center_green = 0.f;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const int qy = clamp(y + dy, 0, int(p.gh) - 1);
            const int qx = clamp(x + dx, 0, int(p.gw) - 1);
            float vR = 0.f, vB = 0.f, g0 = 0.f, g1 = 0.f;
            int gi = 0;
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) {
                    const uint c = cfa[i * 2 + j];
                    const float v = raw[uint(2 * qy + i) * p.raw_w + uint(2 * qx + j)];
                    if (c == 0u) vR = v; else if (c == 2u) vB = v;
                    else { if (gi == 0) g0 = v; else g1 = v; ++gi; }
                }
            const float sR  = precise::sqrt(max(0.f, vR));
            const float sB  = precise::sqrt(max(0.f, vB));
            const float sGr = precise::sqrt(max(0.f, g0));
            const float sGb = precise::sqrt(max(0.f, g1));
            const float rgb[3] = {sR, 0.5f * (sGr + sGb), sB};
            const float wq = W[dy + 1] * W[dx + 1];
            for (int c = 0; c < 3; ++c) {
                avg[c] += wq * rgb[c];
                m0[c]  += rgb[c];
                m1[c]  += rgb[c] * rgb[c];
            }
            gm0 += sGr + sGb;
            gm1 += sGr * sGr + sGb * sGb;
            if (dy == 0 && dx == 0) center_green = rgb[1];
        }
    float rgb_var[3];
    for (int c = 0; c < 3; ++c) {
        const float mean = m0[c] / 9.f;
        rgb_var[c] = max(0.f, m1[c] / 9.f - mean * mean);
    }
    const float gmean = gm0 / 18.f;
    const float green_var = max(0.f, gm1 / 18.f - gmean * gmean);
    const float avg_luma = 0.25f * avg[0] + 0.5f * avg[1] + 0.25f * avg[2];
    float green_noise;
    if (p.use_mc != 0u) {
        green_noise = 2.f * rcam_lut_sample(lut, avg_luma, 1u, 1u);
    } else {
        const float b = clamp(avg_luma, 0.f, 1.f);
        green_noise = 2.f * (max(p.na * b + p.nb, 0.f) * 0.5f);   // guide_noise_var(nch 3, green)
    }
    float col0, col1, col2, var;
    if (green_var > p.green_factor * green_noise) {
        col0 = avg[0]; col1 = center_green; col2 = avg[2];
        var = -max(rgb_var[1], green_var);
    } else {
        col0 = avg[0]; col1 = avg[1]; col2 = avg[2];
        var = (rgb_var[0] + rgb_var[1] + rgb_var[2]) / 3.f;
    }
    if (center_green >= p.clip_point) col0 = col1 = col2 = 10000.f;
    const uint o = (gid.y * p.gw + gid.x) * 4u;
    guide[o + 0u] = col0; guide[o + 1u] = col1; guide[o + 2u] = col2; guide[o + 3u] = var;
}

// §2.10 sign-preserving B-spline pre-filter of a 4-channel guide (twin of
// rcam_prefilter_ref in robustness.cpp): separable [1,4,1]/6 over abs() of each tap,
// edge-clamped, variance sign restored from the centre.
kernel void rob_rcam_prefilter(device float* out [[buffer(0)]],
                               device const float* g [[buffer(1)]],
                               constant uint2& dims [[buffer(2)]],   // (w, h)
                               uint2 gid [[thread_position_in_grid]]) {
    const int w = int(dims.x), h = int(dims.y);
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    const int x = int(gid.x), y = int(gid.y);
    const float w1d[3] = {1.f / 6.f, 4.f / 6.f, 1.f / 6.f};
    const uint o = (gid.y * uint(w) + gid.x) * 4u;
    for (uint ch = 0u; ch < 4u; ++ch) {
        float s = 0.f;
        for (int i = -1; i <= 1; ++i) {
            const int yy = clamp(y + i, 0, h - 1);
            for (int j = -1; j <= 1; ++j) {
                const int xx = clamp(x + j, 0, w - 1);
                s += w1d[i + 1] * w1d[j + 1] * fabs(g[(uint(yy) * uint(w) + uint(xx)) * 4u + ch]);
            }
        }
        out[o + ch] = s;
    }
    if (g[o + 3u] < 0.f) out[o + 3u] = -out[o + 3u];
}

// §7 RCam DilateMask reject-grow, GPU twin of robustness_rcam_dilate (robustness.cpp).
// rej = sum over a 5x5 of (1 - clamp(R)); keep = clamp(1 - (rej - deadzone)/div, 0, 1).
// dilate_2x (RCam default): sample the 5x5 centred at the 2x-downsampled grid texel
// (2*o+1) and nearest-upsample -> each output in a 2x2 block shares one decision,
// matching the CPU coarse.at(o)=dilate_at(2o+1) + nearest-upsample.
struct RobRcamDilateParams { uint h, w, dilate_2x, _pad; float deadzone, div, _p1, _p2; };
kernel void rob_rcam_dilate(device float* out [[buffer(0)]],
                            device const float* R [[buffer(1)]],
                            constant RobRcamDilateParams& p [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    const int H = int(p.h), W = int(p.w);
    int cy, cx;
    if (p.dilate_2x != 0u) { cy = 2 * (int(gid.y) / 2) + 1; cx = 2 * (int(gid.x) / 2) + 1; }
    else                   { cy = int(gid.y);               cx = int(gid.x); }
    float sum = 0.f;
    for (int i = -2; i <= 2; ++i) {
        int yy = clamp(cy + i, 0, H - 1);
        for (int j = -2; j <= 2; ++j) {
            int xx = clamp(cx + j, 0, W - 1);
            sum += 1.f - clamp(R[uint(yy) * p.w + uint(xx)], 0.f, 1.f);   // rejection
        }
    }
    const float dv = (p.div != 0.f) ? p.div : 1.f;
    out[gid.y * p.w + gid.x] = clamp(1.f - (sum - p.deadzone) / dv, 0.f, 1.f);
}

kernel void rob_guide_bayer(device float* guide [[buffer(0)]],
                            device const float* raw [[buffer(1)]],
                            constant RobGuideParams& p [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.guide_w || gid.y >= p.guide_h) return;
    uint cfa[2][2] = {{p.cfa00, p.cfa01}, {p.cfa10, p.cfa11}};
    uint o = (gid.y * p.guide_w + gid.x) * 3u;
    // Divisor per colour taken from the CFA rather than assumed -- see
    // compute_guide in robustness.cpp, which this mirrors, and
    // Config::noise_guide_weight, which must agree with it. Bit-identical to
    // the previous 0.5*gsum for any Bayer pattern.
    float sum[3] = {0.f, 0.f, 0.f};
    uint cnt[3] = {0u, 0u, 0u};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            uint c = cfa[i][j];
            if (c > 2u) continue;
            sum[c] += raw[(gid.y * 2u + uint(i)) * p.raw_w + (gid.x * 2u + uint(j))];
            cnt[c] += 1u;
        }
    }
    // p.wb0..2 carry the WB UNDO factor (1/gain per channel, 1.0 when the
    // raw was not pre-whitebalanced): the guide's statistics live in sensor
    // space -- see Config::guide_wb_undo and compute_guide in robustness.cpp,
    // which this mirrors.
    // Algorithm 7: write the plain linear guide. wb0..2 are the WB-undo factors
    // (camera-native recovery). No curve, no colour matrix, no real-RGB variant.
    float undo[3] = {p.wb0, p.wb1, p.wb2};
    for (uint c = 0u; c < 3u; ++c)
        guide[o + c] = (cnt[c] > 0u) ? (sum[c] / float(cnt[c])) * undo[c] : 0.f;
    // Perceptual-space robustness: map the guide to the variance-stabilising /
    // perceptual domain sqrt(max(x,0)) so the downstream local std and colour
    // distance are measured there (Config::robustness_perceptual_sqrt). Mirrors
    // the CPU compute_guide. The mask kernels' sqrt-space noise is supplied via
    // the VST-shaped noise curves + sqrt_index, so no kernel noise change here.
    if (p.perceptual_sqrt != 0u)
        for (uint c = 0u; c < 3u; ++c)
            guide[o + c] = sqrt(max(guide[o + c], 0.f));
}

// Parameters for the high-frequency variance-loss map.
struct RobHfLossParams {
    uint h, w, nch;
    uint _pad0;
    float alpha, beta;
    float min_texture_snr;
    float _pad1;
};

kernel void rob_lowpass_gaussian5x5(device float* out [[buffer(0)]],
                                    device const float* guide [[buffer(1)]],
                                    constant RobStatsParams& p [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    int y = int(gid.y), x = int(gid.x);
    int H = int(p.h), W = int(p.w);
    float k[5] = {1.f, 4.f, 6.f, 4.f, 1.f};
    for (uint ch = 0u; ch < p.nch; ++ch) {
        float s = 0.f;
        for (int i = -2; i <= 2; ++i) {
            int yy = clamp_edge(y + i, H - 1);
            float wy = k[i + 2];
            for (int j = -2; j <= 2; ++j) {
                int xx = clamp_edge(x + j, W - 1);
                s += wy * k[j + 2] * guide[(uint(yy) * p.w + uint(xx)) * p.nch + ch];
            }
        }
        out[(gid.y * p.w + gid.x) * p.nch + ch] = s / 256.f;
    }
}

kernel void rob_hf_loss_adaptive(device float* loss [[buffer(0)]],
                                 device const float* means [[buffer(1)]],
                                 device const float* vars [[buffer(2)]],
                                 device const float* lp_vars [[buffer(3)]],
                                 constant RobHfLossParams& p [[buffer(4)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    constexpr float kLocalVarianceNoiseScale = 8.f / 9.f;
    constexpr float kGaussian5x5NoiseEnergy = 4900.f / 65536.f;
    const float kMinTextureSnr = max(p.min_texture_snr, 0.f);
    float var_sum = 0.f;
    float lp_var_sum = 0.f;
    float noise_var = 0.f;
    float lp_noise_var = 0.f;
    for (uint ch = 0u; ch < p.nch; ++ch) {
        uint o = (gid.y * p.w + gid.x) * p.nch + ch;
        var_sum += max(vars[o], 0.f);
        lp_var_sum += max(lp_vars[o], 0.f);
        float brightness = clamp(isfinite(means[o]) ? means[o] : 0.f, 0.f, 1.f);
        float nv = max(p.alpha * brightness + p.beta, 0.f);
        if (p.nch == 3u && ch == 1u) nv *= 0.5f;
        noise_var += kLocalVarianceNoiseScale * nv;
        lp_noise_var += kLocalVarianceNoiseScale * kGaussian5x5NoiseEnergy * nv;
    }
    float signal_var = max(var_sum - noise_var, 0.f);
    float signal_lp_var = max(lp_var_sum - lp_noise_var, 0.f);
    float min_signal_var = kMinTextureSnr * max(noise_var, 1.0e-20f);
    loss[gid.y * p.w + gid.x] = (signal_var > min_signal_var)
        ? max((signal_var - signal_lp_var) / signal_var, 0.f)
        : 0.f;
}

kernel void rob_local_stats_3x3(device float* means [[buffer(0)]],
                                device float* vars [[buffer(1)]],
                                device const float* guide [[buffer(2)]],
                                constant RobStatsParams& p [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    int y = int(gid.y), x = int(gid.x);
    int H = int(p.h), W = int(p.w);
    for (uint ch = 0u; ch < p.nch; ++ch) {
        float s = 0.f, s2 = 0.f;
        for (int i = -1; i <= 1; ++i) {
            int yy = clamp_edge(y + i, H - 1);
            for (int j = -1; j <= 1; ++j) {
                int xx = clamp_edge(x + j, W - 1);
                float v = guide[(uint(yy) * p.w + uint(xx)) * p.nch + ch];
                s += v;
                s2 += v * v;
            }
        }
        float m = s / 9.f;
        uint o = (gid.y * p.w + gid.x) * p.nch + ch;
        means[o] = m;
        vars[o] = s2 / 9.f - m * m;
    }
}

kernel void rob_upscale_dogson(device float* out [[buffer(0)]],
                               device const float* stats [[buffer(1)]],
                               device const float* flow [[buffer(2)]],
                               constant RobDogsonParams& p [[buffer(3)]],
                               device const float* affine_jac [[buffer(4)]],
                               device const half* dense [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.out_w || gid.y >= p.out_h) return;
    int y = int(gid.y), x = int(gid.x);
    float flow_x = 0.f, flow_y = 0.f;
    if (p.is_ref == 0u && p.dense_flow != 0u) {
        // Dense per-pixel: y, x are RAW here, matching the merge's lr coords.
        flow_sample_dense(dense, p.dense_w, p.dense_h, p.dense_sx, p.dense_sy,
                          float(y), float(x), flow_x, flow_y);
    } else if (p.is_ref == 0u && p.tile_size > 0u && p.flow_ny > 0u && p.flow_nx > 0u) {
        if (p.affine_flow != 0u) {
            // Per-tile affine: identical sampling to the merge kernel, so the
            // warped comparison statistics sit exactly where the merge fetches.
            flow_sample_affine(flow, affine_jac, p.flow_ny, p.flow_nx,
                               float(y), float(x), float(p.tile_size),
                               flow_x, flow_y);
        } else if (p.flow_bilinear != 0u) {
            flow_sample_bilinear(flow, p.flow_ny, p.flow_nx, float(y), float(x),
                                 float(p.tile_size), flow_x, flow_y);
        } else {
            int patch_idy = y / int(p.tile_size);
            int patch_idx = x / int(p.tile_size);
            if (p.tile_off_x != 0 || p.tile_off_y != 0) {   // the frame's flow-grid offset
                patch_idy = offset_tile(float(y), p.tile_off_y, int(p.tile_size), int(p.flow_ny));
                patch_idx = offset_tile(float(x), p.tile_off_x, int(p.tile_size), int(p.flow_nx));
            }
            if (patch_idy >= 0 && patch_idy < int(p.flow_ny) &&
                patch_idx >= 0 && patch_idx < int(p.flow_nx)) {
                uint fi = (uint(patch_idy) * p.flow_nx + uint(patch_idx)) * 2u;
                flow_x = flow[fi + 0u];
                flow_y = flow[fi + 1u];
            }
        }
    }
    // comp_pos = global_h * (raw + flow), then /s -- twin of upscale_warp_stats
    // in robustness.cpp. Only for the comparison stats; the reference is not warped.
    float cxp = float(x) + flow_x, cyp = float(y) + flow_y;
    if (p.is_ref == 0u && p.use_homography != 0u) {
        float wq = p.hmat[6] * cxp + p.hmat[7] * cyp + p.hmat[8];
        float iwq = (wq != 0.f) ? 1.f / wq : 0.f;
        float hx = (p.hmat[0] * cxp + p.hmat[1] * cyp + p.hmat[2]) * iwq;
        float hy = (p.hmat[3] * cxp + p.hmat[4] * cyp + p.hmat[5]) * iwq;
        cxp = hx; cyp = hy;
    }
    float LR_y = (cyp + 0.5f) / p.s - 0.5f;
    float LR_x = (cxp + 0.5f) / p.s - 0.5f;

    // Cubic B-spline (MFM SampleBicubic, Config::robustness_bicubic_guide) vs
    // the default Dodgson approximate-quadratic. Precompute the separable weights
    // once per pixel when bicubic.
    bool oob = !(LR_y >= 0.f && LR_y < float(p.in_h) && LR_x >= 0.f && LR_x < float(p.in_w));
    int iy = int(floor(LR_y)), ix = int(floor(LR_x));
    const bool use_cubic = (p.catmull != 0u || p.bicubic != 0u);
    float bwy[4], bwx[4];
    if (use_cubic && !oob) {
        if (p.catmull != 0u) {
            cubic_catmull_w(LR_y - float(iy), bwy);
            cubic_catmull_w(LR_x - float(ix), bwx);
        } else {
            cubic_bspline_w(LR_y - float(iy), bwy);
            cubic_bspline_w(LR_x - float(ix), bwx);
        }
    }
    for (uint ch = 0u; ch < p.nch; ++ch) {
        float val;
        if (oob) {
            val = INFINITY;
        } else if (use_cubic) {
            float w_acc = 0.f, buf = 0.f;
            for (int m = 0; m < 4; ++m) {
                int y_ = clamp_edge(iy - 1 + m, int(p.in_h) - 1);
                for (int n = 0; n < 4; ++n) {
                    int x_ = clamp_edge(ix - 1 + n, int(p.in_w) - 1);
                    float w = bwy[m] * bwx[n];
                    buf += stats[(uint(y_) * p.in_w + uint(x_)) * p.nch + ch] * w;
                    w_acc += w;
                }
            }
            val = buf / w_acc;
        } else {
            int center_y = lround_away(LR_y);
            int center_x = lround_away(LR_x);
            float w_acc = 0.f, buf = 0.f;
            for (int i = -1; i <= 1; ++i) {
                int y_ = clamp_edge(center_y + i, int(p.in_h) - 1);
                float dy = float(y_) - LR_y;
                float wy = dogson_quadratic(dy);
                for (int j = -1; j <= 1; ++j) {
                    int x_ = clamp_edge(center_x + j, int(p.in_w) - 1);
                    float dx = float(x_) - LR_x;
                    float w = wy * dogson_quadratic(dx);
                    buf += stats[(uint(y_) * p.in_w + uint(x_)) * p.nch + ch] * w;
                    w_acc += w;
                }
            }
            val = buf / w_acc;
        }
        out[(gid.y * p.out_w + gid.x) * p.nch + ch] = val;
    }
}

kernel void rob_tile_residual_high(device uint* tile_high [[buffer(0)]],
                                   device const float* comp_means [[buffer(1)]],
                                   device const float* ref_means [[buffer(2)]],
                                   device const float* ref_vars [[buffer(3)]],
                                   device const float* std_curve [[buffer(4)]],
                                   device const float* diff_curve [[buffer(5)]],
                                   device const float* flow [[buffer(6)]],
                                   constant RobMaskParams& p [[buffer(7)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.flow_nx || gid.y >= p.flow_ny) return;
    uint pidx = gid.y * p.flow_nx + gid.x;
    tile_high[pidx] = 0u;

    int y0, y1, x0, x1;
    float flow_x, flow_y;
    uint fi = pidx * 2u;
    if (p.nch == 1u) {
        y0 = int(gid.y) * int(p.tile_size);
        y1 = min(y0 + int(p.tile_size), int(p.h));
        x0 = int(gid.x) * int(p.tile_size);
        x1 = min(x0 + int(p.tile_size), int(p.w));
        flow_x = flow[fi + 0u];
        flow_y = flow[fi + 1u];
    } else {
        y0 = (int(gid.y) * int(p.tile_size) + 1) / 2;
        y1 = min(((int(gid.y) + 1) * int(p.tile_size) + 1) / 2, int(p.h));
        x0 = (int(gid.x) * int(p.tile_size) + 1) / 2;
        x1 = min(((int(gid.x) + 1) * int(p.tile_size) + 1) / 2, int(p.w));
        flow_x = 0.5f * flow[fi + 0u];
        flow_y = 0.5f * flow[fi + 1u];
    }

    uint count = 0u;
    uint high_count = 0u;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            float sample_x = float(x) + flow_x;
            float sample_y = float(y) + flow_y;
            float d_sq_ = 0.f;
            float sigma_sq_ = 0.f;
            for (uint ch = 0u; ch < p.nch; ++ch) {
                uint o = (uint(y) * p.w + uint(x)) * p.nch + ch;
                float brightness = ref_means[o];
                float bidx = (p.sqrt_index != 0u) ? brightness * brightness : brightness;
                int id_noise = lround_away(1000.f * bidx);
                if (!isfinite(brightness))
                    id_noise = 0;
                else if (id_noise < 0)
                    id_noise = 0;
                else if (id_noise >= int(p.curve_n))
                    id_noise = int(p.curve_n) - 1;
                uint id = uint(id_noise);
                float sigma_t = std_curve[id];
                float d_t = diff_curve[id];
                float sigma_p_sq = ref_vars[o];
                sigma_sq_ += max(sigma_p_sq, sigma_t * sigma_t);
                float comp = rob_sample_bilinear_or_inf(comp_means, p.h, p.w, p.nch,
                                                        sample_y, sample_x, ch);
                float d_p_ = isfinite(comp) ? fabs(ref_means[o] - comp) : INFINITY;
                float d_p_sq = d_p_ * d_p_;
                float shrink = d_p_sq / (d_p_sq + d_t * d_t);
                d_sq_ += d_p_sq * shrink * shrink;
            }
            float ratio = (sigma_sq_ > 0.f && isfinite(sigma_sq_))
                ? d_sq_ / sigma_sq_
                : (d_sq_ > 0.f ? INFINITY : 0.f);
            if (!isfinite(ratio)) continue;
            ++count;
            if (ratio > p.flow_reject_1d_residual_threshold) ++high_count;
        }
    }

    if (count == 0u) return;
    uint need = max(2u, uint(ceil(float(count) * 0.10f)));
    tile_high[pidx] = high_count >= need ? 1u : 0u;
}

// Forward declarations; definitions are just above rob_make_mask_raw.
inline float rob_em_luma(device const float* buf, uint w, uint nch, int y, int x);
inline float rob_em_luma_bilin(device const float* buf, uint h, uint w, uint nch, float yy, float xx);
inline float rob_edge_misalign_c(device const float* ref_means, device const float* comp_means,
                                 uint h, uint w, uint nch, int y, int x, float fx, float fy,
                                 uint em_enabled, int em_radius, float em_edge_snr,
                                 float em_shift_z, float em_ghost_z, float em_min_conf,
                                 float alpha, float beta);

// Per-tile flow irregularity for the RCam-form boost: min-max extent of the tile
// flow vectors over the 3x3 tile neighbourhood (raw px). Twin of
// compute_flow_irregularity in robustness.cpp.
inline float rob_flow_irr(device const float* flow, uint fny, uint fnx, int ty, int tx) {
    float mnx = 1e30f, mxx = -1e30f, mny = 1e30f, mxy = -1e30f;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int qy = clamp(ty + dy, 0, int(fny) - 1);
            int qx = clamp(tx + dx, 0, int(fnx) - 1);
            uint fi = (uint(qy) * fnx + uint(qx)) * 2u;
            float vx = flow[fi + 0u], vy = flow[fi + 1u];
            mnx = min(mnx, vx); mxx = max(mxx, vx);
            mny = min(mny, vy); mxy = max(mxy, vy);
        }
    return sqrt((mxx - mnx) * (mxx - mnx) + (mxy - mny) * (mxy - mny));
}

kernel void rob_make_mask(device float* R [[buffer(0)]],
                          device const float* comp_means [[buffer(1)]],
                          device const float* ref_means [[buffer(3)]],
                          device const float* ref_vars [[buffer(4)]],
                          device const float* std_curve [[buffer(6)]],
                          device const float* diff_curve [[buffer(7)]],
                          device const float* S [[buffer(8)]],
                          device const uint* motion_irregular [[buffer(9)]],
                          device const float* flow [[buffer(10)]],
                          device const float* ref_hf_loss [[buffer(5)]],
                          constant RobMaskParams& p [[buffer(11)]],
                          device const uint* aperture_limited [[buffer(12)]],
                          device const uint* tile_residual_high [[buffer(13)]],
                          device float* s_select [[buffer(14)]],
                          device const uint* match_ambiguous [[buffer(15)]],
                          device const float* affine_jac [[buffer(16)]],
                          device const float* comp_vars [[buffer(17)]],  // RCam std_comp (guide res)
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    float d_sq_ = 0.f, sigma_sq_ = 0.f;
    int patch_idy;
    int patch_idx;
    float flow_x;
    float flow_y;
    // Same sampling as the merge kernel: the mask must score the
    // correspondence the merge will actually fetch.
    if (p.nch == 1u) {
        patch_idy = int(gid.y) / int(p.tile_size);
        patch_idx = int(gid.x) / int(p.tile_size);
        if (p.tile_off_x != 0 || p.tile_off_y != 0) {   // the frame's flow-grid offset
            patch_idy = offset_tile(float(gid.y), p.tile_off_y, int(p.tile_size), int(p.flow_ny));
            patch_idx = offset_tile(float(gid.x), p.tile_off_x, int(p.tile_size), int(p.flow_nx));
        }
        if (p.affine_flow != 0u) {
            flow_sample_affine(flow, affine_jac, p.flow_ny, p.flow_nx, float(gid.y),
                               float(gid.x), float(p.tile_size), flow_x, flow_y);
        } else if (p.flow_bilinear != 0u) {
            flow_sample_bilinear(flow, p.flow_ny, p.flow_nx, float(gid.y),
                                 float(gid.x), float(p.tile_size), flow_x, flow_y);
        } else {
            uint fi = (uint(patch_idy) * p.flow_nx + uint(patch_idx)) * 2u;
            flow_x = flow[fi + 0u];
            flow_y = flow[fi + 1u];
        }
    } else {
        patch_idy = int((2.f * float(gid.y) + 0.5f) / float(p.tile_size));
        patch_idx = int((2.f * float(gid.x) + 0.5f) / float(p.tile_size));
        if (p.tile_off_x != 0 || p.tile_off_y != 0) {   // the frame's flow-grid offset
            patch_idy = offset_tile(2.f * float(gid.y) + 0.5f, p.tile_off_y, int(p.tile_size), int(p.flow_ny));
            patch_idx = offset_tile(2.f * float(gid.x) + 0.5f, p.tile_off_x, int(p.tile_size), int(p.flow_nx));
        }
        if (p.affine_flow != 0u) {
            float rdx, rdy;
            flow_sample_affine(flow, affine_jac, p.flow_ny, p.flow_nx,
                               2.f * float(gid.y) + 0.5f,
                               2.f * float(gid.x) + 0.5f,
                               float(p.tile_size), rdx, rdy);
            flow_x = 0.5f * rdx; flow_y = 0.5f * rdy;
        } else if (p.flow_bilinear != 0u) {
            float rdx, rdy;
            flow_sample_bilinear(flow, p.flow_ny, p.flow_nx,
                                 2.f * float(gid.y) + 0.5f,
                                 2.f * float(gid.x) + 0.5f,
                                 float(p.tile_size), rdx, rdy);
            flow_x = 0.5f * rdx; flow_y = 0.5f * rdy;
        } else {
            uint fi = (uint(patch_idy) * p.flow_nx + uint(patch_idx)) * 2u;
            flow_x = 0.5f * flow[fi + 0u];
            flow_y = 0.5f * flow[fi + 1u];
        }
    }
    float sample_x = float(gid.x) + flow_x;
    float sample_y = float(gid.y) + flow_y;
    // Global homography: compose H as the merge does. Guide may be half-res
    // (nch==3) -> x2 to raw, apply H (lr coords), /2 back; full-res 1ch is raw.
    if (p.use_homography != 0u) {
        float px = (p.nch == 1u) ? sample_x : 2.f * sample_x;
        float py = (p.nch == 1u) ? sample_y : 2.f * sample_y;
        float wq = p.hmat[6] * px + p.hmat[7] * py + p.hmat[8];
        float iwq = (wq != 0.f) ? 1.f / wq : 0.f;
        float hx = (p.hmat[0] * px + p.hmat[1] * py + p.hmat[2]) * iwq;
        float hy = (p.hmat[3] * px + p.hmat[4] * py + p.hmat[5]) * iwq;
        sample_x = (p.nch == 1u) ? hx : 0.5f * hx;
        sample_y = (p.nch == 1u) ? hy : 0.5f * hy;
    }
    // Eq. 6 aggregates each term into ONE scalar across channels first
    // (sigma = sqrt(sum of per-channel variances); d/d_ms/d_md are bare
    // per-pixel scalars, not per-channel), and only then applies max()/
    // shrinkage once -- see the mirrored comment in apply_noise_model
    // (robustness.cpp). Summing per-channel max(measured, noise-floor)
    // instead of max-of-sums is not the same computation and is
    // systematically more forgiving whenever which term dominates differs
    // across channels (e.g. a colored edge).
    // 460-main (robustness.py): per-channel max(sigma_p^2, sigma_t^2) and
    // per-channel Wiener shrink, THEN sum over channels. Taking the max/shrink
    // of channel-summed terms (max-of-sums) is a different, systematically more
    // forgiving computation when which term dominates differs across channels
    // (e.g. a colored edge), so accumulate inside the loop.
    sigma_sq_ = 0.f;
    d_sq_ = 0.f;
    // Per-channel accumulators (ISA per-channel R, Config::robustness_per_channel).
    // Written only when p.per_channel != 0; otherwise unused. nch <= 3.
    float d_ch[3] = {0.f, 0.f, 0.f};
    float sig_ch[3] = {0.f, 0.f, 0.f};
    for (uint ch = 0u; ch < p.nch; ++ch) {
        uint o = (gid.y * p.w + gid.x) * p.nch + ch;
        float brightness = ref_means[o];
        // Python: id_noise = round(1000 * brightness) — no clamp.
        float bidx = (p.sqrt_index != 0u) ? brightness * brightness : brightness;
        int id_noise = lround_away(1000.f * bidx);
        // GPU-only: Python OOBs on non-finite / out-of-range; avoid Metal faults.
        // Finite brightness in [0,1] -> id in [0,1000] unchanged (same as Python).
        if (!isfinite(brightness))
            id_noise = 0;
        else if (id_noise < 0)
            id_noise = 0;
        else if (id_noise >= int(p.curve_n))
            id_noise = int(p.curve_n) - 1;
        uint id = uint(id_noise);
        // std_curve/diff_curve hold up to 3 concatenated per-channel curves
        // (metal_gpu.mm), each ch its own -- not one shared by every guide
        // channel. See Config::noise_alpha_ch/noise_beta_ch (types.h).
        uint curve_id = ch * p.curve_n + id;
        float sigma_t = std_curve[curve_id];
        float d_t = diff_curve[curve_id];
        float sigma_p_sq = ref_vars[o];
        float sigma_c = max(sigma_p_sq, sigma_t * sigma_t);
        sigma_sq_ += sigma_c;
        // 460-parity: nearest (round) comp sample. robustness_guide_res_bilinear
        // samples SMOOTHLY (Dodgson) at the exact flow position so the mask scores
        // the same correspondence the merge fetches (twin of robustness.cpp).
        float comp = (p.guide_res_bilinear != 0u)
            ? rob_sample_dogson_or_inf(comp_means, p.h, p.w, p.nch, sample_y, sample_x, ch)
            : rob_sample_nearest_or_inf(comp_means, p.h, p.w, p.nch, sample_y, sample_x, ch);
        float d_p_ = isfinite(comp) ? fabs(ref_means[o] - comp) : INFINITY;
        float d_p_sq = d_p_ * d_p_;
        float denom = d_p_sq + d_t * d_t;
        float shrink = (denom > 0.f) ? d_p_sq / denom : 0.f;
        float d_c = d_p_sq * shrink * shrink;
        d_sq_ += d_c;
        if (ch < 3u) { d_ch[ch] = d_c; sig_ch[ch] = sigma_c; }
    }
    // Per-pixel s (Wronski per-pixel M): bilinear over the tile grid at this
    // pixel's tile coordinate, matching the flow sampling above. Else nearest.
    float s;
    if (p.per_pixel_s != 0u) {
        float sc = (p.nch == 1u) ? 1.f : 2.f;
        float tcy = (sc * float(gid.y) + 0.5f * (sc - 1.f)) / float(p.tile_size) - 0.5f;
        float tcx = (sc * float(gid.x) + 0.5f * (sc - 1.f)) / float(p.tile_size) - 0.5f;
        s = rob_sample_s_bilinear(S, p.flow_ny, p.flow_nx, tcy, tcx);
    } else {
        s = S[uint(patch_idy) * p.flow_nx + uint(patch_idx)];
    }
    float sig = sigma_sq_;
    uint pidx = uint(patch_idy) * p.flow_nx + uint(patch_idx);
    // High Frequency Artifacts Removal, Wronski et al. Two conditions, both
    // required: the patch is almost entirely high-frequency (most of its local
    // variance is destroyed by low-pass filtering), and the alignment vector
    // field varies a lot locally -- "the same as used in the motion prior",
    // i.e. the r_Mt test, exactly as the paper specifies.
    //
    // Neither alone is sufficient. Hair and fur are high-frequency but track
    // cleanly, so the flow test spares them. A flat noisy wall has unstable
    // flow but no real high-frequency signal, and the texture floor inside
    // rob_hf_loss_adaptive drives its loss to zero, so the variance test
    // spares it.
    //
    // The variance-loss map is the reference frame's. The paper describes one
    // comparison of local variance before and after low-pass filtering, marking
    // regions of the scene; the reference is the frame the merge is anchored on.
    //
    // No misalignment-residual gate. That is not in the paper, and it would
    // defeat the purpose: the aperture problem is exactly the case where a
    // repetitive pattern locks onto the wrong period and still matches itself
    // well, so the residual stays low.
    bool hf_reject = false;
    if (p.hf_enabled != 0u && motion_irregular[pidx] != 0u) {
        hf_reject = ref_hf_loss[gid.y * p.w + gid.x] > p.hf_variance_loss_threshold;
    }

    // Aperture-limited tiles are demoted to the irregular-motion prior rather
    // than discarded -- see compute_robustness in robustness.cpp. min, not
    // assignment: a tile already flagged motion-irregular must not be promoted.
    bool aperture_limited_tile =
        p.aperture_reject_enabled != 0u &&
        aperture_limited[pidx] != 0u &&
        tile_residual_high[pidx] != 0u;
    if (aperture_limited_tile) s = min(s, p.r_s1);
    // Two near-equal minima in the block-matching cost surface: the offset that
    // was picked is not distinguishable from another. See compute_robustness in
    // robustness.cpp -- this is the only mask input that is not derived from the
    // image residual, and the residual cannot see this failure because the wrong
    // offset was chosen for producing a small difference.
    if (p.ambiguous_enabled != 0u && match_ambiguous[pidx] != 0u)
        s = min(s, p.r_s1);
    // Geometry-aware rejection: reject where the per-tile translation is a poor
    // model of the local motion (flow-gradient * offset from tile centre,
    // weighted by |grad I|). Twin of compute_robustness in robustness.cpp.
    bool geom_reject = false;
    if (p.geom_reject_enabled != 0u && p.flow_ny >= 3u && p.flow_nx >= 3u) {
        int ptu = clamp(patch_idy - 1, 0, int(p.flow_ny) - 1), ptd = clamp(patch_idy + 1, 0, int(p.flow_ny) - 1);
        int pxl = clamp(patch_idx - 1, 0, int(p.flow_nx) - 1), pxr = clamp(patch_idx + 1, 0, int(p.flow_nx) - 1);
        float i2 = 1.0f / (2.0f * float(p.tile_size));
        uint fr = (uint(patch_idy) * p.flow_nx + uint(pxr)) * 2u, fl = (uint(patch_idy) * p.flow_nx + uint(pxl)) * 2u;
        uint fd = (uint(ptd) * p.flow_nx + uint(patch_idx)) * 2u, fu = (uint(ptu) * p.flow_nx + uint(patch_idx)) * 2u;
        float gdxdx = (flow[fr + 0u] - flow[fl + 0u]) * i2, gdydx = (flow[fr + 1u] - flow[fl + 1u]) * i2;
        float gdxdy = (flow[fd + 0u] - flow[fu + 0u]) * i2, gdydy = (flow[fd + 1u] - flow[fu + 1u]) * i2;
        // Affine-aware: the merge compensates the measured per-tile Jacobian
        // (flow = d + J*off, off in tile units -> per-raw-px gradient J/ts), so
        // only the RESIDUAL within-tile variation is a real fetch error.
        if (p.affine_flow != 0u) {
            uint ji = (uint(patch_idy) * p.flow_nx + uint(patch_idx)) * 4u;
            float its = 1.0f / float(p.tile_size);
            gdxdx -= affine_jac[ji + 0u] * its; gdxdy -= affine_jac[ji + 1u] * its;
            gdydx -= affine_jac[ji + 2u] * its; gdydy -= affine_jac[ji + 3u] * its;
        }
        float sc = (p.nch == 3u) ? 2.0f : 1.0f;
        float rawx = sc * float(gid.x) + 0.5f * (sc - 1.0f), rawy = sc * float(gid.y) + 0.5f * (sc - 1.0f);
        float u = rawx - (float(patch_idx) + 0.5f) * float(p.tile_size);
        float v = rawy - (float(patch_idy) + 0.5f) * float(p.tile_size);
        float ex = gdxdx * u + gdxdy * v, ey = gdydx * u + gdydy * v; float Emag = sqrt(ex * ex + ey * ey);
        int xl = max(0, int(gid.x) - 1), xr = min(int(p.w) - 1, int(gid.x) + 1);
        int yu = max(0, int(gid.y) - 1), yd = min(int(p.h) - 1, int(gid.y) + 1);
        float gix = 0.5f * (ref_means[(gid.y * p.w + uint(xr)) * p.nch] - ref_means[(gid.y * p.w + uint(xl)) * p.nch]) / sc;
        float giy = 0.5f * (ref_means[(uint(yd) * p.w + gid.x) * p.nch] - ref_means[(uint(yu) * p.w + gid.x) * p.nch]) / sc;
        float gmag = sqrt(gix * gix + giy * giy);
        // Absolute criterion (preserves good-light behaviour), always applied.
        geom_reject = (gmag * Emag) > p.geom_reject_threshold;
        // Relative (exposure-invariant) criterion added on top for low light:
        // contrast |grad g|/g, noise-floor-subtracted. Union. See compute_robustness.
        if (!geom_reject && p.geom_relative != 0u) {
            float bri = rob_brightness(ref_means, p.h, p.w, p.nch, int(gid.y), int(gid.x));
            float nsig = sqrt(max(p.alpha * bri + p.beta, 0.f)) / sc;
            float gmag_dn = max(0.f, gmag - p.geom_noise_floor_mult * nsig);
            geom_reject = (gmag_dn / (bri + 1e-4f)) * Emag > p.geom_reject_threshold_relative;
        }
    }
    bool hard_reject = hf_reject || geom_reject;
    // Edge-misalignment confidence multiplier (1.0 when disabled or hard-rejected).
    // Computed once and applied to every channel so the per-channel path stays
    // consistent with the single-channel one. The original r_val>0 guard was only
    // an optimization; multiplying an already-zero R by emc is still zero.
    float emc = 1.f;
    if (p.edge_misalign_enabled != 0u && !hard_reject) {
        // comp_means is not warped in this guide-resolution path, so sample it
        // at the per-tile flow the merge will fetch with (same convention as
        // edge_misalignment_confidence in robustness.cpp).
        float fxo, fyo;
        if (p.nch == 1u) {
            int pty = clamp(int(gid.y) / int(p.tile_size), 0, int(p.flow_ny) - 1);
            int ptx = clamp(int(gid.x) / int(p.tile_size), 0, int(p.flow_nx) - 1);
            uint fo = (uint(pty) * p.flow_nx + uint(ptx)) * 2u;
            fxo = flow[fo + 0u]; fyo = flow[fo + 1u];
        } else {
            int pty = clamp(int((2.f * float(gid.y) + 0.5f) / float(p.tile_size)), 0, int(p.flow_ny) - 1);
            int ptx = clamp(int((2.f * float(gid.x) + 0.5f) / float(p.tile_size)), 0, int(p.flow_nx) - 1);
            uint fo = (uint(pty) * p.flow_nx + uint(ptx)) * 2u;
            fxo = 0.5f * flow[fo + 0u]; fyo = 0.5f * flow[fo + 1u];
        }
        emc = rob_edge_misalign_c(ref_means, comp_means, p.h, p.w, p.nch,
                                  int(gid.y), int(gid.x), fxo, fyo,
                                  p.edge_misalign_enabled, int(p.edge_misalign_radius),
                                  p.edge_misalign_edge_snr, p.edge_misalign_shift_z,
                                  p.edge_misalign_ghost_z, p.edge_misalign_min_conf,
                                  p.alpha, p.beta);
    }
    // rob_nch guide channels of output when per_channel (ISA), else 1 (broadcast).
    uint rob_nch = (p.per_channel != 0u) ? p.nch : 1u;
    uint obase = (gid.y * p.w + gid.x) * rob_nch;
    if (hard_reject) {
        for (uint ch = 0u; ch < rob_nch; ++ch) R[obase + ch] = 0.f;
    } else if (p.per_channel != 0u) {
        for (uint ch = 0u; ch < rob_nch; ++ch) {
            float rc = clamp(s * exp(-d_ch[ch] / sig_ch[ch]) - p.r_t, 0.f, 1.f);
            if (!isfinite(rc)) rc = 0.f;
            R[obase + ch] = rc * emc;
        }
    } else if (p.rcam_enabled != 0u) {
        // EXACT MFM ComputeFrameWeight (linear guide space), guide-RESOLUTION path.
        // R is computed here at guide resolution and later bilinearly upsampled to
        // the merge grid (RCam MFM sec. 4-5). Twin of the raw-res branch and of
        // rcam_frame_weight in robustness.cpp: d2 unscaled; noise = 2*k*nv; measured
        // term one scalar pv = 2*k*min(mean ref var, mean comp var); per-channel
        // num/den averaged; NO Wiener shrink. The comparison stats are SAMPLED at the
        // warped guide coordinate with RCam's SampleBicubic (cubic B-spline) so the
        // mask scores exactly RCam's fetch; comp_vars gives the real min(var).
        uint ncl = min(p.nch, 3u);
        float inv_ncl = 1.f / float(max(1u, ncl));
        float mr[3], mc[3], rvv[3], cvv[3], nvv[3];
        float rvs = 0.f, cvs = 0.f, nvm = 0.f;
        for (uint ch = 0u; ch < ncl; ++ch) {
            uint o = (gid.y * p.w + gid.x) * p.nch + ch;
            float r = ref_means[o];
            float comp = rob_sample_bspline_or_inf(comp_means, p.h, p.w, p.nch, sample_y, sample_x, ch);
            float cvar = rob_sample_bspline_or_inf(comp_vars, p.h, p.w, p.nch, sample_y, sample_x, ch);
            // Per-channel noise variance (RCam noise_var_rgb; twin of
            // guide_noise_var): robustness-scaled Var = na*clamp(luma)+nb, halved
            // on the green guide channel (mean of two Bayer greens).
            float nv = p.rcam_na * clamp(r, 0.f, 1.f) + p.rcam_nb;
            if (p.nch == 3u && ch == 1u) nv *= 0.5f;
            nv = max(nv, 1e-12f);
            mr[ch] = r;
            mc[ch] = isfinite(comp) ? comp : 1e15f;               // OOB comp -> huge diff
            rvv[ch] = ref_vars[o];
            cvv[ch] = isfinite(cvar) ? cvar : rvv[ch];            // OOB comp var -> ref var
            nvv[ch] = nv;
            rvs += rvv[ch]; cvs += cvv[ch]; nvm += nvv[ch];
        }
        rvs *= inv_ncl; cvs *= inv_ncl; nvm *= inv_ncl;
        float k = p.rcam_fvs;
        float pv = 2.f * k * min(rvs, cvs);                       // scalar measured variance
        float acc = 0.f;
        for (uint ch = 0u; ch < ncl; ++ch) {
            float d2 = (mc[ch] - mr[ch]) * (mc[ch] - mr[ch]);
            float noise = 2.f * k * nvv[ch];                      // ref+cur noise ~ 2*nv
            acc += max(0.f, d2 - noise) / (max(pv, noise) + 1e-20f);
        }
        float ref_std = sqrt(max(0.f, rvs));
        float noise_std = sqrt(max(0.f, nvm));
        bool textured = ref_std > p.rcam_tex_gate * noise_std;
        float irr = rob_flow_irr(flow, p.flow_ny, p.flow_nx, patch_idy, patch_idx);
        float boost = (textured && irr > p.rcam_irr_gate) ? p.rcam_boost : 1.f;
        float distance = p.rcam_mult * (acc * inv_ncl) * boost;
        float arg = p.rcam_thresh - distance; if (arg > 0.f) arg = 0.f;
        float r_val = clamp(exp2(arg), 0.f, 1.f);
        if (!isfinite(r_val)) r_val = 0.f;
        R[obase] = r_val * emc;
    } else {
        float r_val = clamp(s * exp(-d_sq_ / sig) - p.r_t, 0.f, 1.f);
        R[obase] = r_val * emc;
    }
    // Which prior this pixel ended up on. Compared against r_s1 rather than
    // recomputing the conditions, so the record cannot drift from the value
    // actually used above.
    if (p.save_s_select != 0u)
        s_select[gid.y * p.w + gid.x] = (s <= p.r_s1) ? 1.f : 0.f;
}

struct RobMaskRawParams {
    uint h, w, nch;
    uint tile_size;
    uint flow_ny, flow_nx;
    uint curve_n;
    float r_t;
    float r_s1;
    uint save_s_select;
    uint ambiguous_enabled;
    uint chain_reject_enabled;
    float r_s_chain;
    uint motion_magnitude_veto_enabled;
    uint hf_enabled;
    float hf_variance_loss_threshold;
    uint hf_h, hf_w;                 // guide-resolution dims of ref_hf_loss
    float alpha;
    float beta;
    uint sqrt_index;  // 1 = index the noise curve by mean^2 (sqrt guide; was _pad0)
    uint per_pixel_s;  // 1 = sample s bilinearly per pixel (Wronski per-pixel M)
    // Edge-misalignment rejection (Config::edge_misalign_*). comp_means is
    // already flow-warped here, so the residual shift is measured at the same
    // normal positions in both frames (no flow offset).
    uint edge_misalign_enabled;
    uint edge_misalign_radius;
    float edge_misalign_edge_snr;
    float edge_misalign_shift_z;
    float edge_misalign_ghost_z;
    float edge_misalign_min_conf;
    uint per_channel;  // 1 = write a separate R per guide channel (ISA per-channel)
    // Geometry-aware rejection (Config::motion_geom_reject_*) on the RAW-RES
    // path -- previously guide-res only, leaving the Settings toggle inert on
    // the shipping mask. Twin of RobMaskParams' geom_* block; affine_flow makes
    // the test score only the residual beyond the measured per-tile Jacobian.
    uint geom_reject_enabled;
    float geom_reject_threshold;
    uint geom_relative;
    float geom_noise_floor_mult;
    float geom_reject_threshold_relative;
    uint affine_flow;
    // RCam-form robustness on the RAW-RES path (Config::robustness_rcam_enabled).
    // Twin of rob_make_mask's rcam block -- added here because every Bayer burst
    // takes the raw-res path on device, so without this the RCam mask was inert
    // on hardware. Keep in lockstep with RobMaskRawParamsCPU.
    uint rcam_enabled;
    float rcam_boost;
    float rcam_tex_gate;
    float rcam_irr_gate;
    float rcam_mult;
    float rcam_thresh;
    float rcam_green_k;
    // RCam per-channel noise variance (noise_var_rgb): Var = rcam_na *
    // clamp(luma,0,1) + rcam_nb, halved on the green guide channel. Twin of
    // guide_noise_var() in robustness.cpp; used only by the rcam branch.
    float rcam_na;
    float rcam_nb;
    // kFilterVarianceScale (Config::rcam_filter_var_scale). Keep in lockstep with
    // RobMaskRawParamsCPU.
    float rcam_fvs;
    // the frame's flow-grid offset (raw px; Config::align_grid_offset_enabled): tile of raw x = floor((x + off) / ts)
    int tile_off_x;
    int tile_off_y;
};

// Algorithm 6, read literally: ref_means/ref_vars/comp_means are already at
// RAW resolution here (Dodgson-quadratic upscaled from guide resolution by
// rob_upscale_dogson, comp_means additionally warped by the flow in that
// same pass -- see rob_dogson in metal_gpu.mm), so this kernel needs no
// guide/raw branching and no per-pixel flow-shift/bilinear-sample the way
// rob_make_mask does: every raw pixel of comp_means already sits in the
// reference's coordinate frame. See Config::robustness_raw_resolution_
// enabled and the mirrored, more heavily-commented CPU implementation,
// compute_robustness_raw_res in robustness.cpp.
//
// hf_reject samples the guide-resolution variance-loss map at gid/2 --
// mirroring compute_robustness_raw_res. Still narrower than rob_make_mask in
// one way: no aperture_limited/tile_residual_high support, so
// compute_robustness_metal_impl only takes this path when
// flow_reject_1d_enabled is off.
// ---- edge-misalignment confidence (twin of edge_misalignment_confidence in
// robustness.cpp), raw lattice, comp already flow-warped so no flow offset ----
inline float rob_em_luma(device const float* buf, uint w, uint nch, int y, int x) {
    uint o = (uint(y) * w + uint(x)) * nch;
    float s = 0.f;
    for (uint ch = 0u; ch < nch; ++ch) s += buf[o + ch];
    return s / float(nch);
}
inline float rob_em_luma_bilin(device const float* buf, uint h, uint w, uint nch,
                               float yy, float xx) {
    // Off either frame -> INF, exactly as the CPU sampler and d_p treat it.
    if (!(yy >= 0.f) || !(xx >= 0.f) || yy > float(int(h) - 1) || xx > float(int(w) - 1))
        return INFINITY;
    int y0 = int(floor(yy)), x0 = int(floor(xx));
    int y1 = min(y0 + 1, int(h) - 1), x1 = min(x0 + 1, int(w) - 1);
    float ay = yy - float(y0), ax = xx - float(x0);
    uint o00 = (uint(y0) * w + uint(x0)) * nch, o01 = (uint(y0) * w + uint(x1)) * nch;
    uint o10 = (uint(y1) * w + uint(x0)) * nch, o11 = (uint(y1) * w + uint(x1)) * nch;
    float s = 0.f;
    for (uint ch = 0u; ch < nch; ++ch) {
        float v00 = buf[o00 + ch], v01 = buf[o01 + ch], v10 = buf[o10 + ch], v11 = buf[o11 + ch];
        if (!isfinite(v00) || !isfinite(v01) || !isfinite(v10) || !isfinite(v11)) return INFINITY;
        float top = v00 + (v01 - v00) * ax, bot = v10 + (v11 - v10) * ax;
        s += top + (bot - top) * ay;
    }
    return s / float(nch);
}
// Shared by both mask kernels. (fx,fy) is the flow offset to sample comp with:
// 0 in the raw path (comp already warped) and the per-tile flow in the
// guide-resolution path (comp not warped).
inline float rob_edge_misalign_c(device const float* ref_means,
                                 device const float* comp_means,
                                 uint h, uint w, uint nch, int y, int x,
                                 float fx, float fy,
                                 uint em_enabled, int em_radius, float em_edge_snr,
                                 float em_shift_z, float em_ghost_z, float em_min_conf,
                                 float alpha, float beta) {
    if (em_enabled == 0u) return 1.f;
    int RAD = clamp(em_radius, 1, 4);
    int NTAP = 2 * RAD + 1;
    int xl = max(0, x - 1), xr = min(int(w) - 1, x + 1);
    int yu = max(0, y - 1), yd = min(int(h) - 1, y + 1);
    float gx = 0.5f * (rob_em_luma(ref_means, w, nch, y, xr) - rob_em_luma(ref_means, w, nch, y, xl));
    float gy = 0.5f * (rob_em_luma(ref_means, w, nch, yd, x) - rob_em_luma(ref_means, w, nch, yu, x));
    float gmag = sqrt(gx * gx + gy * gy);
    if (!(gmag > 0.f)) return 1.f;
    float bri = rob_em_luma(ref_means, w, nch, y, x);
    // Luma averages nch channels, so its noise variance is (per-channel)/nch.
    float nsig = sqrt(max(alpha * bri + beta, 0.f) / float(nch));
    float floor_g = em_edge_snr * max(nsig, 1e-9f);
    float edge_w = clamp(gmag / floor_g - 1.f, 0.f, 1.f);  // ramp, not a threshold
    if (edge_w <= 0.f) return 1.f;
    float nrmx = gx / gmag, nrmy = gy / gmag;
    float rp[9], cp[9];
    for (int i = 0; i < NTAP; ++i) {
        float t = float(i - RAD);
        rp[i] = rob_em_luma_bilin(ref_means, h, w, nch, float(y) + t * nrmy, float(x) + t * nrmx);
        cp[i] = rob_em_luma_bilin(comp_means, h, w, nch, float(y) + fy + t * nrmy, float(x) + fx + t * nrmx);
        if (!isfinite(rp[i]) || !isfinite(cp[i])) return 1.f;
    }
    float rnum = 0.f, rden = 0.f, cnum = 0.f, cden = 0.f;
    float rpeak = 0.f, rsec = 0.f, cpeak = 0.f, csec = 0.f;
    for (int i = 1; i + 1 < NTAP; ++i) {
        float d = fabs(0.5f * (rp[i + 1] - rp[i - 1])); float t = float(i - RAD);
        rnum += t * d; rden += d;
        if (d > rpeak) { rsec = rpeak; rpeak = d; } else if (d > rsec) rsec = d;
    }
    for (int i = 1; i + 1 < NTAP; ++i) {
        float d = fabs(0.5f * (cp[i + 1] - cp[i - 1])); float t = float(i - RAD);
        cnum += t * d; cden += d;
        if (d > cpeak) { csec = cpeak; cpeak = d; } else if (d > csec) csec = d;
    }
    float t_ref = rden > 1e-12f ? rnum / rden : 0.f;
    float t_cmp = cden > 1e-12f ? cnum / cden : 0.f;
    float shift = t_cmp - t_ref;                 // residual, along the normal
    float z = fabs(shift) * gmag / max(nsig, 1e-9f);
    float zr = z / max(em_shift_z, 1e-3f);
    float c_disp = 1.f / (1.f + zr * zr);
    float g_cmp = cpeak > 1e-12f ? csec / cpeak : 0.f;
    float g_ref = rpeak > 1e-12f ? rsec / rpeak : 0.f;
    float excess = max(g_cmp - g_ref, 0.f);      // only NEW structure counts
    float zg = excess * cpeak / max(nsig, 1e-9f);
    float zgr = zg / max(em_ghost_z, 1e-3f);
    float c_ghost = 1.f / (1.f + zgr * zgr);
    float c = c_disp * c_ghost;
    return clamp(1.f - edge_w * (1.f - c), em_min_conf, 1.f);
}

kernel void rob_make_mask_raw(device float* R [[buffer(0)]],
                              device const float* comp_means [[buffer(1)]],
                              device const float* ref_means [[buffer(2)]],
                              device const float* ref_vars [[buffer(3)]],
                              device const float* std_curve [[buffer(4)]],
                              device const float* diff_curve [[buffer(5)]],
                              device const float* S [[buffer(6)]],
                              constant RobMaskRawParams& p [[buffer(7)]],
                              device float* s_select [[buffer(8)]],
                              device const uint* match_ambiguous [[buffer(9)]],
                              device const uint* chain_inconsistent [[buffer(10)]],
                              device const uint* motion_magnitude_reject [[buffer(11)]],
                              device const uint* motion_irregular [[buffer(12)]],
                              device const float* ref_hf_loss [[buffer(13)]],
                              device const float* flow [[buffer(14)]],
                              device const float* affine_jac [[buffer(15)]],
                              device const float* comp_vars [[buffer(16)]],  // RCam std_comp
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    // through the frame's flow-grid offset (0 = the plain grid)
    const bool toff = p.tile_off_x != 0 || p.tile_off_y != 0;
    uint patch_idy = toff ? uint(offset_tile(float(gid.y), p.tile_off_y, int(p.tile_size), int(p.flow_ny))) : gid.y / p.tile_size;
    uint patch_idx = toff ? uint(offset_tile(float(gid.x), p.tile_off_x, int(p.tile_size), int(p.flow_nx))) : gid.x / p.tile_size;
    uint out_o = gid.y * p.w + gid.x;
    if (patch_idy >= p.flow_ny || patch_idx >= p.flow_nx) {
        R[out_o] = 0.f;
        if (p.save_s_select != 0u) s_select[out_o] = 0.f;
        return;
    }
    uint pidx = patch_idy * p.flow_nx + patch_idx;

    // 460-main per-channel max(sigma_p^2, sigma_t^2) and per-channel Wiener
    // shrink, THEN sum over channels -- see the comment in rob_make_mask and in
    // apply_noise_model (robustness.cpp).
    float sigma_sq_ = 0.f;
    float d_sq_ = 0.f;
    // Per-channel accumulators (ISA per-channel R, Config::robustness_per_channel);
    // used only when p.per_channel != 0. nch <= 3.
    float d_ch[3] = {0.f, 0.f, 0.f};
    float sig_ch[3] = {0.f, 0.f, 0.f};
    for (uint ch = 0u; ch < p.nch; ++ch) {
        uint o = out_o * p.nch + ch;
        float brightness = ref_means[o];
        float bidx = (p.sqrt_index != 0u) ? brightness * brightness : brightness;
        int id_noise = lround_away(1000.f * bidx);
        if (!isfinite(brightness))
            id_noise = 0;
        else if (id_noise < 0)
            id_noise = 0;
        else if (id_noise >= int(p.curve_n))
            id_noise = int(p.curve_n) - 1;
        uint id = uint(id_noise);
        uint curve_id = ch * p.curve_n + id;
        float sigma_t = std_curve[curve_id];
        float d_t = diff_curve[curve_id];
        float sigma_p_sq = ref_vars[o];
        float sigma_c = max(sigma_p_sq, sigma_t * sigma_t);
        sigma_sq_ += sigma_c;
        float comp = comp_means[o];
        float d_p_ = isfinite(comp) ? fabs(ref_means[o] - comp) : INFINITY;
        float d_p_sq = d_p_ * d_p_;
        float denom = d_p_sq + d_t * d_t;
        float shrink = (denom > 0.f) ? d_p_sq / denom : 0.f;
        float d_c = d_p_sq * shrink * shrink;
        d_sq_ += d_c;
        if (ch < 3u) { d_ch[ch] = d_c; sig_ch[ch] = sigma_c; }
    }

    // Per-pixel s (Wronski per-pixel M): bilinear over the tile grid at this
    // raw pixel's tile coordinate. Else nearest. Raw res -> tc = gid/ts - 0.5.
    float s;
    if (p.per_pixel_s != 0u) {
        float tcy = (float(gid.y) + float(p.tile_off_y)) / float(p.tile_size) - 0.5f;
        float tcx = (float(gid.x) + float(p.tile_off_x)) / float(p.tile_size) - 0.5f;
        s = rob_sample_s_bilinear(S, p.flow_ny, p.flow_nx, tcy, tcx);
    } else {
        s = S[pidx];
    }
    if (p.ambiguous_enabled != 0u && match_ambiguous[pidx] != 0u)
        s = min(s, p.r_s1);
    if (p.chain_reject_enabled != 0u && chain_inconsistent[pidx] != 0u)
        s = min(s, p.r_s_chain);
    bool motion_magnitude_reject_tile =
        p.motion_magnitude_veto_enabled != 0u &&
        motion_magnitude_reject[pidx] != 0u;

    // High-frequency artifact removal at raw resolution: the variance-loss
    // map stays at guide resolution (it is the reference's, computed once
    // per burst), so each raw pixel reads its covering guide pixel --
    // exactly compute_robustness_raw_res's (y/2, x/2) lookup.
    bool hf_reject = false;
    if (p.hf_enabled != 0u && motion_irregular[pidx] != 0u) {
        uint gy = min(gid.y / 2u, p.hf_h - 1u);
        uint gx = min(gid.x / 2u, p.hf_w - 1u);
        hf_reject = ref_hf_loss[gy * p.hf_w + gx] > p.hf_variance_loss_threshold;
    }
    // Geometry-aware rejection (raw-res twin of rob_make_mask's block; see
    // compute_robustness_raw_res in robustness.cpp). Raw coordinates, so no
    // guide-scale conversion; affine-aware: subtract the measured per-tile
    // Jacobian (J/ts per raw px) so only the residual error can reject.
    bool geom_reject = false;
    if (p.geom_reject_enabled != 0u && p.flow_ny >= 3u && p.flow_nx >= 3u) {
        int ptu = clamp(int(patch_idy) - 1, 0, int(p.flow_ny) - 1);
        int ptd = clamp(int(patch_idy) + 1, 0, int(p.flow_ny) - 1);
        int pxl = clamp(int(patch_idx) - 1, 0, int(p.flow_nx) - 1);
        int pxr = clamp(int(patch_idx) + 1, 0, int(p.flow_nx) - 1);
        float i2 = 1.0f / (2.0f * float(p.tile_size));
        uint fr = (patch_idy * p.flow_nx + uint(pxr)) * 2u;
        uint fl = (patch_idy * p.flow_nx + uint(pxl)) * 2u;
        uint fd = (uint(ptd) * p.flow_nx + patch_idx) * 2u;
        uint fu = (uint(ptu) * p.flow_nx + patch_idx) * 2u;
        float gdxdx = (flow[fr + 0u] - flow[fl + 0u]) * i2;
        float gdydx = (flow[fr + 1u] - flow[fl + 1u]) * i2;
        float gdxdy = (flow[fd + 0u] - flow[fu + 0u]) * i2;
        float gdydy = (flow[fd + 1u] - flow[fu + 1u]) * i2;
        if (p.affine_flow != 0u) {
            uint ji = (patch_idy * p.flow_nx + patch_idx) * 4u;
            float its = 1.0f / float(p.tile_size);
            gdxdx -= affine_jac[ji + 0u] * its; gdxdy -= affine_jac[ji + 1u] * its;
            gdydx -= affine_jac[ji + 2u] * its; gdydy -= affine_jac[ji + 3u] * its;
        }
        float u = float(int(gid.x) + p.tile_off_x) - (float(patch_idx) + 0.5f) * float(p.tile_size);
        float v = float(int(gid.y) + p.tile_off_y) - (float(patch_idy) + 0.5f) * float(p.tile_size);
        float ex = gdxdx * u + gdxdy * v, ey = gdydx * u + gdydy * v;
        float Emag = sqrt(ex * ex + ey * ey);
        int xl = max(0, int(gid.x) - 1), xr = min(int(p.w) - 1, int(gid.x) + 1);
        int yu = max(0, int(gid.y) - 1), yd = min(int(p.h) - 1, int(gid.y) + 1);
        float gix = 0.5f * (ref_means[(gid.y * p.w + uint(xr)) * p.nch] -
                            ref_means[(gid.y * p.w + uint(xl)) * p.nch]);
        float giy = 0.5f * (ref_means[(uint(yd) * p.w + gid.x) * p.nch] -
                            ref_means[(uint(yu) * p.w + gid.x) * p.nch]);
        float gmag = sqrt(gix * gix + giy * giy);
        geom_reject = (gmag * Emag) > p.geom_reject_threshold;
        if (!geom_reject && p.geom_relative != 0u) {
            float bri = rob_brightness(ref_means, p.h, p.w, p.nch, int(gid.y), int(gid.x));
            float nsig = sqrt(max(p.alpha * bri + p.beta, 0.f));
            float gmag_dn = max(0.f, gmag - p.geom_noise_floor_mult * nsig);
            geom_reject = (gmag_dn / (bri + 1e-4f)) * Emag > p.geom_reject_threshold_relative;
        }
    }
    bool hard_reject = (hf_reject || motion_magnitude_reject_tile || geom_reject);
    // Edge-misalignment confidence multiplier (1.0 when disabled/hard-rejected),
    // applied to every channel so the per-channel path stays consistent.
    float emc = 1.f;
    if (p.edge_misalign_enabled != 0u && !hard_reject)
        emc = rob_edge_misalign_c(ref_means, comp_means, p.h, p.w, p.nch,
                                  int(gid.y), int(gid.x), 0.f, 0.f,
                                  p.edge_misalign_enabled, int(p.edge_misalign_radius),
                                  p.edge_misalign_edge_snr, p.edge_misalign_shift_z,
                                  p.edge_misalign_ghost_z, p.edge_misalign_min_conf,
                                  p.alpha, p.beta);
    // rob_nch guide channels of output when per_channel (ISA), else 1.
    uint rob_nch = (p.per_channel != 0u) ? p.nch : 1u;
    uint obase = out_o * rob_nch;
    if (hard_reject) {
        for (uint ch = 0u; ch < rob_nch; ++ch) R[obase + ch] = 0.f;
    } else if (p.per_channel != 0u) {
        for (uint ch = 0u; ch < rob_nch; ++ch) {
            float rc = clamp(s * exp(-d_ch[ch] / sig_ch[ch]) - p.r_t, 0.f, 1.f);
            if (!isfinite(rc)) rc = 0.f;        // OOB Dodgson -> NaN -> 0 (CPU parity)
            R[obase + ch] = rc * emc;
        }
    } else if (p.rcam_enabled != 0u) {
        // EXACT MFM ComputeFrameWeight (linear guide space). Twin of the CPU branch
        // in compute_robustness_raw_res and of rcam_frame_weight: d2 unscaled; noise =
        // 2*k*nv; measured term one scalar pv = 2*k*min(mean ref var, mean comp var);
        // per-channel num/den = max(0, d2 - noise)/max(pv, noise), averaged. NO Wiener
        // shrink. boost where high-detail (std_ref > tex_gate*noise_std) AND flow
        // irregular. Single scalar variance collapsed from the 3-channel stats
        // (mean); the measured stats are already flow-warped (rob_upscale_dogson,
        // B-spline). Unblocker / green-only / border-mirror omitted.
        uint ncl = min(p.nch, 3u);
        float inv_ncl = 1.f / float(max(1u, ncl));
        float mr[3], mc[3], rvv[3], cvv[3], nvv[3];
        float rvs = 0.f, cvs = 0.f, nvm = 0.f;
        for (uint ch = 0u; ch < ncl; ++ch) {
            uint o = out_o * p.nch + ch;
            float r = ref_means[o];
            float comp = comp_means[o];
            float cvar = comp_vars[o];
            // Per-channel noise variance (RCam noise_var_rgb; twin of
            // guide_noise_var): robustness-scaled Var = na*clamp(luma)+nb, halved
            // on the green guide channel (mean of two Bayer greens).
            float nv = p.rcam_na * clamp(r, 0.f, 1.f) + p.rcam_nb;
            if (p.nch == 3u && ch == 1u) nv *= 0.5f;
            nv = max(nv, 1e-12f);
            mr[ch] = r;
            mc[ch] = isfinite(comp) ? comp : 1e15f;               // OOB comp -> huge diff
            rvv[ch] = ref_vars[o];
            cvv[ch] = isfinite(cvar) ? cvar : rvv[ch];            // OOB comp var -> ref var
            nvv[ch] = nv;
            rvs += rvv[ch]; cvs += cvv[ch]; nvm += nvv[ch];
        }
        rvs *= inv_ncl; cvs *= inv_ncl; nvm *= inv_ncl;
        float k = p.rcam_fvs;
        float pv = 2.f * k * min(rvs, cvs);                       // scalar measured variance
        float acc = 0.f;
        for (uint ch = 0u; ch < ncl; ++ch) {
            float d2 = (mc[ch] - mr[ch]) * (mc[ch] - mr[ch]);
            float noise = 2.f * k * nvv[ch];                      // ref+cur noise ~ 2*nv
            acc += max(0.f, d2 - noise) / (max(pv, noise) + 1e-20f);
        }
        float ref_std = sqrt(max(0.f, rvs));
        float noise_std = sqrt(max(0.f, nvm));
        bool textured = ref_std > p.rcam_tex_gate * noise_std;
        float irr = rob_flow_irr(flow, p.flow_ny, p.flow_nx, int(patch_idy), int(patch_idx));
        float boost = (textured && irr > p.rcam_irr_gate) ? p.rcam_boost : 1.f;
        float distance = p.rcam_mult * (acc * inv_ncl) * boost;
        float arg = p.rcam_thresh - distance; if (arg > 0.f) arg = 0.f;
        float r_val = clamp(exp2(arg), 0.f, 1.f);
        if (!isfinite(r_val)) r_val = 0.f;
        R[obase] = r_val * emc;
    } else {
        float r_val = clamp(s * exp(-d_sq_ / sigma_sq_) - p.r_t, 0.f, 1.f);
        // An OOB Dodgson sample arrives as +inf -> d_sq_ = +inf -> NaN; force 0.
        if (!isfinite(r_val)) r_val = 0.f;
        R[obase] = r_val * emc;
    }
    if (p.save_s_select != 0u)
        s_select[out_o] = (s <= p.r_s1) ? 1.f : 0.f;
}

kernel void rob_row_activity(device uint* rows [[buffer(0)]],
                             device const float* R [[buffer(1)]],
                             constant RobStatsParams& p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= p.h) return;
    const uint nch = max(1u, p.nch);
    const uint base = gid * p.w * nch;
    const uint count = p.w * nch;
    uint any = 0u;
    for (uint i = 0u; i < count; ++i) {
        if (R[base + i] != 0.f) { any = 1u; break; }
    }
    rows[gid] = any;
}

kernel void rob_local_min_5x5(device float* out [[buffer(0)]],
                              device const float* R [[buffer(1)]],
                              constant RobStatsParams& p [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    int y = int(gid.y), x = int(gid.x);
    int H = int(p.h), W = int(p.w);
    // 5x5 min is taken independently per channel (nch==1 normally; 3 for ISA
    // per-channel R). nch <= 3.
    uint nch = max(1u, p.nch);
    uint obase = (gid.y * p.w + gid.x) * nch;
    if (p.rcam_dilate != 0u) {
        // RCam dilate pass: grow rejection by a weighted 5x5 sum of (1-R), /3,
        // then re-invert to a keep weight. Weights: inner 3x3 full (1.0), the
        // 5x5 outer ring partial (0.5) -- "inner ring full, outer ring partial".
        // The /3 makes a small rejected cluster spread outward (weights sum to
        // 17/3 > 1 so a few rejected neighbours clamp the centre to 0). Twin of
        // local_min_5x5_on_guide_grow in robustness.cpp.
        float rej[3] = {0.f, 0.f, 0.f};
        for (int i = -2; i <= 2; ++i) {
            int yy = clamp_edge(y + i, H - 1);
            for (int j = -2; j <= 2; ++j) {
                int xx = clamp_edge(x + j, W - 1);
                float wgt = (max(abs(i), abs(j)) <= 1) ? 1.f : 0.5f;  // inner full, outer partial
                uint base = (uint(yy) * p.w + uint(xx)) * nch;
                for (uint ch = 0u; ch < nch; ++ch)
                    rej[ch] += wgt * (1.f - clamp(R[base + ch], 0.f, 1.f));
            }
        }
        float soft = clamp(p.dilate_soft, 0.f, 1.f);
        for (uint ch = 0u; ch < nch; ++ch) {
            float keep_grow = clamp(1.f - rej[ch] / 3.f, 0.f, 1.f);
            out[obase + ch] = soft * keep_grow + (1.f - soft) * R[obase + ch];
        }
        return;
    }
    // 5x5 min is taken independently per channel (nch==1 normally; 3 for ISA
    // per-channel R). nch <= 3.
    float mn[3] = {INFINITY, INFINITY, INFINITY};
    for (int i = -2; i <= 2; ++i) {
        int yy = clamp_edge(y + i, H - 1);
        for (int j = -2; j <= 2; ++j) {
            int xx = clamp_edge(x + j, W - 1);
            uint base = (uint(yy) * p.w + uint(xx)) * nch;
            for (uint ch = 0u; ch < nch; ++ch) mn[ch] = min(mn[ch], R[base + ch]);
        }
    }
    // Soft dilation (Config::rcam_dilate_soft): blend the hard min with the
    // pre-dilation value. soft >= 1 is the hard min exactly (every non-RCam
    // dispatch). Twin of local_min_5x5_on_guide_soft in robustness.cpp.
    float soft = p.dilate_soft;
    if (soft >= 1.f) {
        for (uint ch = 0u; ch < nch; ++ch) out[obase + ch] = mn[ch];
    } else {
        soft = max(soft, 0.f);
        for (uint ch = 0u; ch < nch; ++ch)
            out[obase + ch] = soft * mn[ch] + (1.f - soft) * R[obase + ch];
    }
}

// ---- learned refinement of the analytic mask (Config::
// robustness_refine_nn_enabled) ------------------------------------------
//
// One kernel, no intermediate buffers, nothing read back to the host.
//
// That is only possible because the network is POINTWISE: the 24 features and
// both 16-wide hidden layers live in this thread's registers and never reach
// memory, so the whole stage costs one pass over the mask. The CPU twin has to
// materialise a 24-channel feature plane, hand it to Core ML in strips and read
// the result back, which is what puts that path at ~400 ms plus a 49 MB strip.
// Here there is no feature plane at all, and Core ML is not involved: the 761
// weights are compiled in (robustness_refine_weights.h).
//
// Runs AFTER rob_local_min_5x5, on the mask the merge would otherwise consume,
// and is deliberately not dilated again. In place: every thread reads R only at
// its own pixel, so there is no ordering hazard.
//
// The body is one call. Everything it does -- the gather, Eq. 6, the 24
// features, the network, the bounded multiply -- is in
// robustness_refine_shared.h, compiled identically into robustness.cpp. That is
// what makes it testable off-device: tools/rob_refine/refine_bench.cpp runs the
// same functions against the CPU implementation on real frames.
kernel void rob_refine_mask(device float* R [[buffer(0)]],
                            device const float* comp_means [[buffer(1)]],
                            device const float* ref_means [[buffer(2)]],
                            device const float* ref_vars [[buffer(3)]],
                            device const float* std_curve [[buffer(4)]],
                            device const float* diff_curve [[buffer(5)]],
                            device const float* S [[buffer(6)]],
                            device const float* flow [[buffer(7)]],
                            device const uint* match_ambiguous [[buffer(8)]],
                            device const float* weights [[buffer(9)]],
                            constant RefineParams& p [[buffer(10)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.w) || gid.y >= uint(p.h)) return;
    // Copied out of the constant address space so the shared helpers can take a
    // plain thread pointer and stay free of Metal address-space qualifiers.
    // 64 bytes per thread, which the compiler keeps in registers.
    RefineParams pp = p;
    const uint ri = gid.y * uint(p.w) + gid.x;
    R[ri] = rr_refine_pixel(ref_means, ref_vars, comp_means, std_curve, diff_curve,
                            S, flow, match_ambiguous, weights, &pp,
                            int(gid.y), int(gid.x), R[ri]);
}

// L1 BM for ts==16: one thread per tile. Per-shift costs use the same
// warp-then-block reduce order as align.cpp; argmin matches the Python
// CUDA bug (err fixed at s_err[0], update when err < min_v).
struct L1BmParams {
    uint ref_h, ref_w, mov_h, mov_w;
    uint ny, nx, ts, R;
};

inline float cuda_shfl_down_warp_sum_lane0_local(thread float* lane /*32*/) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float next[32];
        for (int i = 0; i < 32; ++i) {
            int src = i + offset;
            float shfl = (src < 32) ? lane[src] : lane[i];
            next[i] = lane[i] + shfl;
        }
        for (int i = 0; i < 32; ++i) lane[i] = next[i];
    }
    return lane[0];
}

inline float warp_then_block_reduce_256(thread float* vals /*256*/) {
    float warp_sums[8];
    for (int w = 0; w < 8; ++w)
        warp_sums[w] = cuda_shfl_down_warp_sum_lane0_local(vals + w * 32);
    float total = warp_sums[0];
    for (int w = 1; w < 8; ++w) total += warp_sums[w];
    return total;
}

inline float warp_then_block_reduce_1024(thread float* vals /*1024*/) {
    float warp_sums[32];
    for (int w = 0; w < 32; ++w)
        warp_sums[w] = cuda_shfl_down_warp_sum_lane0_local(vals + w * 32);
    float total = warp_sums[0];
    for (int w = 1; w < 32; ++w) total += warp_sums[w];
    return total;
}

kernel void l1_bm_ts16(device const float* ref [[buffer(0)]],
                       device const float* mov [[buffer(1)]],
                       device float* flow [[buffer(2)]],
                       constant L1BmParams& p [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= p.ny * p.nx) return;
    uint ty = tid / p.nx;
    uint tx = tid % p.nx;
    int ts = int(p.ts);
    int R = int(p.R);
    int corr = 2 * R + 1;
    int oy = int(ty) * ts;
    int ox = int(tx) * ts;

    // CUDA round(): half away from zero (Metal round matches).
    float fdx = flow[tid * 2u + 0u];
    float fdy = flow[tid * 2u + 1u];
    int flow_dx = int(round(fdx));
    int flow_dy = int(round(fdy));

    float s_err[289]; // Python ts==16 supports 2*R+16 <= 32 -> corr <= 17.
    if (corr > 17) return;

    float per[256];
    for (int sdy = -R; sdy <= R; ++sdy) {
        for (int sdx = -R; sdx <= R; ++sdx) {
            for (int i = 0; i < ts; ++i) {
                int ry = oy + i;
                for (int j = 0; j < ts; ++j) {
                    int rx = ox + j;
                    int tidp = i * ts + j;
                    float rv = (ry < int(p.ref_h) && rx < int(p.ref_w))
                                   ? ref[uint(ry) * p.ref_w + uint(rx)] : 0.f;
                    // cuda_L1_local_search16: shared load omits -R, index adds +R
                    // → sample at (ry+flow+sdy+R, rx+flow+sdx+R).
                    int my = ry + flow_dy + sdy + R;
                    int mx = rx + flow_dx + sdx + R;
                    float mv = (my >= 0 && my < int(p.mov_h) && mx >= 0 && mx < int(p.mov_w))
                                   ? mov[uint(my) * p.mov_w + uint(mx)] : 0.f;
                    per[tidp] = fabs(rv - mv);
                }
            }
            s_err[(sdy + R) * corr + (sdx + R)] = warp_then_block_reduce_256(per);
        }
    }

    // Python CUDA argmin bug for ts==16
    float err = s_err[0];
    int min_shift_x = 0, min_shift_y = 0;
    for (int i = 0; i < corr; ++i) {
        for (int j = 0; j < corr; ++j) {
            float min_v = s_err[i * corr + j];
            if (err < min_v) {
                min_shift_y = i - R;
                min_shift_x = j - R;
            }
        }
    }
    flow[tid * 2u + 0u] = float(flow_dx + min_shift_x);
    flow[tid * 2u + 1u] = float(flow_dy + min_shift_y);
}

// ---------------------------------------------------------------------------
// ICA refine (ICA.py ica_kernel_8 / ica_kernel_16) — one thread per tile.
// Butterfly reduce order matches align.cpp butterfly_reduce_sum (same as CUDA
// shared-mem while N>0 tree). Bilinear: ts==8 clamp-to-edge; else OOB→0.
// ---------------------------------------------------------------------------
kernel void l1_bm_ts32(device const float* ref [[buffer(0)]],
                       device const float* mov [[buffer(1)]],
                       device float* flow [[buffer(2)]],
                       constant L1BmParams& p [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= p.ny * p.nx) return;
    uint ty = tid / p.nx;
    uint tx = tid % p.nx;
    int ts = 32;
    int R = int(p.R);
    int corr = 2 * R + 1;
    if (corr > 17) return;
    int oy = int(ty) * ts;
    int ox = int(tx) * ts;

    float fdx = flow[tid * 2u + 0u];
    float fdy = flow[tid * 2u + 1u];
    int flow_dx = int(round(fdx));
    int flow_dy = int(round(fdy));

    float s_err[289];
    float per[1024];
    for (int sdy = -R; sdy <= R; ++sdy) {
        for (int sdx = -R; sdx <= R; ++sdx) {
            for (int i = 0; i < 32; ++i) {
                int ry = oy + i;
                for (int j = 0; j < 32; ++j) {
                    int rx = ox + j;
                    int tidp = i * 32 + j;
                    float rv = (ry < int(p.ref_h) && rx < int(p.ref_w))
                                   ? ref[uint(ry) * p.ref_w + uint(rx)] : 0.f;
                    int my = ry + flow_dy + sdy;
                    int mx = rx + flow_dx + sdx;
                    float mv = (my >= 0 && my < int(p.mov_h) && mx >= 0 && mx < int(p.mov_w))
                                   ? mov[uint(my) * p.mov_w + uint(mx)] : 0.f;
                    per[tidp] = fabs(rv - mv);
                }
            }
            s_err[(sdy + R) * corr + (sdx + R)] = warp_then_block_reduce_1024(per);
        }
    }

    float err = INFINITY;
    int min_shift_x = 0, min_shift_y = 0;
    for (int i = 0; i < corr; ++i) {
        for (int j = 0; j < corr; ++j) {
            float min_v = s_err[i * corr + j];
            if (err < min_v) {
                min_shift_y = i - R;
                min_shift_x = j - R;
            }
        }
    }
    flow[tid * 2u + 0u] = float(flow_dx + min_shift_x);
    flow[tid * 2u + 1u] = float(flow_dy + min_shift_y);
}

kernel void l1_bm_ts64(device const float* ref [[buffer(0)]],
                       device const float* mov [[buffer(1)]],
                       device float* flow [[buffer(2)]],
                       constant L1BmParams& p [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= p.ny * p.nx) return;
    uint ty = tid / p.nx;
    uint tx = tid % p.nx;
    int ts = 64;
    int R = int(p.R);
    int corr = 2 * R + 1;
    if (corr > 17) return;
    int oy = int(ty) * ts;
    int ox = int(tx) * ts;

    float fdx = flow[tid * 2u + 0u];
    float fdy = flow[tid * 2u + 1u];
    int flow_dx = int(round(fdx));
    int flow_dy = int(round(fdy));

    float s_err[289];
    float per[1024];
    for (int sdy = -R; sdy <= R; ++sdy) {
        for (int sdx = -R; sdx <= R; ++sdx) {
            (void)sdy;
            (void)sdx;
            for (int tyy = 0; tyy < 16; ++tyy) {
                for (int txx = 0; txx < 64; ++txx) {
                    int ti = tyy * 64 + txx;
                    int px = ox + txx;
                    int py0 = oy + tyy * 4;
                    float acc = 0.f;
                    for (int k = 0; k < 4; ++k) {
                        int py = py0 + k;
                        float rv = (py < int(p.ref_h) && px < int(p.ref_w))
                                       ? ref[uint(py) * p.ref_w + uint(px)] : 0.f;
                        int my = py + flow_dy;
                        int mx = px + flow_dx;
                        float mv = (my >= 0 && my < int(p.mov_h) &&
                                    mx >= 0 && mx < int(p.mov_w))
                                       ? mov[uint(my) * p.mov_w + uint(mx)] : 0.f;
                        acc += fabs(rv - mv);
                    }
                    per[ti] = acc;
                }
            }
            s_err[(sdy + R) * corr + (sdx + R)] = warp_then_block_reduce_1024(per);
        }
    }

    float err = INFINITY;
    int min_shift_x = 0, min_shift_y = 0;
    for (int i = 0; i < corr; ++i) {
        for (int j = 0; j < corr; ++j) {
            float min_v = s_err[i * corr + j];
            if (err < min_v) {
                min_shift_y = i - R;
                min_shift_x = j - R;
            }
        }
    }
    flow[tid * 2u + 0u] = float(flow_dx + min_shift_x);
    flow[tid * 2u + 1u] = float(flow_dy + min_shift_y);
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
kernel void ica_refine_tile(device const float* ref [[buffer(0)]],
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
kernel void pyr_conv_y(device const float* in [[buffer(0)]],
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
kernel void pyr_conv_x(device const float* in [[buffer(0)]],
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
kernel void pyr_subsample(device const float* in [[buffer(0)]],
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
kernel void align_sobel_x(device const float* img [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant AlignImgParams& p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    float vm = (gid.x >= 1u) ? img[gid.y * p.w + (gid.x - 1u)] : 0.f;
    float vp = (gid.x + 1u < p.w) ? img[gid.y * p.w + (gid.x + 1u)] : 0.f;
    out[gid.y * p.w + gid.x] = -vm + vp;
}

// compute_sobel_grady: out = -I[y-1,x] + I[y+1,x], OOB → 0
kernel void align_sobel_y(device const float* img [[buffer(0)]],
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
kernel void align_hessian(device const float* gx [[buffer(0)]],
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

kernel void lk_refine_fresh(device float* flow [[buffer(0)]],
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
kernel void bm_subpixel_refine(device float* flow [[buffer(0)]],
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

kernel void align_upscale_flow(device const float* in_flow [[buffer(0)]],
                               device float* out_flow [[buffer(1)]],
                               constant AlignUpscaleParams& p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.target_nx || gid.y >= p.target_ny) return;
    uint o = (gid.y * p.target_nx + gid.x) * 2u;
    if (gid.y < p.up_ny && gid.x < p.up_nx) {
        uint sy = min(p.in_ny - 1u, gid.y / p.repeat_factor);
        uint sx = min(p.in_nx - 1u, gid.x / p.repeat_factor);
        uint s = (sy * p.in_nx + sx) * 2u;
        float sfac = float(p.upsample_factor);
        out_flow[o + 0u] = in_flow[s + 0u] * sfac;
        out_flow[o + 1u] = in_flow[s + 1u] * sfac;
    } else {
        out_flow[o + 0u] = 0.f;
        out_flow[o + 1u] = 0.f;
    }
}

// upscale_lvl bilinear — Handheld-Multi-Frame-Super-Resolution-1.4.
// F.interpolate(mode="bilinear", align_corners=False) then scale by
// upsample_factor; pad the uncovered bottom/right strip with 0. Twin of
// upscale_flow_bilinear_14() in align.cpp. Only dispatched under align_match_14.
kernel void align_upscale_flow_bilinear(device const float* in_flow [[buffer(0)]],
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

// ---------------------------------------------------------------------------
// merge normalize — 1:1 encode_band_rows num/den → RGB16 (DNG band)
// ---------------------------------------------------------------------------
kernel void align_upscale_flow_460(device const float* in_flow [[buffer(0)]],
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

struct MergeNormParams {
    uint bh, Ws, nch, bake;
    float wb0, wb1, wb2;
    float m00, m01, m02, m10, m11, m12, m20, m21, m22;
    float sg0, sg1, sg2;   // un-white-balance store gains (1 = off)
    // Preview grid, for the fused kernel only. The host thumbnail used to be
    // sampled from num/den, which the fused path never stores, so the sampled
    // pixels' NORMALIZED camera RGB is written out here instead and the host
    // applies the same colour transform, curve and LUT it always did.
    // prev_step == 0 disables it (the standalone normalise kernel never sets it).
    uint y0;
    uint prev_step;
    uint prev_h, prev_w;
    float prev_scale;
    uint _pad0, _pad1, _pad2, _pad3;   // 112 bytes, a multiple of 16 for setBytes
};

inline float norm_to_srgb(float v) {
    v = clamp(v, 0.f, 1.f);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * pow(v, 1.f / 2.4f) - 0.055f;
}

// num/den -> three 16-bit output samples. Extracted from
// merge_normalize_rgb16 so the fused band kernel below, which never stores
// num/den at all, runs the identical arithmetic on the values it already holds
// in registers.
inline void merge_norm_pixel(float n0, float n1, float n2,
                             float d0, float d1, float d2,
                             constant MergeNormParams& p,
                             thread ushort& o0, thread ushort& o1, thread ushort& o2,
                             thread float& out_cn0, thread float& out_cn1,
                             thread float& out_cn2) {
    float cn0 = (d0 > 0.f) ? n0 / d0 : 0.f;
    float cn1 = 0.f, cn2 = 0.f;
    if (p.nch >= 2u) cn1 = (d1 > 0.f) ? n1 / d1 : 0.f;
    if (p.nch >= 3u) cn2 = (d2 > 0.f) ? n2 / d2 : 0.f;
    out_cn0 = cn0;
    out_cn1 = cn1;
    out_cn2 = cn2;
    float lin0, lin1, lin2;
    if (p.bake != 0u && p.nch >= 3u) {
        float wr = cn0 * p.wb0, wg = cn1 * p.wb1, wb = cn2 * p.wb2;
        lin0 = p.m00 * wr + p.m01 * wg + p.m02 * wb;
        lin1 = p.m10 * wr + p.m11 * wg + p.m12 * wb;
        lin2 = p.m20 * wr + p.m21 * wg + p.m22 * wb;
    } else if (p.nch >= 3u) {
        lin0 = cn0; lin1 = cn1; lin2 = cn2;
    } else {
        lin0 = lin1 = lin2 = cn0;
    }
    float v0 = (p.bake != 0u) ? norm_to_srgb(lin0) : clamp(lin0 * p.sg0, 0.f, 1.f);
    float v1 = (p.bake != 0u) ? norm_to_srgb(lin1) : clamp(lin1 * p.sg1, 0.f, 1.f);
    float v2 = (p.bake != 0u) ? norm_to_srgb(lin2) : clamp(lin2 * p.sg2, 0.f, 1.f);
    o0 = ushort(v0 * 65535.f + 0.5f);
    o1 = ushort(v1 * 65535.f + 0.5f);
    o2 = ushort(v2 * 65535.f + 0.5f);
}

kernel void merge_normalize_rgb16(device const float* num [[buffer(0)]],
                                  device const float* den [[buffer(1)]],
                                  device ushort* out [[buffer(2)]],
                                  constant MergeNormParams& p [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.Ws || gid.y >= p.bh) return;
    uint pi = (gid.y * p.Ws + gid.x) * p.nch;
    float n1 = 0.f, n2 = 0.f, d1 = 0.f, d2 = 0.f;
    if (p.nch >= 2u) { n1 = num[pi + 1u]; d1 = den[pi + 1u]; }
    if (p.nch >= 3u) { n2 = num[pi + 2u]; d2 = den[pi + 2u]; }
    ushort o0, o1, o2;
    float cn0, cn1, cn2;
    merge_norm_pixel(num[pi], n1, n2, den[pi], d1, d2, p, o0, o1, o2, cn0, cn1, cn2);
    uint o = (gid.y * p.Ws + gid.x) * 3u;
    out[o + 0u] = o0;
    out[o + 1u] = o1;
    out[o + 2u] = o2;
}

// Accumulator health counters, laid out to match AccumDiag in merge.cpp:
//   0-2   den_zero[3]        3-5   den_tiny[3]
//   6-8   den_nonfinite[3]   9-11  num_nonfinite[3]
//   12    only_green         13    rgb_all_zero
// `pixels` is simply the band size and is filled in on the host. Only anomalies
// increment, so a healthy burst pays nothing, and every field is a count, so
// dispatch order cannot change the result.
inline void merge_diag_count(device atomic_uint* diag, uint nch,
                             float n0, float n1, float n2,
                             float d0, float d1, float d2) {
    float nv[3] = {n0, n1, n2};
    float dv[3] = {d0, d1, d2};
    const uint c = min(nch, 3u);
    for (uint ch = 0u; ch < c; ++ch) {
        if (!isfinite(nv[ch]))
            atomic_fetch_add_explicit(&diag[9u + ch], 1u, memory_order_relaxed);
        if (!isfinite(dv[ch]))
            atomic_fetch_add_explicit(&diag[6u + ch], 1u, memory_order_relaxed);
        else if (dv[ch] == 0.f)
            atomic_fetch_add_explicit(&diag[ch], 1u, memory_order_relaxed);
        else if (dv[ch] > 0.f && dv[ch] < 1e-12f)
            atomic_fetch_add_explicit(&diag[3u + ch], 1u, memory_order_relaxed);
    }
    if (nch >= 3u) {
        if (dv[0] == 0.f && dv[1] == 0.f && dv[2] == 0.f)
            atomic_fetch_add_explicit(&diag[13u], 1u, memory_order_relaxed);
        else if (dv[0] == 0.f && dv[1] > 0.f && dv[2] == 0.f)
            atomic_fetch_add_explicit(&diag[12u], 1u, memory_order_relaxed);
    }
}

// One band of the output, every comparison frame and the reference, normalised
// and written as 16-bit rows -- in a single dispatch.
//
// The accumulators never reach memory. Banded merging used to read and rewrite
// num/den once per fused group of four frames plus once for the reference, and
// online merging once per frame over the WHOLE output: at 48MP that is 2.34GB of
// traffic per pass. Here they are registers, so the band costs its gathers and
// 22.5MB of output rows, and the full-size accumulator stops existing.
//
// Bit-identical to the per-dispatch form: the accumulation order per output
// pixel is unchanged -- comparison frames in index order, then the reference --
// and merge_comp_contrib / merge_ref_contrib / merge_norm_pixel are the same
// code the other kernels call. A float32 stored to memory and reloaded is exact,
// which is why removing those round trips cannot move a value.
//
// Every frame reads from a slice of one shared buffer (see
// MergeCompParams::img_off and friends), so the binding count does not grow with
// burst length. The host refuses this path when a reference overwrite could fire
// (p.robustness_denoise != 0), because discarding the comparison contributions
// mid-accumulation has no meaning once they are already summed in registers.
kernel void merge_band_fused(device ushort* out16          [[buffer(0)]],
                             constant MergeCompParams* ps  [[buffer(1)]],
                             constant uint& nframes        [[buffer(2)]],
                             device const float* imgs      [[buffer(3)]],
                             device const float* flows     [[buffer(4)]],
                             device const float* covs      [[buffer(5)]],
                             device const float* robs      [[buffer(6)]],
                             constant MergeRefParams& rp   [[buffer(7)]],
                             device const float* ref_img   [[buffer(8)]],
                             device const float* ref_cov   [[buffer(9)]],
                             device const float* ref_acc   [[buffer(10)]],
                             constant MergeNormParams& np  [[buffer(11)]],
                             device atomic_uint* diag      [[buffer(12)]],
                             device float* prev            [[buffer(13)]],
                             device const float* affines   [[buffer(14)]],
                             device const half* denses     [[buffer(15)]],
                             device const half* ref_demo   [[buffer(16)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= np.Ws || gid.y >= np.bh) return;
    const uint hr_j = gid.x;
    const uint local_i = gid.y;

    float n0 = 0.f, n1 = 0.f, n2 = 0.f;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f;

    for (uint g = 0u; g < nframes; ++g) {
        merge_comp_contrib(imgs + ps[g].img_off,
                           flows + ps[g].flow_off,
                           affines + ps[g].affine_off,
                           denses,                 // placeholder; this path sets dense_flow=0
                           covs + ps[g].cov_off,
                           robs + ps[g].rob_off,
                           ps[g], hr_j, local_i,
                           n0, n1, n2, d0, d1, d2);
    }

    bool overwrite = false;
    // d0..d2 are the comparison frames' totals at this point (reference is last).
    merge_ref_contrib(ref_img, ref_cov, ref_acc, rp, hr_j, local_i,
                      n0, n1, n2, d0, d1, d2, overwrite,
                      ref_demo, d0, d1, d2);

    merge_diag_count(diag, np.nch, n0, n1, n2, d0, d1, d2);

    ushort o0, o1, o2;
    float cn0, cn1, cn2;
    merge_norm_pixel(n0, n1, n2, d0, d1, d2, np, o0, o1, o2, cn0, cn1, cn2);
    const uint o = (local_i * np.Ws + hr_j) * 3u;
    out16[o + 0u] = o0;
    out16[o + 1u] = o1;
    out16[o + 2u] = o2;

    // Preview sample. Same predicate and same (py, px) mapping as the host loop
    // in encode_band_rows_ptr -- absolute output row, both indices truncated --
    // so the thumbnail is built from the same pixels it always was.
    if (np.prev_step != 0u) {
        const uint gy = np.y0 + local_i;
        if ((gy % np.prev_step) == 0u && (hr_j % np.prev_step) == 0u) {
            const uint py = min(np.prev_h - 1u, uint(float(gy) * np.prev_scale));
            const uint px = min(np.prev_w - 1u, uint(float(hr_j) * np.prev_scale));
            const uint po = (py * np.prev_w + px) * 3u;
            prev[po + 0u] = cn0;
            prev[po + 1u] = cn1;
            prev[po + 2u] = cn2;
        }
    }
}


// ===========================================================================
// robust_nn (Config::robust_nn_enabled): learned refinement of the analytic
// robustness mask, tools/robust_nn. R = sigmoid(logit(R0) + delta(features)),
// ~2.3k parameters, features and net in core/robust_nn_shared.h (shared with
// the parity-tested CPU reference). Runs at GUIDE resolution (one pixel per
// RGGB quad), the grid the net was trained on.
//
// Memory: one fused kernel. Each 16x16 threadgroup builds its warped-grey tile
// (26x26) and its 18x18 feature halo in threadgroup memory (~21 KB) and runs
// the net from there -- no feature planes in device memory. The only device
// buffers are the pinned reference grey (per burst), R0 in and R out.
//
// v31 (RNN_CTX > 0, core/robust_nn_shared.h "tile branch"): the net also sees
// its own flow tile. Two small passes before the fused kernel: rnn_tile_pool
// (one threadgroup per flow tile: warped grey + the tile's 14 features, their
// mean and max -> K1, RNN_CTX floats per tile) and rnn_tile_conv (3x3 over the
// tile grid -> K2), ~RNN_CTX x 4 bytes per tile of device memory (~0.4 MB at
// 12 MP). The fused kernel adds K3 of its tile's value to layer 2. The
// features are computed twice (pool pass + fused kernel): ~2x the mask step.
// ===========================================================================

// Mirrors RnnAppParamsCPU in metal_gpu.mm (static_assert'ed there: 96 bytes).
struct RnnAppParams {
    int width, height, flow_step;
    float noise_a, noise_b, clip_level;
    uint flow_ny, flow_nx;
    float tile_size;
    uint affine, homog, _pad0;
    float hmat[9];
    float sharp_lo, sharp_hi;   // output sharpening, identity when hi <= lo
    float _pad3;
};

// Grey of the Bayer guide (R, mean G, B): the RGGB quad mean the net was trained on.
struct RnnGuideGrey {
    device const float* g;
    int w;
    float operator()(int x, int y) const {
        uint o = uint(y * w + x) * 3u;
        return 0.25f * g[o] + 0.5f * g[o + 1u] + 0.25f * g[o + 2u];
    }
};

// The correspondence rob_make_mask scores for a guide pixel (nch == 3 branch):
// nearest tile or affine flow at the quad's raw centre, halved to guide px,
// then the optional global homography. Returned as a displacement in guide px.
// use_h = 0 leaves the homography out: the flow-consistency features read that
// residual, because a large global rotation turns the composed displacement
// into a steep smooth gradient (~1 px between neighbouring tiles at 7 deg) that
// the net was trained to read as rotated, misaligned tiles. The warp (use_h = 1)
// still samples the comparison through the homography.
struct RnnAppFlow {
    device const float* flow;
    device const float* jac;
    constant RnnAppParams* p;
    uint use_h;
    void operator()(int x, int y, thread float& dx, thread float& dy) const {
        float ry = 2.f * float(y) + 0.5f, rx = 2.f * float(x) + 0.5f;
        float fx, fy;
        if (p->affine != 0u) {
            float rdx, rdy;
            flow_sample_affine(flow, jac, p->flow_ny, p->flow_nx, ry, rx, p->tile_size, rdx, rdy);
            fx = 0.5f * rdx;
            fy = 0.5f * rdy;
        } else {
            int py = min(int(ry / p->tile_size), int(p->flow_ny) - 1);
            int px = min(int(rx / p->tile_size), int(p->flow_nx) - 1);
            uint fi = (uint(py) * p->flow_nx + uint(px)) * 2u;
            fx = 0.5f * flow[fi + 0u];
            fy = 0.5f * flow[fi + 1u];
        }
        float sx = float(x) + fx, sy = float(y) + fy;
        if (use_h != 0u && p->homog != 0u) {
            float px2 = 2.f * sx, py2 = 2.f * sy;
            float wq = p->hmat[6] * px2 + p->hmat[7] * py2 + p->hmat[8];
            float iwq = (wq != 0.f) ? 1.f / wq : 0.f;
            sx = 0.5f * (p->hmat[0] * px2 + p->hmat[1] * py2 + p->hmat[2]) * iwq;
            sy = 0.5f * (p->hmat[3] * px2 + p->hmat[4] * py2 + p->hmat[5]) * iwq;
        }
        dx = sx - float(x);
        dy = sy - float(y);
    }
};

#define RNN_TS 16                          // output tile per threadgroup
#define RNN_JR 5                           // warped-grey apron: 1 (conv) + 4 (widest window)
#define RNN_JN (RNN_TS + 2 * RNN_JR)       // 26
#define RNN_HN (RNN_TS + 2)                // 18: feature halo for the 3x3 conv

struct RnnTgImg {
    threadgroup const float* s;
    int ox, oy;
    float operator()(int x, int y) const { return s[(y - oy) * RNN_JN + (x - ox)]; }
};
struct RnnTgFeat {
    threadgroup const float* s;
    int ox, oy;
    float operator()(int c, int x, int y) const { return s[(c * RNN_HN + (y - oy)) * RNN_HN + (x - ox)]; }
};

#if RNN_CTX > 0
#define RNN_TMAX 32                        // largest flow tile (guide px) the tile branch runs at
#define RNN_TPT 64                         // rnn_tile_pool threads per group (host dispatches at most this)
#define RNN_TJN (RNN_TMAX + 8)             // warped-grey tile + 4 px apron (widest feature window)

struct RnnTgImgN {                         // threadgroup tile with a runtime row stride
    threadgroup const float* s;
    int ox, oy, n;
    float operator()(int x, int y) const { return s[(y - oy) * n + (x - ox)]; }
};

// v31 pass A: one threadgroup per flow tile (p.flow_step guide px, grid origin
// 0, ceil(W/fs) x ceil(H/fs) groups of at most RNN_TPT threads): the tile's
// features, their mean and max over the in-image pixels -> K1 summary.
kernel void rnn_tile_pool(device const float* ref_grey [[buffer(0)]],
                          device const float* comp_guide [[buffer(1)]],
                          device const float* r0 [[buffer(2)]],
                          device float* tileA [[buffer(3)]],
                          device const float* flow [[buffer(4)]],
                          device const float* jac [[buffer(5)]],
                          constant RnnAppParams& p [[buffer(6)]],
                          uint2 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint2 tpt [[threads_per_threadgroup]]) {
    threadgroup float sJ[RNN_TJN * RNN_TJN];
    threadgroup float sA[RNN_TPT * RNN_NF];
    threadgroup float sM[RNN_TPT * RNN_NF];
    threadgroup int sC[RNN_TPT];
    const int W = p.width, H = p.height, fs = min(p.flow_step, RNN_TMAX);
    const int nt = min(int(tpt.x * tpt.y), RNN_TPT);
    const bool active = int(tid) < nt;      // threads beyond RNN_TPT only keep the barriers uniform
    const int x0 = int(tgid.x) * fs, y0 = int(tgid.y) * fs;
    const int jn = fs + 8;
    RNNParams P = {W, H, p.flow_step, p.noise_a, p.noise_b, p.clip_level, int(p.affine), 0};
    RnnAppFlow fl = {flow, jac, &p, 1u};
    RnnAppFlow fr = {flow, jac, &p, 0u};
    RnnGuideGrey cg = {comp_guide, W};
    for (int i = int(tid); active && i < jn * jn; i += nt) {
        int gx = clamp(x0 - 4 + i % jn, 0, W - 1);
        int gy = clamp(y0 - 4 + i / jn, 0, H - 1);
        sJ[i] = rnn_warp_at(cg, fl, W, H, gx, gy);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    RNNImg rf = {ref_grey, W};
    RnnTgImgN tj = {sJ, x0 - 4, y0 - 4, jn};
    float acc[RNN_NF], mx[RNN_NF];
    for (int c = 0; c < RNN_NF; ++c) { acc[c] = 0.f; mx[c] = -1e30f; }
    int cnt = 0;
    for (int i = int(tid); active && i < fs * fs; i += nt) {
        int x = x0 + i % fs, y = y0 + i / fs;
        if (x >= W || y >= H) continue;
        float f[RNN_NF];
        rnn_features_at(rf, tj, fr, r0[y * W + x], P, x, y, f);
        for (int c = 0; c < RNN_NF; ++c) { acc[c] += f[c]; mx[c] = max(mx[c], f[c]); }
        ++cnt;
    }
    if (active) {
        for (int c = 0; c < RNN_NF; ++c) { sA[tid * RNN_NF + c] = acc[c]; sM[tid * RNN_NF + c] = mx[c]; }
        sC[tid] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    float avg[RNN_NF], m[RNN_NF];
    int n = 0;
    for (int c = 0; c < RNN_NF; ++c) { avg[c] = 0.f; m[c] = -1e30f; }
    for (int t = 0; t < nt; ++t) {
        n += sC[t];
        for (int c = 0; c < RNN_NF; ++c) { avg[c] += sA[t * RNN_NF + c]; m[c] = max(m[c], sM[t * RNN_NF + c]); }
    }
    float cs[RNN_CTX];
    if (n > 0) {
        for (int c = 0; c < RNN_NF; ++c) avg[c] = avg[c] / float(n);
        rnn_tile_summary(avg, m, cs);
    } else {
        for (int o = 0; o < RNN_CTX; ++o) cs[o] = 0.f;
    }
    const uint nxg = uint((W + fs - 1) / fs);
    const uint ti = tgid.y * nxg + tgid.x;
    for (int o = 0; o < RNN_CTX; ++o) tileA[ti * uint(RNN_CTX) + uint(o)] = cs[o];
}

// v31 pass B: 3x3 over the tile grid (one thread per tile).
kernel void rnn_tile_conv(device const float* tileA [[buffer(0)]],
                          device float* tileB [[buffer(1)]],
                          constant RnnAppParams& p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const int fs = min(p.flow_step, RNN_TMAX);
    const int nxg = (p.width + fs - 1) / fs, nyg = (p.height + fs - 1) / fs;
    if (int(gid.x) >= nxg || int(gid.y) >= nyg) return;
    RNNTileA ta = {tileA, nxg};
    float o[RNN_CTX];
    rnn_tile_conv_at(ta, nxg, nyg, int(gid.x), int(gid.y), o);
    const uint ti = gid.y * uint(nxg) + gid.x;
    for (int c = 0; c < RNN_CTX; ++c) tileB[ti * uint(RNN_CTX) + uint(c)] = o[c];
}
#endif

kernel void rnn_grey_from_guide(device float* grey [[buffer(0)]],
                                device const float* guide [[buffer(1)]],
                                constant uint2& dims [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    uint i = gid.y * dims.x + gid.x;
    grey[i] = 0.25f * guide[3u * i] + 0.5f * guide[3u * i + 1u] + 0.25f * guide[3u * i + 2u];
}

// Dispatch as threadgroups of any size over ceil(W/16) x ceil(H/16); every
// phase strides by the threadgroup's thread count, so the kernel is correct
// whatever maxTotalThreadsPerThreadgroup the compiler allows.
kernel void rnn_refine_mask(device const float* ref_grey [[buffer(0)]],
                            device const float* comp_guide [[buffer(1)]],
                            device const float* r0 [[buffer(2)]],
                            device float* r_out [[buffer(3)]],
                            device const float* flow [[buffer(4)]],
                            device const float* jac [[buffer(5)]],
                            constant RnnAppParams& p [[buffer(6)]],
                            device const float* tileB [[buffer(7)]],   // v31: K2 per flow tile (unused if RNN_CTX == 0)
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 tpt [[threads_per_threadgroup]]) {
    threadgroup float sJ[RNN_JN * RNN_JN];
    threadgroup float sF[RNN_NF * RNN_HN * RNN_HN];
    const int W = p.width, H = p.height;
    const int nt = int(tpt.x * tpt.y);
    const int x0 = int(tgid.x) * RNN_TS, y0 = int(tgid.y) * RNN_TS;
    RNNParams P = {W, H, p.flow_step, p.noise_a, p.noise_b, p.clip_level, int(p.affine), 0};   // pad0: affine mode (v34 feature)
    RnnAppFlow fl = {flow, jac, &p, 1u};    // warp: full correspondence
    RnnAppFlow fr = {flow, jac, &p, 0u};    // flow features: residual after the homography

    // 1) warped comparison grey J over the tile + apron (clamped coords)
    RnnGuideGrey cg = {comp_guide, W};
    for (int i = int(tid); i < RNN_JN * RNN_JN; i += nt) {
        int gx = clamp(x0 - RNN_JR + i % RNN_JN, 0, W - 1);
        int gy = clamp(y0 - RNN_JR + i / RNN_JN, 0, H - 1);
        sJ[i] = rnn_warp_at(cg, fl, W, H, gx, gy);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) features over the 18x18 halo. Entries whose position lies outside the
    // image hold the clamped pixel's features and are never read (every read
    // below goes through clamped coordinates).
    RNNImg rf = {ref_grey, W};
    RnnTgImg tj = {sJ, x0 - RNN_JR, y0 - RNN_JR};
    for (int i = int(tid); i < RNN_HN * RNN_HN; i += nt) {
        int gx = clamp(x0 - 1 + i % RNN_HN, 0, W - 1);
        int gy = clamp(y0 - 1 + i / RNN_HN, 0, H - 1);
        float f[RNN_NF];
        rnn_features_at(rf, tj, fr, r0[gy * W + gx], P, gx, gy, f);
        for (int c = 0; c < RNN_NF; ++c) sF[c * RNN_HN * RNN_HN + i] = f[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) the net
    RnnTgFeat tf = {sF, x0 - 1, y0 - 1};
    for (int i = int(tid); i < RNN_TS * RNN_TS; i += nt) {
        int x = x0 + i % RNN_TS, y = y0 + i / RNN_TS;
        if (x >= W || y >= H) continue;
#if RNN_CTX > 0
        const int fs = min(p.flow_step, RNN_TMAX);
        const uint ti = uint(y / fs) * uint((W + fs - 1) / fs) + uint(x / fs);
        float tb[RNN_CTX];
        for (int c = 0; c < RNN_CTX; ++c) tb[c] = tileB[ti * uint(RNN_CTX) + uint(c)];
        float R = rnn_net_tile_at(tf, tb, r0[y * W + x], W, H, x, y);
#else
        float R = rnn_net_at(tf, r0[y * W + x], W, H, x, y);
#endif
        // Decisiveness (Config::robust_nn_reject_below / _accept_above): the net
        // outputs a calibrated probability and hedges at ~0.3 on ghosts, which
        // the merge's normalisation still lets through. Below lo -> 0, above hi -> 1.
        if (p.sharp_hi > p.sharp_lo)
            R = clamp((R - p.sharp_lo) / (p.sharp_hi - p.sharp_lo), 0.f, 1.f);
        r_out[y * W + x] = R;
    }
}

// ===========================================================================
// robust_nn v15 (Config::robust_nn_v15_enabled): pixel-seeing refinement over
// its own v14 base (core/robust_nn15_weights.h, ~15k parameters). Besides the
// 14 features it sees the noise-normalised pixels of the reference and the
// aligned comparison through four dilated 3x3 convs (a 17x17 view), so its mask
// follows where inside a tile a ghost actually shows.
//
// Memory: the image is processed in bands of RNN15_BAND output rows. Each band
// stage writes a small band buffer (warped grey, 14 features, 19 inputs, two
// 16-channel activation planes) holding only the rows it needs plus the halo
// the next stage reads (13 / 9 / 8 / 7 / 5 rows), so the extra memory is
// ~25 MB at 12 MP and does not grow with the burst. Per-pixel kernels, no
// threadgroup memory; the host encodes all stages of all bands in one serial
// compute encoder (each dispatch completes before the next).
// ===========================================================================

// Mirrors Rnn15BandCPU in metal_gpu.mm (static_assert'ed there: 64 bytes).
struct Rnn15Band {
    int lo, hi;                 // absolute rows this dispatch computes
    int jb, jn, fb, fn, xb, xn; // band buffers (warped grey, features, inputs): first row, row count
    int ib, in_, ob, on;        // conv / head: input and output plane buffers: first row, row count
    int layer, dil;             // conv layer 1..4 and its dilation
    int _pad0, _pad1;
};

struct Rnn15Rows {                 // one plane, rows [base, base + n)
    device const float* p;
    int w, base;
    float operator()(int x, int y) const { return p[(y - base) * w + x]; }
};
struct Rnn15Planes {               // [c][rows][w], rows [base, base + rows)
    device const float* p;
    int w, base, rows;
    float operator()(int c, int x, int y) const { return p[(c * rows + (y - base)) * w + x]; }
};

kernel void rnn15_warp(device const float* comp_guide [[buffer(0)]],
                       device float* jband [[buffer(1)]],
                       device const float* flow [[buffer(2)]],
                       device const float* jac [[buffer(3)]],
                       constant RnnAppParams& p [[buffer(4)]],
                       constant Rnn15Band& b [[buffer(5)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x), y = b.lo + int(gid.y);
    if (x >= p.width || y >= b.hi) return;
    RnnGuideGrey cg = {comp_guide, p.width};
    RnnAppFlow fl = {flow, jac, &p, 1u};    // warp: full correspondence
    jband[(y - b.jb) * p.width + x] = rnn_warp_at(cg, fl, p.width, p.height, x, y);
}

kernel void rnn15_feat(device const float* ref_grey [[buffer(0)]],
                       device const float* jband [[buffer(1)]],
                       device const float* r0 [[buffer(2)]],
                       device float* fband [[buffer(3)]],
                       device const float* flow [[buffer(4)]],
                       device const float* jac [[buffer(5)]],
                       constant RnnAppParams& p [[buffer(6)]],
                       constant Rnn15Band& b [[buffer(7)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const int W = p.width, x = int(gid.x), y = b.lo + int(gid.y);
    if (x >= W || y >= b.hi) return;
    RNNParams P = {W, p.height, p.flow_step, p.noise_a, p.noise_b, p.clip_level, 0, 0};
    RnnAppFlow fl = {flow, jac, &p, 0u};    // flow features: residual after the homography
    RNNImg rf = {ref_grey, W};
    Rnn15Rows tj = {jband, W, b.jb};
    float f[RNN_NF];
    rnn_features_at(rf, tj, fl, r0[y * W + x], P, x, y, f);
    for (int c = 0; c < RNN_NF; ++c) fband[(c * b.fn + (y - b.fb)) * W + x] = f[c];
}

kernel void rnn15_inputs(device const float* ref_grey [[buffer(0)]],
                         device const float* jband [[buffer(1)]],
                         device const float* fband [[buffer(2)]],
                         device const float* r0 [[buffer(3)]],
                         device float* xband [[buffer(4)]],
                         constant RnnAppParams& p [[buffer(5)]],
                         constant Rnn15Band& b [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const int W = p.width, x = int(gid.x), y = b.lo + int(gid.y);
    if (x >= W || y >= b.hi) return;
    RNNParams P = {W, p.height, p.flow_step, p.noise_a, p.noise_b, p.clip_level, 0, 0};
    RNNImg rf = {ref_grey, W};
    Rnn15Rows tj = {jband, W, b.jb};
    Rnn15Planes tf = {fband, W, b.fb, b.fn};
    float xin[RNN15_CIN];
    rnn15_inputs_at(rf, tj, tf, r0[y * W + x], P, x, y, xin);
    for (int c = 0; c < RNN15_CIN; ++c) xband[(c * b.xn + (y - b.xb)) * W + x] = xin[c];
}

kernel void rnn15_conv(device const float* in [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       constant RnnAppParams& p [[buffer(2)]],
                       constant Rnn15Band& b [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const int W = p.width, x = int(gid.x), y = b.lo + int(gid.y);
    if (x >= W || y >= b.hi) return;
    Rnn15Planes ti = {in, W, b.ib, b.in_};
    const int cin = (b.layer == 1) ? RNN15_CIN : RNN15_CH;
    RNN_CPTR float* w = (b.layer == 1) ? RNN15_W1 : ((b.layer == 2) ? RNN15_W2 : ((b.layer == 3) ? RNN15_W3 : RNN15_W4));
    RNN_CPTR float* bias = (b.layer == 1) ? RNN15_B1 : ((b.layer == 2) ? RNN15_B2 : ((b.layer == 3) ? RNN15_B3 : RNN15_B4));
    float o[RNN15_CH];
    rnn15_conv_at(ti, cin, w, bias, b.dil, W, p.height, x, y, o);
    for (int c = 0; c < RNN15_CH; ++c) out[(c * b.on + (y - b.ob)) * W + x] = o[c];
}

kernel void rnn15_out(device const float* hband [[buffer(0)]],
                      device const float* xband [[buffer(1)]],
                      device float* r_out [[buffer(2)]],
                      constant RnnAppParams& p [[buffer(3)]],
                      constant Rnn15Band& b [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const int W = p.width, x = int(gid.x), y = b.lo + int(gid.y);
    if (x >= W || y >= b.hi) return;
    Rnn15Planes th = {hband, W, b.ib, b.in_};
    const float zb = 4.0f * xband[((RNN15_CIN - 1) * b.xn + (y - b.xb)) * W + x];
    float R = rnn15_out_at(th, zb, x, y);
    if (p.sharp_hi > p.sharp_lo)
        R = clamp((R - p.sharp_lo) / (p.sharp_hi - p.sharp_lo), 0.f, 1.f);
    r_out[y * W + x] = R;
}


// ============================================================================
// Structure tensors (core/structure_map.cpp twin) and the RCam structure-match
// factor (Config::rcam_structure_match; rcam_structure_match_apply twin). All
// planes are plane-major: channel ch of half-res pixel o at [ch * gh * gw + o].
struct SmParams {
    uint gh, gw, w, ntaps;        // half-res dims; raw row stride; Gaussian taps (centre first)
    uint ts, fny, fnx, bil;       // tile size; flow grid; bilinear tile flow (rcam_mfm_flow_bilinear)
    uint mwin_r, _u0, _u1, _u2;   // local-min radius (half-res px)
    float na, nb, kts, kta;       // DNG noise alpha/beta; 1/tau_strength; 1/tau_angle
    float ksig, _f0, _f1, _f2;    // noise gate (x noise trace)
    float taps[16];
};

// sqrt of the 2x2 quad mean at half-res (y, x), edge-clamped (= the CPU's clamped
// central-difference neighbours).
inline float sm_grey(device const float* raw, constant SmParams& p, int y, int x) {
    y = clamp(y, 0, int(p.gh) - 1);
    x = clamp(x, 0, int(p.gw) - 1);
    const uint r0 = uint(2 * y) * p.w + uint(2 * x);
    const float s = raw[r0] + raw[r0 + 1u] + raw[r0 + p.w] + raw[r0 + p.w + 1u];
    return sqrt(max(0.f, s * 0.25f));
}

// Unsmoothed tensor components + per-axis gradient noise variance.
kernel void sm_tensor(device const float* raw [[buffer(0)]],
                      device float* J [[buffer(1)]],
                      constant SmParams& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.gw || gid.y >= p.gh) return;
    const int y = int(gid.y), x = int(gid.x);
    const float gx = 0.5f * (sm_grey(raw, p, y, x + 1) - sm_grey(raw, p, y, x - 1));
    const float gy = 0.5f * (sm_grey(raw, p, y + 1, x) - sm_grey(raw, p, y - 1, x));
    const float v = sm_grey(raw, p, y, x);
    const float m = max(1e-5f, v * v);
    const uint plane = p.gh * p.gw, o = gid.y * p.gw + gid.x;
    J[o] = gx * gx;
    J[plane + o] = gx * gy;
    J[2u * plane + o] = gy * gy;
    J[3u * plane + o] = (p.na * m + p.nb) / (32.f * m);
}

kernel void sm_blur_h(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant SmParams& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.gw || gid.y >= p.gh) return;
    const uint plane = p.gh * p.gw;
    const int r = int(p.ntaps) - 1, W = int(p.gw), x = int(gid.x);
    for (uint c = 0u; c < 4u; ++c) {
        device const float* src = in + c * plane + gid.y * p.gw;
        float s = p.taps[0] * src[x];
        for (int i = 1; i <= r; ++i) s += p.taps[i] * (src[max(0, x - i)] + src[min(W - 1, x + i)]);
        out[c * plane + gid.y * p.gw + gid.x] = s;
    }
}

kernel void sm_blur_v(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant SmParams& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.gw || gid.y >= p.gh) return;
    const uint plane = p.gh * p.gw;
    const int r = int(p.ntaps) - 1, H = int(p.gh), y = int(gid.y);
    for (uint c = 0u; c < 4u; ++c) {
        device const float* src = in + c * plane + gid.x;
        float s = p.taps[0] * src[uint(y) * p.gw];
        for (int i = 1; i <= r; ++i)
            s += p.taps[i] * (src[uint(max(0, y - i)) * p.gw] + src[uint(min(H - 1, y + i)) * p.gw]);
        out[c * plane + gid.y * p.gw + gid.x] = s;
    }
}

// Noise-subtracted strength / coherence / doubled-angle direction of one tensor.
struct SmDesc { float s, coh, ux, uy; };
inline SmDesc sm_describe(float a, float b, float d, float nv) {
    const float rt = sqrt(0.25f * (a - d) * (a - d) + b * b);
    const float l1 = max(0.f, 0.5f * (a + d) + rt - nv);
    const float l2 = max(0.f, 0.5f * (a + d) - rt - nv);
    SmDesc o;
    o.s = l1 + l2;
    o.coh = (o.s > 1e-30f) ? (l1 - l2) / o.s : 0.f;
    if (rt > 1e-30f) { o.ux = 0.5f * (a - d) / rt; o.uy = b / rt; }
    else { o.ux = 1.f; o.uy = 0.f; }
    return o;
}

// Reference tensor vs the comparison tensor at the flow-warped position -> S.
kernel void sm_match(device const float* Jr [[buffer(0)]],
                     device const float* Jc [[buffer(1)]],
                     device const float* flow [[buffer(2)]],
                     device float* S [[buffer(3)]],
                     constant SmParams& p [[buffer(4)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.gw || gid.y >= p.gh) return;
    const uint plane = p.gh * p.gw, o = gid.y * p.gw + gid.x;
    S[o] = 1.f;
    const float ry = 2.f * float(gid.y) + 0.5f, rx = 2.f * float(gid.x) + 0.5f;
    float fdx, fdy;
    if (p.bil != 0u) {
        const float ty = ry / float(p.ts) - 0.5f, tx = rx / float(p.ts) - 0.5f;
        const int y0 = int(floor(ty)), x0 = int(floor(tx));
        const float wy = ty - float(y0), wx = tx - float(x0);
        const int ay = clamp(y0, 0, int(p.fny) - 1), by = clamp(y0 + 1, 0, int(p.fny) - 1);
        const int ax = clamp(x0, 0, int(p.fnx) - 1), bx = clamp(x0 + 1, 0, int(p.fnx) - 1);
        const uint i00 = 2u * uint(ay * int(p.fnx) + ax), i01 = 2u * uint(ay * int(p.fnx) + bx);
        const uint i10 = 2u * uint(by * int(p.fnx) + ax), i11 = 2u * uint(by * int(p.fnx) + bx);
        const float tx0 = flow[i00] + (flow[i01] - flow[i00]) * wx;
        const float tx1 = flow[i10] + (flow[i11] - flow[i10]) * wx;
        fdx = tx0 + (tx1 - tx0) * wy;
        const float ty0 = flow[i00 + 1u] + (flow[i01 + 1u] - flow[i00 + 1u]) * wx;
        const float ty1 = flow[i10 + 1u] + (flow[i11 + 1u] - flow[i10 + 1u]) * wx;
        fdy = ty0 + (ty1 - ty0) * wy;
    } else {
        const int ty = clamp(int(ry / float(p.ts)), 0, int(p.fny) - 1);
        const int tx = clamp(int(rx / float(p.ts)), 0, int(p.fnx) - 1);
        const uint t = 2u * uint(ty * int(p.fnx) + tx);
        fdx = flow[t];
        fdy = flow[t + 1u];
    }
    const float sy = float(gid.y) + 0.5f * fdy, sx = float(gid.x) + 0.5f * fdx;
    if (!(sy >= 0.f && sy <= float(p.gh - 1u) && sx >= 0.f && sx <= float(p.gw - 1u))) return;
    const int y0 = min(int(p.gh) - 2, int(sy)), x0 = min(int(p.gw) - 2, int(sx));
    const float wy = sy - float(y0), wx = sx - float(x0);
    const uint q = uint(y0) * p.gw + uint(x0);
    float c[4];
    for (uint ch = 0u; ch < 4u; ++ch) {
        device const float* P = Jc + ch * plane;
        const float top = P[q] + (P[q + 1u] - P[q]) * wx;
        const float bot = P[q + p.gw] + (P[q + p.gw + 1u] - P[q + p.gw]) * wx;
        c[ch] = top + (bot - top) * wy;
    }
    const float nvr = Jr[3u * plane + o], nvc = c[3];
    const SmDesc r = sm_describe(Jr[o], Jr[plane + o], Jr[2u * plane + o], nvr);
    const SmDesc m = sm_describe(c[0], c[1], c[2], nvc);
    const float noise_tr = nvr + nvc;
    if (!(max(r.s, m.s) > p.ksig * noise_tr)) return;
    const float ds = fabs(log((r.s + noise_tr) / (m.s + noise_tr)));
    const float cos2 = clamp(r.ux * m.ux + r.uy * m.uy, -1.f, 1.f);
    const float da = sqrt(r.coh * m.coh) * sqrt(max(0.f, 0.5f * (1.f - cos2)));
    const float e = ds * p.kts, f = da * p.kta;
    S[o] = exp(-0.5f * (e * e + f * f));
}

kernel void sm_min_h(device const float* in [[buffer(0)]],
                     device float* out [[buffer(1)]],
                     constant SmParams& p [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.gw || gid.y >= p.gh) return;
    const int r = int(p.mwin_r), W = int(p.gw), x = int(gid.x);
    device const float* row = in + gid.y * p.gw;
    float v = 1.f;
    for (int j = -r; j <= r; ++j) v = min(v, row[min(W - 1, max(0, x + j))]);
    out[gid.y * p.gw + gid.x] = v;
}

kernel void sm_min_v(device const float* in [[buffer(0)]],
                     device float* out [[buffer(1)]],
                     constant SmParams& p [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.gw || gid.y >= p.gh) return;
    const int r = int(p.mwin_r), H = int(p.gh), y = int(gid.y);
    float v = 1.f;
    for (int i = -r; i <= r; ++i) v = min(v, in[uint(min(H - 1, max(0, y + i))) * p.gw + gid.x]);
    out[gid.y * p.gw + gid.x] = v;
}


// ============================================================================
// Consensus refiner (core/cref.cpp twin): features, 3x3 dilated conv + ReLU,
// 1x1 head + logit refine. Banded: a band holds `rows` = band rows + 2 halo
// feature rows (plane-major, rows x w); the staging buffer holds image rows
// [slo, slo + srows) of ref, comp, cons and R (4 planes) so every edge-clamped
// read of the CPU twin is reproduced exactly.
struct CrefParams {
    uint w, h, rows, cin;      // image width/height; band feature rows; conv input channels
    uint dil, y0, halo, slo;   // dilation; band's first output row; halo; first staged image row
    uint srows, out_rows, vlo, vhi;   // vlo..vhi: band rows that are real image rows (per-layer replicate)
    float na, nb, nfr, _f0;    // noise alpha, beta (>= 1e-12); comparison frames in the consensus
};

inline float cref_clip(float x) { return clamp(x, -8.f, 8.f) * 0.125f; }

inline float cref_stg(device const float* s, constant CrefParams& p, uint plane, int Y, int x) {
    Y = clamp(Y, 0, int(p.h) - 1);
    x = clamp(x, 0, int(p.w) - 1);
    return s[plane * p.srows * p.w + uint(Y - int(p.slo)) * p.w + uint(x)];
}

inline float cref_hp(device const float* s, constant CrefParams& p, uint plane, int Y, int x) {
    float acc = 0.f;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j) acc += cref_stg(s, p, plane, Y + i, x + j);
    return cref_stg(s, p, plane, Y, x) - acc * (1.f / 9.f);
}

kernel void cref_feat(device const float* stg [[buffer(0)]],
                      device float* F [[buffer(1)]],
                      constant CrefParams& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.rows) return;
    const int x = int(gid.x);
    const int Y = clamp(int(p.y0) - int(p.halo) + int(gid.y), 0, int(p.h) - 1);
    const float rf = cref_stg(stg, p, 0u, Y, x), cp = cref_stg(stg, p, 1u, Y, x), cs = cref_stg(stg, p, 2u, Y, x);
    const float n = p.nfr;
    const float loo = (n >= 2.f) ? (n * cs - cp) / (n - 1.f) : rf;
    const float m = max(rf, 0.f);
    const float v = p.na * m + p.nb;
    const float isd = 1.f / sqrt(2.f * v), is1 = 1.f / sqrt(v);
    const uint plane = p.rows * p.w, o = gid.y * p.w + gid.x;
    F[o] = clamp(cref_stg(stg, p, 3u, Y, x), 0.f, 1.f);
    F[plane + o] = cref_clip((cp - rf) * isd);
    F[2u * plane + o] = cref_clip((cp - loo) * isd);
    F[3u * plane + o] = cref_clip((rf - loo) * isd);
    F[4u * plane + o] = cref_clip(cref_hp(stg, p, 0u, Y, x) * is1);
    F[5u * plane + o] = cref_clip(cref_hp(stg, p, 1u, Y, x) * is1);
    // 6, 7: flow disagreement and HF variance loss, computed on the host
    // (cref_aux_rows) for the staged rows.
    F[6u * plane + o] = cref_stg(stg, p, 4u, Y, x);
    F[7u * plane + o] = cref_stg(stg, p, 5u, Y, x);
}

// One 3x3 dilated conv (cin -> 8) + ReLU over the band; weights [8][cin][3][3].
kernel void cref_conv(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant float* Wt [[buffer(2)]],
                      constant float* Bt [[buffer(3)]],
                      constant CrefParams& p [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.rows) return;
    const uint plane = p.rows * p.w;
    float acc[8];
    for (uint co = 0u; co < 8u; ++co) acc[co] = Bt[co];
    const int d = int(p.dil);
    for (int ky = 0; ky < 3; ++ky) {
        const int yy = clamp(int(gid.y) + (ky - 1) * d, int(p.vlo), int(p.vhi));
        for (int kx = 0; kx < 3; ++kx) {
            const int xx = clamp(int(gid.x) + (kx - 1) * d, 0, int(p.w) - 1);
            const uint q = uint(yy) * p.w + uint(xx);
            for (uint ci = 0u; ci < p.cin; ++ci) {
                const float v = in[ci * plane + q];
                const uint wi = ci * 9u + uint(ky * 3 + kx);
                for (uint co = 0u; co < 8u; ++co) acc[co] += Wt[co * p.cin * 9u + wi] * v;
            }
        }
    }
    const uint o = gid.y * p.w + gid.x;
    for (uint co = 0u; co < 8u; ++co) out[co * plane + o] = max(0.f, acc[co]);
}

// 1x1 head on the last activations + logit refine of R, for the band's output rows.
kernel void cref_head(device const float* act [[buffer(0)]],
                      device const float* F [[buffer(1)]],
                      device float* Rout [[buffer(2)]],
                      constant float* WO [[buffer(3)]],
                      constant CrefParams& p [[buffer(4)]],
                      constant float& bo [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.out_rows) return;
    const uint plane = p.rows * p.w, q = (gid.y + p.halo) * p.w + gid.x;
    float d = bo;
    for (uint c = 0u; c < 8u; ++c) d += WO[c] * act[c * plane + q];
    const float r0 = clamp(F[q], 0.02f, 0.98f);
    const float z = log(r0 / (1.f - r0)) + d;
    Rout[gid.y * p.w + gid.x] = 1.f / (1.f + exp(-z));
}
