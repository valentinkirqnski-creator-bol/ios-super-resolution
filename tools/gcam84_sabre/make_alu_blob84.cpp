// make_alu_blob84 - builds the inflated ALU blob of core/gcam84/sabre (sb84_gpu_model.h layout) from the reference's
// measured GPU tables (C:/Users/valen/gcam84_repro/sabre/gpu_tables, md5-identical to GCam 6.3's) and PROVES that the
// port's GPU-model functions equal the reference's gpu.h model (read-only include of the reference's src/):
//   * every table entry deviates from the correctly rounded value by 0 / +-1 ulp (stored as 2 bits);
//   * exp2 (negative x, the only deviations 8.4's model has): none below binade 102 or in 103, binades >= 127 follow
//     the fractional-part rule (checked by the exhaustive loop);
//   * exhaustive over all 2^32 float bit patterns: sb84_exp2_dr == (float)exp2((double)x), sb84_g_exp2 == gpu::g_exp2,
//     sb84_g_sqrt == gpu::g_sqrt (x >= 0, NaN), sb84_g_rsq == gpu::g_rsq (x > 0), sb84_g_rcp == gpu::g_rcp,
//     sb84_f2h (both roundings) == gpu::f2h, sb84_to_unorm8/10 == gpu::to_unorm8/10 (non-NaN);
//   * the accumulate rule == the reference's double expression for every accumulator code and every non-negative /
//     +inf / NaN fp16 source;
//   * randomised: texture coordinates (fixcoord, nearest), fp16 / unorm8 / unorm10 / fp32-LUT bilinear and gather
//     against gpu::sample_linear / gather / sample_nearest;
//   * the float constants of sb84_passes.h, the filter tables intact in the blob.
// Reachability (what the 8.4 kernels can call, sb84_passes.h): sqrt (guide), rsqrt (guide eigenvectors), rcp (every
// division: bicubic weights, guide, rejection, accumulate, normalise), exp2 of x <= 0 (rejection: min(-dist, 0)) and of
// any sign (merge kernel weights; the reference model has deviations only for x < 0), unorm8 / unorm10 filtering,
// u8 -> float. Pages of the 2-bit tables that are identical are stored once (page index), the file is zlib-packed by
// pack_alu84.py.
// usage: make_alu_blob84 <gpu_tables dir> <out.raw> [--no-exhaustive]
//        make_alu_blob84 --check <sabre84_alu.bin> <gpu_tables dir>   (the packed file through the app's loader ==
//                                                                       a fresh build, byte for byte)
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpu.h"   // reference (C:/Users/valen/gcam84_repro/sabre/src), read-only
#include "npy.h"
#include "../../core/gcam84/sabre/gpu/sb84_passes.h"
#include "../../core/gcam84/sabre/sabre84_alu.h"

namespace gpu {
Settings S;
AluTables ALU;
}

namespace {
bool load_f32(const std::string &p, std::vector<float> &v) {
    Npy a;
    if (!npy_load(p, a) || a.dtype != "<f4") return false;
    v.assign(a.as<float>(), a.as<float>() + a.count());
    return true;
}
bool get_bit(const std::vector<uint8_t> &b, size_t i) { return (b[i >> 3] >> (i & 7)) & 1; }
void set_bit(std::vector<uint8_t> &b, size_t i) { b[i >> 3] |= (uint8_t)(1u << (i & 7)); }

bool load_reference_tables(const std::string &d) {
    auto &A = gpu::ALU;
    if (!load_f32(d + "/sqrt_0p5_2.npy", A.sqrt_t) || !load_f32(d + "/rcp_1_2.npy", A.rcp_t) || !load_f32(d + "/rsq_0p5_2.npy", A.rsq_t) ||
        !load_f32(d + "/unorm8_filter_f32.npy", A.unorm8_filt) || !load_f32(d + "/unorm10_filter_f32.npy", A.unorm10_filt))
        return false;
    Npy a, b;
    if (!npy_load(d + "/exp2_neg_diff.npy", a) || !npy_load(d + "/exp2_neg_up.npy", b)) return false;
    A.exp_diff.assign(a.as<uint8_t>(), a.as<uint8_t>() + a.count());
    A.exp_up.assign(b.as<uint8_t>(), b.as<uint8_t>() + b.count());
    A.exp_ok = true;
    A.ok = true;
    return A.unorm8_filt.size() == 65281 && A.unorm10_filt.size() == 130945 && A.rcp_t.size() == (1u << 23) &&
           A.sqrt_t.size() == (1u << 24) && A.rsq_t.size() == (1u << 24) && A.exp_diff.size() == 46u * 1048576u;
}

// the reference's accumulate expression (sabre84.cpp)
uint8_t ref_accum(uint8_t a, uint16_t h) {
    const double sum = ((double)a / 255.0 + (double)gpu::h2f(h)) * 255.0;
    return (uint8_t)std::min(255.0, std::nearbyint(sum));
}

// builds the inflated blob (sb84_gpu_model.h layout); returns false on a table entry outside the model
bool build_blob(std::vector<uint8_t> &blob, std::string &log) {
    auto &A = gpu::ALU;
    int bad = 0;
    char line[256];
    // ---- virtual bitmap space
    const size_t VSIZE_FIXED = SB84_V_EXP_UP;
    std::vector<uint8_t> V(VSIZE_FIXED, 0);
    auto dev_store = [&](uint32_t cr_bits, float tab, uint32_t diff_off, uint32_t up_off, uint32_t idx, const char *what) {
        const int64_t dv = (int64_t)gpu::fbits(tab) - (int64_t)cr_bits;
        if (dv < -1 || dv > 1) { if (bad++ < 10) std::fprintf(stderr, "%s idx %u deviation %lld\n", what, idx, (long long)dv); return; }
        if (dv != 0) V[diff_off + (idx >> 3)] |= (uint8_t)(1u << (idx & 7));
        if (dv > 0) V[up_off + (idx >> 3)] |= (uint8_t)(1u << (idx & 7));
    };
    for (uint32_t m = 0; m < (1u << 23); ++m) dev_store(sb84_cr_rcp_mant(m), A.rcp_t[m], SB84_V_RCP_DIFF, SB84_V_RCP_UP, m, "rcp");
    for (uint32_t i = 0; i < (1u << 24); ++i) dev_store(sb84_cr_sqrt_tab(i), A.sqrt_t[i], SB84_V_SQRT_DIFF, SB84_V_SQRT_UP, i, "sqrt");
    for (uint32_t i = 0; i < (1u << 24); ++i) dev_store(sb84_cr_rsq_tab(i), A.rsq_t[i], SB84_V_RSQ_DIFF, SB84_V_RSQ_UP, i, "rsq");
    auto ref_dev = [&](uint32_t e, uint32_t m) -> int {
        const size_t idx = ((size_t)(e - 87) << 23) | m;
        if (!get_bit(A.exp_diff, idx)) return 0;
        return get_bit(A.exp_up, idx) ? 1 : -1;
    };
    for (uint32_t e = 87; e < (uint32_t)SB84_EXP_E0; ++e)
        for (uint32_t m = 0; m < (1u << 23); ++m)
            if (ref_dev(e, m)) { if (bad++ < 10) std::fprintf(stderr, "exp2 deviation below binade 102: e %u m %u\n", e, m); }
    int expup[SB84_EXP_NB];
    int slots = 0;
    for (int bi = 0; bi < SB84_EXP_NB; ++bi) {
        const uint32_t e = SB84_EXP_E0 + bi;
        bool any_up = false;
        for (uint32_t m = 0; m < (1u << 23); ++m) any_up |= ref_dev(e, m) > 0;
        expup[bi] = any_up ? slots++ : -1;
    }
    V.resize(VSIZE_FIXED + (size_t)slots * 1048576u, 0);
    for (int bi = 0; bi < SB84_EXP_NB; ++bi)
        for (uint32_t m = 0; m < (1u << 23); ++m) {
            const int dv = ref_dev(SB84_EXP_E0 + bi, m);
            if (dv) V[SB84_V_EXP_DIFF + (size_t)bi * 1048576u + (m >> 3)] |= (uint8_t)(1u << (m & 7));
            if (dv > 0) V[SB84_V_EXP_UP + (size_t)expup[bi] * 1048576u + (m >> 3)] |= (uint8_t)(1u << (m & 7));
        }
    // ---- page dedup
    const size_t P = (size_t)1 << SB84_PAGE_SHIFT, npages = V.size() / P;
    std::unordered_map<std::string, uint32_t> seen;
    std::vector<uint32_t> index(npages);
    std::vector<uint8_t> data;
    for (size_t p = 0; p < npages; ++p) {
        const std::string key((const char *)&V[p * P], P);
        auto it = seen.find(key);
        if (it == seen.end()) {
            const uint32_t id = (uint32_t)(data.size() / P);
            seen.emplace(key, id);
            data.insert(data.end(), V.begin() + (long)(p * P), V.begin() + (long)((p + 1) * P));
            index[p] = id;
        } else {
            index[p] = it->second;
        }
    }
    // ---- layout
    auto al16 = [](size_t x) { return (x + 15) & ~(size_t)15; };
    const size_t o_idx = 256, o_data = al16(o_idx + npages * 4), o_u8 = al16(o_data + data.size());
    const size_t o_u10 = al16(o_u8 + 65281 * 4), o_u8f = al16(o_u10 + 130945 * 4), o_tie = al16(o_u8f + 256 * 4);
    const size_t total = al16(o_tie + 256);
    blob.assign(total, 0);
    int32_t *h = (int32_t *)blob.data();
    h[0] = (int32_t)SB84_ALU_MAGIC0;
    h[1] = (int32_t)SB84_ALU_MAGIC1;
    h[2] = SB84_ALU_VERSION;
    h[SB84_H_TOTAL] = (int32_t)total;
    h[SB84_H_PAGE_IDX] = (int32_t)o_idx;
    h[SB84_H_PAGE_DATA] = (int32_t)o_data;
    h[SB84_H_NPAGES] = (int32_t)npages;
    h[SB84_H_UNORM8] = (int32_t)o_u8;
    h[SB84_H_UNORM10] = (int32_t)o_u10;
    h[SB84_H_U8TOF] = (int32_t)o_u8f;
    h[SB84_H_ACCTIE] = (int32_t)o_tie;
    for (int bi = 0; bi < SB84_EXP_NB; ++bi) h[SB84_H_EXPUP + bi] = expup[bi];
    std::memcpy(&blob[o_idx], index.data(), npages * 4);
    std::memcpy(&blob[o_data], data.data(), data.size());
    std::memcpy(&blob[o_u8], A.unorm8_filt.data(), 65281 * 4);
    std::memcpy(&blob[o_u10], A.unorm10_filt.data(), 130945 * 4);
    for (int i = 0; i < 256; ++i) { const float v = (float)i / 255.0f; std::memcpy(&blob[o_u8f + 4 * (size_t)i], &v, 4); }
    for (int a = 0; a < 256; ++a) blob[o_tie + (size_t)a] = ref_accum((uint8_t)a, 0x3800);
    // the virtual bitmap through the page index == the bitmap (every bit)
    for (size_t p = 0; p < npages; ++p)
        if (std::memcmp(&blob[o_data + (size_t)index[p] * P], &V[p * P], P) != 0) { std::fprintf(stderr, "page %zu wrong\n", p); ++bad; }
    std::snprintf(line, sizeof line,
                  "virtual bitmaps %.2f MB (%zu pages of %zu B), %zu distinct pages (%.2f MB) + index %.2f MB; exp2 up slots %d; "
                  "inflated blob %zu bytes (%.2f MB)\n",
                  V.size() / 1048576.0, npages, P, data.size() / P, data.size() / 1048576.0, npages * 4 / 1048576.0, slots, total,
                  total / 1048576.0);
    log += line;
    if (std::memcmp(&blob[o_u8], A.unorm8_filt.data(), 65281 * 4) || std::memcmp(&blob[o_u10], A.unorm10_filt.data(), 130945 * 4)) {
        std::fprintf(stderr, "filter tables overwritten\n");
        ++bad;
    }
    return bad == 0;
}

bool same(float a, float c) { return (a != a && c != c) || gpu::fbits(a) == gpu::fbits(c); }

int prove(const std::vector<uint8_t> &blob, bool exhaustive) {
    const uint8_t *alu = blob.data();
    int fail = 0;
    // ---- constants
    {
        struct { float a, b; const char *n; } ks[] = {
            {SB84_K_1_9, 1.0f / 9.0f, "1/9"}, {SB84_K_1_18, 1.0f / 18.0f, "1/18"}, {SB84_K_1_3, 1.0f / 3.0f, "1/3"},
            {SB84_K_1_6, 1.0f / 6.0f, "1/6"}, {SB84_K_1EM4, 0.0001f, "1e-4"}, {SB84_K_1EM6, 1.0e-6f, "1e-6"},
            {SB84_K_5EM5, 0.00005f, "5e-5"}, {SB84_K_1EM7, 0.0000001f, "1e-7"}};
        for (auto &k : ks)
            if (gpu::fbits(k.a) != gpu::fbits(k.b)) { std::printf("constant %s differs\n", k.n); fail = 1; }
        std::printf("constants: %s\n", fail ? "DIFFERENT" : "identical");
    }
    // ---- accumulate rule: every accumulator code x every fp16 source the pass can produce (>= 0, +inf, NaN)
    {
        long long mism = 0, n = 0;
        for (int a = 0; a < 256; ++a)
            for (uint32_t hb = 0; hb < 0x10000u; ++hb) {
                const bool neg = (hb & 0x8000u) != 0, nan = ((hb >> 10) & 31) == 31 && (hb & 1023);
                if (neg && !nan && (hb & 0x7fffu)) continue;   // negative sources: impossible (weight_scale > 0)
                ++n;
                if (sb84_accum_rule(alu, (uint32_t)a, hb) != ref_accum((uint8_t)a, (uint16_t)hb)) {
                    if (mism++ < 5) std::printf("accum a %d h %04x: %u vs %u\n", a, hb, sb84_accum_rule(alu, (uint32_t)a, hb), ref_accum((uint8_t)a, (uint16_t)hb));
                }
            }
        std::printf("accumulate rule: %lld (a, h) pairs, %lld mismatches\n", n, mism);
        fail |= mism != 0;
    }
    // ---- randomised texture rules
    {
        std::mt19937_64 rng(84);
        std::uniform_real_distribution<float> U(-0.3f, 1.3f);
        long long mfix = 0, mnear = 0, mh4 = 0, mu8 = 0, mu10 = 0, mlut = 0, mg = 0, nl = 0;
        const int sizes[] = {1, 2, 10, 37, 504, 1008, 1512, 2016, 3024, 4032, 6048, 8064};
        for (int it = 0; it < 4000000; ++it) {
            const int n = sizes[it % 12];
            float u = U(rng);
            if (it & 1) {   // near a texel boundary: u = (i + 0.5 + k / 256) / n, perturbed by a few ulps
                const int i = (int)(rng() % (uint64_t)(n + 2)) - 1, k = (int)(rng() % 257);
                u = (float)(((double)i + 0.5 + k / 256.0) / n);
                const int d = (int)(rng() % 9) - 4;
                if (u != 0.0f) u = gpu::bitsf(gpu::fbits(u) + (uint32_t)d);   // (not across zero: NaN bit patterns)
            }
            if (!(u == u)) continue;
            int i0;
            float fr;
            gpu::fixcoord(u, n, i0, fr);
            const Sb84Fix f = sb84_fixcoord(u, n);
            if (f.i0 != i0 || (float)f.k / 256.0f != fr) mfix++;
            const int rn = std::min(std::max((int)std::floor(u * (float)n), 0), n - 1);
            if (sb84_nearest_index(u, n) != rn) mnear++;
        }
        // textures
        const int TW = 37, TH = 23;
        gpu::Tex t4; t4.init(TW, TH, 4); t4.f16 = 1;
        std::vector<uint16_t> h4((size_t)TW * TH * 4);
        gpu::Tex t8; t8.init(TW, TH, 1); t8.unorm = 255;
        std::vector<uint8_t> c8((size_t)TW * TH);
        gpu::Tex t10; t10.init(TW, TH, 3); t10.unorm = 1023;
        std::vector<uint32_t> c10((size_t)TW * TH);
        gpu::Tex lut; lut.init(10, 2, 4);
        std::vector<float> lv(80);
        for (int round = 0; round < 200; ++round) {
            for (size_t i = 0; i < h4.size(); ++i) {
                uint16_t b = (uint16_t)(rng() & 0xffff);
                if (((b >> 10) & 31) == 31) b &= 0xbfff;   // finite
                if (round % 4 == 0) b &= 0x7fff;           // positive textures (guide colours) as well
                h4[i] = b;
                t4.v[i] = gpu::h2f(b);
            }
            for (size_t i = 0; i < c8.size(); ++i) { c8[i] = (uint8_t)(rng() & 255); t8.v[i] = (float)c8[i] / 255.0f; }
            for (size_t i = 0; i < c10.size(); ++i) {
                uint32_t c = 0;
                for (int ch = 0; ch < 3; ++ch) {
                    const uint32_t q = (uint32_t)(rng() % 1024);
                    c |= q << (10 * ch);
                    t10.v[i * 3 + ch] = (float)q / 1023.0f;
                }
                c10[i] = c;
            }
            // a smooth positive LUT like the noise LUT (sqrt-domain variances), as each 4-channel row
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 4; ++c) {
                    const float a = std::ldexp((float)(rng() % 1000 + 1), -(int)(rng() % 12) - 14), b = a * (float)(rng() % 100) / 37.0f;
                    for (int x = 0; x < 10; ++x) { const float v = c == 3 ? 0.0f : a + b * (float)x / 9.0f; lv[(size_t)(r * 10 + x) * 4 + c] = v; lut.v[(size_t)(r * 10 + x) * 4 + c] = v; }
                }
            for (int it = 0; it < 20000; ++it) {
                const float u = U(rng), v = U(rng);
                float r4[4], o4[4];
                gpu::sample_linear(t4, u, v, r4);
                sb84_sample_h4(h4.data(), TW, TH, u, v, o4);
                for (int c = 0; c < 4; ++c) mh4 += !same(r4[c], o4[c]);
                gpu::sample_linear(t8, u, v, r4);
                mu8 += !same(r4[0], sb84_sample_u8(alu, c8.data(), TW, TH, u, v));
                gpu::sample_linear(t10, u, v, r4);
                sb84_sample_cov(alu, c10.data(), TW, TH, u, v, o4);
                for (int c = 0; c < 3; ++c) mu10 += !same(r4[c], o4[c]);
                gpu::gather(t8, u, v, r4);
                sb84_gather_u8(alu, c8.data(), TW, TH, u, v, o4);
                for (int c = 0; c < 4; ++c) mg += !same(r4[c], o4[c]);
                // LUT: the passes' rows (v = 0.25 / 0.75) and random rows
                const float lvv = (it % 3 == 0) ? 0.25f : (it % 3 == 1 ? 0.75f : v);
                const float lu = (it % 7 == 0) ? (float)(rng() % 10) / 9.0f * 0.9f + 0.05f : u;
                gpu::sample_linear(lut, lu, lvv, r4);
                sb84_sample_lut(lv.data(), lu, lvv, o4);
                for (int c = 0; c < 4; ++c) mlut += !same(r4[c], o4[c]);
                nl += 4;
            }
        }
        std::printf("randomised: fixcoord %lld, nearest %lld, fp16 bilinear %lld, unorm8 %lld, unorm10 %lld, gather %lld, "
                    "fp32 LUT %lld of %lld mismatches\n", mfix, mnear, mh4, mu8, mu10, mg, mlut, nl);
        fail |= (mfix | mnear | mh4 | mu8 | mu10 | mg | mlut) != 0;
    }
    if (!exhaustive) return fail;
    // ---- exhaustive over all 2^32 floats
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    const char *names[9] = {"exp2_dr", "g_exp2", "g_sqrt", "g_rsq", "g_rcp", "f2h_rtz", "f2h_rne", "unorm8", "unorm10"};
    std::atomic<unsigned long long> mism[9];
    for (auto &m : mism) m = 0;
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            unsigned long long mm[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (uint64_t b = t; b < (1ull << 32); b += nt) {
                const float x = gpu::bitsf((uint32_t)b);
                const float r0 = (float)std::exp2((double)x);
                if (!same(sb84_exp2_dr(x), r0)) mm[0]++;
                if (!same(sb84_g_exp2(alu, x), gpu::g_exp2(x))) mm[1]++;
                if (x >= 0.0f || x != x) {
                    if (!same(sb84_g_sqrt(alu, x), gpu::g_sqrt(x))) mm[2]++;
                    if (x > 0.0f && !same(sb84_g_rsq(alu, x), gpu::g_rsq(x))) mm[3]++;
                }
                if (!same(sb84_g_rcp(alu, x), gpu::g_rcp(x))) mm[4]++;
                if (sb84_f2h(x, true) != gpu::f2h(x, true)) mm[5]++;
                if (sb84_f2h(x, false) != gpu::f2h(x, false)) mm[6]++;
                if (x == x) {
                    if (sb84_to_unorm8(x) != gpu::to_unorm8(x)) mm[7]++;
                    if (sb84_to_unorm10(x) != gpu::to_unorm10(x)) mm[8]++;
                }
            }
            for (int i = 0; i < 9; ++i) mism[i] += mm[i];
        });
    for (auto &x : th) x.join();
    for (int i = 0; i < 9; ++i) {
        std::printf("exhaustive %-8s mismatches: %llu\n", names[i], (unsigned long long)mism[i]);
        fail |= mism[i] != 0;
    }
    return fail;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc >= 4 && std::string(argv[1]) == "--check") {
        if (!load_reference_tables(argv[3])) { std::fprintf(stderr, "cannot read tables in %s\n", argv[3]); return 1; }
        std::vector<uint8_t> want;
        std::string log;
        if (!build_blob(want, log)) return 1;
        sabre84::AluBlob84 b;
        std::string why;
        if (!b.open(argv[2], &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
        std::vector<uint8_t> got(b.raw_bytes());
        if (!b.inflate_into(got.data(), got.size(), &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
        const bool eq = got == want;
        std::printf("%s: file %zu bytes, inflated %zu bytes through the app's loader: %s a fresh build\n", argv[2], b.file_bytes(),
                    got.size(), eq ? "IDENTICAL to" : "DIFFERENT from");
        return eq ? 0 : 1;
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: make_alu_blob84 <gpu_tables> <out.raw> [--no-exhaustive]\n       make_alu_blob84 --check <sabre84_alu.bin> <gpu_tables>\n");
        return 2;
    }
    const bool exhaustive = !(argc > 3 && std::string(argv[3]) == "--no-exhaustive");
    if (!load_reference_tables(argv[1])) { std::fprintf(stderr, "cannot read tables in %s\n", argv[1]); return 1; }
    std::vector<uint8_t> blob;
    std::string log;
    if (!build_blob(blob, log)) { std::fprintf(stderr, "table entries outside the model\n"); return 1; }
    std::printf("%s", log.c_str());
    FILE *f = std::fopen(argv[2], "wb");
    if (!f || std::fwrite(blob.data(), 1, blob.size(), f) != blob.size()) { std::fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    std::fclose(f);
    std::printf("wrote %s (%zu bytes)\n", argv[2], blob.size());
    const int fail = prove(blob, exhaustive);
    std::printf("%s\n", fail ? "PROOF FAILED" : "all proofs passed");
    return fail;
}
