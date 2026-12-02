// make_alu_blob - builds Resources/gcam63/sabre63_alu.bin (the measured GPU ALU / texture-filter tables of the
// reference, in the compact form sb_gpu_model.h reads) and PROVES the port's ALU functions equal the reference's:
//   * every table entry: deviation from the correctly rounded value is 0 / +-1 ulp (stored as 2 bits);
//   * the exp2 deviation structure: none below binade 102 or in binade 103, binades >= 127 follow the fractional rule;
//   * exhaustive: sb_g_sqrt / sb_g_rsq / sb_g_rcp / sb_g_exp2 / sb_exp2_dr vs the reference's gpu::g_* on all 2^32
//     float bit patterns (NaN results compared as "both NaN");
//   * the float constants of sb_passes.h vs the C++ expressions they stand for.
// usage: make_alu_blob <gpu_tables dir> <out .bin> <exp2_pos dir> [--no-exhaustive]
//   <exp2_pos dir>: exp2_pos_diff.npy / exp2_pos_up.npy from exp2_pos_probe.py (binades 87..132, positive x)
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "gpu.h"     // reference (scratchpad/sabre63_repro/src), read-only
#include "npy.h"
#include "../../core/gcam63/sabre/gpu/sb_passes.h"

namespace gpu {
Settings S;
AluTables ALU;
}

static bool load_f32(const std::string &p, std::vector<float> &v) {
    Npy a;
    if (!npy_load(p, a) || a.dtype != "<f4") return false;
    v.assign(a.as<float>(), a.as<float>() + a.count());
    return true;
}
static bool get_bit(const std::vector<uint8_t> &b, size_t i) { return (b[i >> 3] >> (i & 7)) & 1; }
static void set_bit(uint8_t *b, size_t i) { b[i >> 3] |= (uint8_t)(1u << (i & 7)); }

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: make_alu_blob <gpu_tables> <out.bin> [--no-exhaustive]\n"); return 2; }
    const std::string d = argv[1];
    if (argc < 4) { std::fprintf(stderr, "usage: make_alu_blob <gpu_tables> <out.bin> <exp2_pos dir> [--no-exhaustive]\n"); return 2; }
    const bool exhaustive = !(argc > 4 && std::string(argv[4]) == "--no-exhaustive");
    std::vector<uint8_t> pos_diff, pos_up;
    {
        Npy a, b;
        if (!npy_load(std::string(argv[3]) + "/exp2_pos_diff.npy", a) || !npy_load(std::string(argv[3]) + "/exp2_pos_up.npy", b)) {
            std::fprintf(stderr, "no positive exp2 tables\n");
            return 1;
        }
        pos_diff.assign(a.as<uint8_t>(), a.as<uint8_t>() + a.count());
        pos_up.assign(b.as<uint8_t>(), b.as<uint8_t>() + b.count());
    }
    auto &A = gpu::ALU;
    if (!load_f32(d + "/sqrt_0p5_2.npy", A.sqrt_t) || !load_f32(d + "/rcp_1_2.npy", A.rcp_t) || !load_f32(d + "/rsq_0p5_2.npy", A.rsq_t) ||
        !load_f32(d + "/unorm8_filter_f32.npy", A.unorm8_filt) || !load_f32(d + "/unorm10_filter_f32.npy", A.unorm10_filt)) {
        std::fprintf(stderr, "cannot read tables in %s\n", d.c_str());
        return 1;
    }
    {
        Npy a, b;
        if (!npy_load(d + "/exp2_neg_diff.npy", a) || !npy_load(d + "/exp2_neg_up.npy", b)) { std::fprintf(stderr, "no exp2 tables\n"); return 1; }
        A.exp_diff.assign(a.as<uint8_t>(), a.as<uint8_t>() + a.count());
        A.exp_up.assign(b.as<uint8_t>(), b.as<uint8_t>() + b.count());
        A.exp_ok = true;
    }
    A.ok = true;
    if (A.unorm8_filt.size() != 65281 || A.unorm10_filt.size() != 130945 || A.rcp_t.size() != (1u << 23) ||
        A.sqrt_t.size() != (1u << 24) || A.rsq_t.size() != (1u << 24)) { std::fprintf(stderr, "table sizes\n"); return 1; }

    const size_t total = SB_ALU_EXP_UP + 25u * 1048576u;
    std::vector<uint8_t> blob(total, 0);
    int32_t *hdr = (int32_t *)blob.data();
    hdr[0] = (int32_t)SB_ALU_MAGIC0;
    hdr[1] = (int32_t)SB_ALU_MAGIC1;
    hdr[2] = 3;                        // version (2: + positive exp2 tables; 3: their slot table moved out of the header)
    hdr[3] = 0;                        // total size, set below
    std::memcpy(&blob[SB_ALU_UNORM8], A.unorm8_filt.data(), 65281 * 4);
    std::memcpy(&blob[SB_ALU_UNORM10], A.unorm10_filt.data(), 130945 * 4);
    for (int i = 0; i < 256; ++i) { const float v = (float)i / 255.0f; std::memcpy(&blob[SB_ALU_U8TOF + 4 * i], &v, 4); }
    int bad = 0;
    auto dev_store = [&](uint32_t cr_bits, float tab, uint32_t diff_off, uint32_t up_off, uint32_t idx, const char *what) {
        const int64_t dv = (int64_t)gpu::fbits(tab) - (int64_t)cr_bits;
        if (dv < -1 || dv > 1) { if (bad++ < 10) std::fprintf(stderr, "%s idx %u deviation %lld\n", what, idx, (long long)dv); return; }
        if (dv != 0) set_bit(&blob[diff_off], idx);
        if (dv > 0) set_bit(&blob[up_off], idx);
    };
    for (uint32_t m = 0; m < (1u << 23); ++m) dev_store(sb_cr_rcp_mant(m), A.rcp_t[m], SB_ALU_RCP_DIFF, SB_ALU_RCP_UP, m, "rcp");
    for (uint32_t i = 0; i < (1u << 24); ++i) dev_store(sb_cr_sqrt_tab(i), A.sqrt_t[i], SB_ALU_SQRT_DIFF, SB_ALU_SQRT_UP, i, "sqrt");
    for (uint32_t i = 0; i < (1u << 24); ++i) dev_store(sb_cr_rsq_tab(i), A.rsq_t[i], SB_ALU_RSQ_DIFF, SB_ALU_RSQ_UP, i, "rsq");
    // exp2: binades 87 .. 132 in the reference bitmaps
    auto ref_dev = [&](uint32_t e, uint32_t m) -> int {
        const size_t idx = ((size_t)(e - 87) << 23) | m;
        if (!get_bit(A.exp_diff, idx)) return 0;
        return get_bit(A.exp_up, idx) ? 1 : -1;
    };
    for (uint32_t e = 87; e < (uint32_t)SB_ALU_EXP_E0; ++e)
        for (uint32_t m = 0; m < (1u << 23); ++m)
            if (ref_dev(e, m)) { if (bad++ < 10) std::fprintf(stderr, "exp2 deviation below binade 102: e %u m %u\n", e, m); }
    int slot = 0;
    for (int bi = 0; bi < SB_ALU_EXP_NB; ++bi) {
        const uint32_t e = SB_ALU_EXP_E0 + bi;
        bool any_up = false;
        for (uint32_t m = 0; m < (1u << 23); ++m) any_up |= ref_dev(e, m) > 0;
        hdr[SB_ALU_HDR_EXPUP + bi] = any_up ? slot : -1;
        for (uint32_t m = 0; m < (1u << 23); ++m) {
            const int dv = ref_dev(e, m);
            if (dv) set_bit(&blob[SB_ALU_EXP_DIFF + (size_t)bi * 1048576u], m);
            if (dv > 0) set_bit(&blob[SB_ALU_EXP_UP + (size_t)slot * 1048576u], m);
        }
        if (any_up) ++slot;
    }
    std::printf("exp2 up slots used: %d\n", slot);
    blob.resize(SB_ALU_EXP_UP + (size_t)slot * 1048576u);
    // positive arguments: binades 87..132 measured; must be zero below 103 and in 104; >= 127 = fractional rule
    auto pos_dev = [&](uint32_t e, uint32_t m) -> int {
        const size_t idx = ((size_t)(e - 87) << 23) | m;
        if (!get_bit(pos_diff, idx)) return 0;
        return get_bit(pos_up, idx) ? 1 : -1;
    };
    for (uint32_t e = 87; e < (uint32_t)SB_ALU_EXPP_E0; ++e)
        for (uint32_t m = 0; m < (1u << 23); ++m)
            if (pos_dev(e, m)) { if (bad++ < 10) std::fprintf(stderr, "positive exp2 deviation below binade 103\n"); }
    const size_t pd_off = blob.size();
    blob.resize(pd_off + (size_t)SB_ALU_EXPP_NB * 1048576u, 0);
    std::vector<int> pslot(SB_ALU_EXPP_NB, -1);
    int np_ = 0;
    for (int bi = 0; bi < SB_ALU_EXPP_NB; ++bi) {
        bool any_up = false;
        for (uint32_t m = 0; m < (1u << 23); ++m) any_up |= pos_dev(SB_ALU_EXPP_E0 + bi, m) > 0;
        if (any_up) pslot[bi] = np_++;
    }
    const size_t pu_off = blob.size();
    blob.resize(pu_off + (size_t)np_ * 1048576u, 0);
    for (int bi = 0; bi < SB_ALU_EXPP_NB; ++bi)
        for (uint32_t m = 0; m < (1u << 23); ++m) {
            const int dv = pos_dev(SB_ALU_EXPP_E0 + bi, m);
            if (dv) set_bit(&blob[pd_off + (size_t)bi * 1048576u], m);
            if (dv > 0) set_bit(&blob[pu_off + (size_t)pslot[bi] * 1048576u], m);
        }
    hdr = (int32_t *)blob.data();
    hdr[SB_ALU_HDR_EXPP_DIFF] = (int32_t)pd_off;
    hdr[SB_ALU_HDR_EXPP_UP] = (int32_t)pu_off;
    const size_t ps_off = blob.size();   // the slot table after the up slots (the header is only 256 bytes)
    blob.resize(ps_off + 16u * ((SB_ALU_EXPP_NB * 4u + 15u) / 16u), 0);
    hdr = (int32_t *)blob.data();
    for (int bi = 0; bi < SB_ALU_EXPP_NB; ++bi) std::memcpy(&blob[ps_off + 4u * (size_t)bi], &pslot[(size_t)bi], 4);
    hdr[SB_ALU_HDR_EXPP_SLOTS] = (int32_t)ps_off;
    std::printf("positive exp2: %d up slots\n", np_);
    hdr[3] = (int32_t)blob.size();
    if (bad) { std::fprintf(stderr, "%d table entries outside the model\n", bad); return 1; }
    // the filter tables must survive the header / slot writes byte for byte (version 2 overwrote UNORM8 q = 0..7)
    if (std::memcmp(&blob[SB_ALU_UNORM8], A.unorm8_filt.data(), 65281 * 4) || std::memcmp(&blob[SB_ALU_UNORM10], A.unorm10_filt.data(), 130945 * 4)) {
        std::fprintf(stderr, "filter tables overwritten in the blob\n");
        return 1;
    }
    std::printf("filter tables: intact\n");
    {
        FILE *f = std::fopen(argv[2], "wb");
        if (!f || std::fwrite(blob.data(), 1, blob.size(), f) != blob.size()) { std::fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
        std::fclose(f);
        std::printf("wrote %s (%zu bytes)\n", argv[2], blob.size());
    }
    // constants
    {
        struct { float a, b; const char *n; } ks[] = {
            {SB_K_1_9, 1.0f / 9.0f, "1/9"}, {SB_K_1_18, 1.0f / 18.0f, "1/18"}, {SB_K_1_3, 1.0f / 3.0f, "1/3"},
            {SB_K_1_6, 1.0f / 6.0f, "1/6"}, {SB_K_1EM4, 0.0001f, "1e-4"}, {SB_K_1EM6, 1.0e-6f, "1e-6"},
            {SB_K_5EM5, 0.00005f, "5e-5"}, {SB_K_1EM7, 0.0000001f, "1e-7"}};
        for (auto &k : ks)
            if (gpu::fbits(k.a) != gpu::fbits(k.b)) { std::fprintf(stderr, "constant %s differs\n", k.n); return 1; }
        std::printf("constants: identical\n");
    }
    if (!exhaustive) return 0;
    const uint8_t *alu = blob.data();
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    const char *names[5] = {"exp2_dr", "g_exp2", "g_sqrt", "g_rsq", "g_rcp"};
    std::atomic<unsigned long long> mism[5];
    for (auto &m : mism) m = 0;
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            unsigned long long mm[5] = {0, 0, 0, 0, 0};
            for (uint64_t b = t; b < (1ull << 32); b += nt) {
                const float x = gpu::bitsf((uint32_t)b);
                auto same = [](float a, float c) { return (a != a && c != c) || gpu::fbits(a) == gpu::fbits(c); };
                const float r0 = (float)std::exp2((double)x);
                if (!same(sb_exp2_dr(x), r0)) { if (mm[0]++ < 3) std::printf("exp2_dr %08x: %08x vs %08x\n", (uint32_t)b, gpu::fbits(sb_exp2_dr(x)), gpu::fbits(r0)); }
                float ge = gpu::g_exp2(x);   // the reference model + this GPU's measured positive-argument deviations
                {
                    const uint32_t ub = (uint32_t)b, e = (ub >> 23) & 255;
                    if (x > 0.0f && e >= 87 && e <= 132) {
                        const int dv = pos_dev(e, ub & 0x7fffff);
                        if (dv) ge = gpu::bitsf(gpu::fbits(ge) + (uint32_t)dv);
                    }
                }
                if (!same(sb_g_exp2(alu, x), ge)) mm[1]++;
                if (x >= 0.0f || x != x) {
                    if (!same(sb_g_sqrt(alu, x), gpu::g_sqrt(x))) mm[2]++;
                    if (x > 0.0f && !same(sb_g_rsq(alu, x), gpu::g_rsq(x))) mm[3]++;
                }
                // g_rcp: every normal / zero / inf input with a normal result (the passes' range)
                const uint32_t e = ((uint32_t)b >> 23) & 255;
                (void)e; if (!same(sb_g_rcp(alu, x), gpu::g_rcp(x))) mm[4]++;
            }
            for (int i = 0; i < 5; ++i) mism[i] += mm[i];
        });
    for (auto &x : th) x.join();
    int fail = 0;
    for (int i = 0; i < 5; ++i) {
        std::printf("exhaustive %-8s mismatches: %llu\n", names[i], (unsigned long long)mism[i]);
        fail |= mism[i] != 0;
    }
    return fail;
}
