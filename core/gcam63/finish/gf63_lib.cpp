// See gf63_lib.h. The RAISR constant decoding (AArch64 MOVZ/MOVK/ORR/FMOV/MOVI immediates of the shipped code)
// follows our reference gcam63_finish_repro/raisr/raisr.cpp raisr_init(); the other addresses follow
// gcam63_finish_repro/src (gfinish.cpp, st_dehaze.cpp, st_params.cpp, st_guided.cpp) and gjpeg.cpp.
#include "gf63_lib.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>

namespace {

const char* const kLibMd5 = "6e0c8ea2fa3a28e2f913458ea2b0bc16";

// ---------------------------------------------------------------- MD5 (RFC 1321)
struct Md5 {
    uint32_t a = 0x67452301u, b = 0xefcdab89u, c = 0x98badcfeu, d = 0x10325476u;
    static uint32_t rol(uint32_t x, int s) { return (x << s) | (x >> (32 - s)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
            0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
            0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};
        static const int S[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                                  5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
                                  4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                                  6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
        uint32_t M[16];
        for (int i = 0; i < 16; i++)
            M[i] = (uint32_t)p[4 * i] | ((uint32_t)p[4 * i + 1] << 8) | ((uint32_t)p[4 * i + 2] << 16) |
                   ((uint32_t)p[4 * i + 3] << 24);
        uint32_t A = a, B = b, C = c, D = d;
        for (int i = 0; i < 64; i++) {
            uint32_t F;
            int g;
            if (i < 16) { F = (B & C) | (~B & D); g = i; }
            else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) & 15; }
            else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) & 15; }
            else { F = C ^ (B | ~D); g = (7 * i) & 15; }
            const uint32_t t = D;
            D = C;
            C = B;
            B = B + rol(A + F + K[i] + M[g], S[i]);
            A = t;
        }
        a += A; b += B; c += C; d += D;
    }
};

// ---------------------------------------------------------------- instruction / literal decoding
struct Reader {
    const std::vector<uint8_t>& lib;
    bool err = false;
    uint32_t insn(uint32_t a) {
        if ((size_t)a + 4 > lib.size()) { err = true; return 0; }
        uint32_t v;
        std::memcpy(&v, &lib[a], 4);
        return v;
    }
    float lit_f(uint32_t a) {
        if ((size_t)a + 4 > lib.size()) { err = true; return 0.f; }
        float f;
        std::memcpy(&f, &lib[a], 4);
        return f;
    }
    int32_t lit_i(uint32_t a) { float f = lit_f(a); int32_t v; std::memcpy(&v, &f, 4); return v; }
    void bytes(uint32_t a, void* dst, size_t n) {
        if ((size_t)a + n > lib.size()) { err = true; std::memset(dst, 0, n); return; }
        std::memcpy(dst, &lib[a], n);
    }
    static float as_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
    // MOVZ / MOVN / MOVK (32-bit) and ORR wzr bitmask-immediate sequences -> value
    uint32_t mov_seq(std::initializer_list<uint32_t> addrs) {
        uint32_t v = 0;
        for (uint32_t a : addrs) {
            const uint32_t i = insn(a);
            const uint32_t imm = (i >> 5) & 0xffff, hw = (i >> 21) & 3, sh = 16 * hw;
            const uint32_t op = i & 0xff800000u;
            if (op == 0x52800000u) v = imm << sh;
            else if (op == 0x12800000u) v = ~(imm << sh);
            else if (op == 0x72800000u) v = (v & ~(0xffffu << sh)) | (imm << sh);
            else if ((i & 0xffc003e0u) == 0x320003e0u) {
                const uint32_t immr = (i >> 16) & 0x3f, imms = (i >> 10) & 0x3f;
                int len = 5;
                while (len > 0 && !((~imms >> len) & 1)) len--;
                const uint32_t esize = 1u << len, S = imms & (esize - 1), R = immr & (esize - 1);
                uint64_t welem = (S + 1 >= 64) ? ~0ULL : ((1ULL << (S + 1)) - 1);
                welem = ((welem >> R) | (welem << (esize - R))) & ((esize == 64) ? ~0ULL : ((1ULL << esize) - 1));
                uint64_t pat = 0;
                for (uint32_t b = 0; b < 32; b += esize) pat |= welem << b;
                v = (uint32_t)pat;
            } else {
                err = true;
            }
        }
        return v;
    }
    static uint32_t vfp_expand(uint32_t imm8) {
        const uint32_t s = imm8 >> 7, b6 = (imm8 >> 6) & 1;
        const uint32_t e = ((b6 ^ 1) << 7) | (b6 ? 0x7c : 0) | ((imm8 >> 4) & 3);
        return (s << 31) | (e << 23) | ((imm8 & 0xf) << 19);
    }
    float fmov_s(uint32_t a) {
        const uint32_t i = insn(a);
        if ((i & 0xff201fe0u) != 0x1e201000u) err = true;
        return as_f(vfp_expand((i >> 13) & 0xff));
    }
    uint32_t simd_imm(uint32_t a) {
        const uint32_t i = insn(a);
        if ((i & 0x9ff80400u) != 0x0f000400u) { err = true; return 0; }
        const uint32_t op = (i >> 29) & 1, cmode = (i >> 12) & 0xf;
        const uint32_t imm8 = (((i >> 16) & 7) << 5) | ((i >> 5) & 0x1f);
        uint32_t v;
        if ((cmode & 9) == 0) v = imm8 << (8 * ((cmode >> 1) & 3));
        else if ((cmode & 0xd) == 8) v = (imm8 << (8 * ((cmode >> 1) & 1))) & 0xffff;
        else if ((cmode & 0xe) == 0xc) v = (cmode & 1) ? ((imm8 << 16) | 0xffff) : ((imm8 << 8) | 0xff);
        else if (cmode == 0xe && op == 0) return imm8;
        else if (cmode == 0xf && op == 0) return vfp_expand(imm8);
        else { err = true; return 0; }
        if (op) v = ((cmode & 0xd) == 8) ? (~v & 0xffff) : ~v;
        return v;
    }
    uint32_t adrp_add(uint32_t a_adrp, uint32_t a_add) {
        const uint32_t i = insn(a_adrp), j = insn(a_add);
        if ((i & 0x9f000000u) != 0x90000000u || (j & 0xff800000u) != 0x91000000u) { err = true; return 0; }
        const int64_t immhi = (i >> 5) & 0x7ffff, immlo = (i >> 29) & 3;
        int64_t imm = ((immhi << 2) | immlo) << 12;
        if (imm & (1LL << 32)) imm -= (1LL << 33);
        const uint64_t page = (a_adrp & ~0xfffULL) + imm;
        return (uint32_t)(page + ((j >> 10) & 0xfff));
    }
};

bool extract(const std::vector<uint8_t>& lib, Gf63LibConsts& k, std::string& err) {
    Reader r{lib};
    // exposure fusion thresholds (gfinish.cpp)
    const uint32_t thr_addr[4] = {0x170bfc, 0x170618, 0x170890, 0x170c00};
    for (int i = 0; i < 4; i++) k.fusion_thr[i] = r.lit_f(thr_addr[i]);
    // Dehaze (st_dehaze.cpp)
    k.dh_off = r.lit_f(0x170690); k.dh_div = r.lit_f(0x170a44); k.dh_frac = r.lit_f(0x170bf0);
    k.dh_dmax = r.lit_f(0x170bf4); k.dh_k1 = r.lit_f(0x17076c); k.dh_k2 = r.lit_f(0x1708d0);
    k.dh_k3 = r.lit_f(0x170b9c); k.dh_wh = r.lit_f(0x170708); k.dh_eps = r.lit_f(0x170610);
    // noise propagation (st_params.cpp)
    r.bytes(0x16fa00, k.np_A, 16);
    r.bytes(0x16d660, k.np_B, 16);
    k.np_D = r.lit_f(0x1709d0); k.np_one = r.lit_f(0x170fc0); k.np_zero = r.lit_f(0x170fc4);
    k.np_c64c = r.lit_f(0x17064c); k.np_cbf8 = r.lit_f(0x170bf8); k.np_c844 = r.lit_f(0x170844);
    k.np_ca48 = r.lit_f(0x170a48);
    // dither (st_guided.cpp)
    r.bytes(0x3bfb00, k.dither, sizeof k.dither);
    // JPEG (gjpeg.cpp)
    r.bytes(0x620178, k.jpeg_q[0], 256);
    r.bytes(0x620278, k.jpeg_q[1], 256);
    r.bytes(0x620e78, k.jpeg_natural, 256);
    {
        uint32_t off = 0x620378;
        const int nvals[4] = {12, 12, 162, 162};
        for (int t = 0; t < 4; t++) {
            r.bytes(off, k.jpeg_bits[t], 17);
            off += 17;
            int n = 0;
            for (int i = 1; i <= 16; ++i) n += k.jpeg_bits[t][i];
            if (n != nvals[t]) { err = "jpeg huffman table sanity check failed"; return false; }
            k.jpeg_vals[t].resize(n);
            r.bytes(off, k.jpeg_vals[t].data(), n);
            off += n;
        }
    }
    // RAISR (raisr.cpp raisr_init)
    k.r_gray_w[0] = (int)r.simd_imm(0xa676ec); k.r_gray_w[1] = (int)r.simd_imm(0xa676e0);
    k.r_gray_w[2] = (int)r.simd_imm(0xa676e4);
    const uint32_t lv[3][5] = {{0xa557ec, 0xa557e8, 0xa557a8, 0xa557c0, 0xa557d4},
                               {0xa55b10, 0xa55b70, 0xa55ae0, 0xa55aec, 0xa55af8},
                               {0xa567d4, 0xa565e4, 0xa565f8, 0xa56620, 0xa5671c}};
    for (int l = 0; l < 3; l++)
        for (int j = 0; j < 5; j++) k.r_hash[l][j] = (uint16_t)r.mov_seq({lv[l][j]});
    k.r_interp_center = (int16_t)r.simd_imm(0xa55b24);
    k.r_gw_gain = Reader::as_f(r.mov_seq({0xa541bc, 0xa541c0}));
    k.r_gw_max = Reader::as_f(r.mov_seq({0xa541cc, 0xa541dc}));
    k.r_gw_bias = Reader::as_f(r.mov_seq({0xa541d0, 0xa541e0}));
    k.r_four = Reader::as_f(r.simd_imm(0xa541f0));
    k.r_half = Reader::as_f(r.simd_imm(0xa541f4));
    k.r_one = Reader::as_f(r.simd_imm(0xa51b78));
    k.r_eps = Reader::as_f(r.mov_seq({0xa51b2c, 0xa51b30}));
    k.r_atan_c0 = (int)r.mov_seq({0xa51b44});
    k.r_atan_c1 = (int16_t)r.simd_imm(0xa52188);
    k.r_f255 = Reader::as_f(r.mov_seq({0xa51b94}));
    k.r_f127 = Reader::as_f(r.mov_seq({0xa51b9c}));
    k.r_angle_base = Reader::as_f(r.mov_seq({0xa50828}));
    if (Reader::as_f(r.simd_imm(0xa51b58)) != k.r_four || Reader::as_f(r.simd_imm(0xa51b6c)) != k.r_half) r.err = true;
    k.r_third = Reader::as_f(r.mov_seq({0xa59ab4, 0xa59acc}));
    k.r_two_thirds = Reader::as_f(r.mov_seq({0xa59b30, 0xa59b34}));
    k.r_coh_scale = Reader::as_f(r.mov_seq({0xa59b58}));
    k.r_coh_full = Reader::as_f(r.mov_seq({0xa595b4}));
    k.r_num_angles = r.lit_i(0x171d90);
    k.r_n_str = r.lit_i(0x171d94);
    k.r_n_coh = (int)r.mov_seq({0xa65594});
    k.r_taps = r.lit_i(0x171b5c);
    k.r_n_shifts = (int)r.mov_seq({0xa655c0});
    for (int j = 0; j < 4; j++) k.r_thr[j] = r.lit_f(0x16d3e0 + 4 * j);
    k.r_n_filters = k.r_num_angles * k.r_n_str * k.r_n_coh;
    const uint32_t faddr = r.adrp_add(0xa655cc, 0xa655d4);
    const uint32_t fbytes = r.mov_seq({0xa655d0});
    if (k.r_taps != 5 || k.r_n_shifts != 4 ||
        (int)fbytes != 2 * k.r_n_shifts * k.r_n_filters * k.r_taps * k.r_taps || (size_t)faddr + fbytes > lib.size()) {
        err = "RAISR filter bank size mismatch";
        return false;
    }
    k.r_filters.resize(fbytes / 2);
    std::memcpy(k.r_filters.data(), &lib[faddr], fbytes);
    k.r_grain_k0[0] = r.lit_f(0x1717c0); k.r_grain_k0[1] = r.lit_f(0x1717c4);
    k.r_grain_base[0] = r.lit_f(0x1710d0); k.r_grain_base[1] = r.lit_f(0x1710d4);
    k.r_grain_c_mul = r.lit_f(0x170918); k.r_grain_c_add = r.lit_f(0x170938);
    k.r_grain_scale = r.lit_f(0x1705e4);
    k.rs_unit = Reader::as_f(r.mov_seq({0x15c3bc0}));
    k.rs_lobes = r.fmov_s(0x15c3bf0);
    k.rs_pi_unit = Reader::as_f(r.mov_seq({0x15c473c, 0x15c4758}));
    k.rs_eps = Reader::as_f(r.mov_seq({0x15c46f4, 0x15c4740}));
    k.rs_third_unit = Reader::as_f(r.mov_seq({0x15c475c, 0x15c4774}));
    k.rs_pi3_unit = Reader::as_f(r.mov_seq({0x15c4778, 0x15c4784}));
    k.rs_unit_px = Reader::as_f(r.mov_seq({0x15c4794}));
    k.rs_lim = Reader::as_f(r.mov_seq({0x15c46f0}));
    k.rs_nlim = Reader::as_f(r.mov_seq({0x15c4728}));
    k.rs_q = Reader::as_f(r.mov_seq({0x15c4d6c}));
    k.rs_round = (int)r.simd_imm(0x15c796c);
    if (r.err) { err = "unexpected instruction encoding / address in libgcam_jni.so"; return false; }
    return true;
}

std::mutex g_mu;
std::map<std::string, std::unique_ptr<Gf63LibConsts>> g_cache;

}  // namespace

std::string gf63_md5_hex(const uint8_t* data, size_t n) {
    Md5 m;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) m.block(data + i);
    uint8_t tail[128] = {0};
    const size_t rem = n - i;
    std::memcpy(tail, data + i, rem);
    tail[rem] = 0x80;
    const size_t tl = rem + 1 + 8 <= 64 ? 64 : 128;
    const uint64_t bits = (uint64_t)n * 8;
    for (int b = 0; b < 8; b++) tail[tl - 8 + b] = (uint8_t)(bits >> (8 * b));
    m.block(tail);
    if (tl == 128) m.block(tail + 64);
    char out[33];
    const uint32_t v[4] = {m.a, m.b, m.c, m.d};
    for (int w = 0; w < 4; w++)
        for (int b = 0; b < 4; b++) std::snprintf(out + 8 * w + 2 * b, 3, "%02x", (v[w] >> (8 * b)) & 0xff);
    return std::string(out, 32);
}

bool gf63_lib_load_image(const std::string& path, std::vector<uint8_t>& lib, std::string& err) {
    lib.clear();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0) { std::fclose(f); err = "empty " + path; return false; }
    lib.resize((size_t)n);
    const bool ok = std::fread(lib.data(), 1, (size_t)n, f) == (size_t)n;
    std::fclose(f);
    if (!ok) { std::vector<uint8_t>().swap(lib); err = "cannot read " + path; return false; }
    const std::string md5 = gf63_md5_hex(lib.data(), lib.size());
    if (md5 != kLibMd5) {
        std::vector<uint8_t>().swap(lib);
        err = "libgcam_jni.so md5 " + md5 + " != expected 6.3.017 " + kLibMd5;
        return false;
    }
    return true;
}

const Gf63LibConsts* gf63_lib_consts(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_cache.find(path);
    if (it != g_cache.end()) return it->second.get();
    std::vector<uint8_t> lib;
    if (!gf63_lib_load_image(path, lib, err)) return nullptr;
    std::unique_ptr<Gf63LibConsts> k(new Gf63LibConsts());
    if (!extract(lib, *k, err)) return nullptr;
    const Gf63LibConsts* res = k.get();
    g_cache[path] = std::move(k);
    return res;
}
