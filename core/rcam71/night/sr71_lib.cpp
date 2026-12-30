#include "sr71_lib.h"

#include <cstdio>
#include <map>
#include <memory>
#include <mutex>

namespace sr71lib {

bool Lib::load(const std::string& p, std::string& err) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { err = "cannot open " + p; return false; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    d.resize((size_t)n);
    bool ok = std::fread(d.data(), 1, d.size(), f) == d.size();
    std::fclose(f);
    if (!ok || n < 0x2000000) { err = "cannot read " + p; return false; }
    path = p;
    return true;
}

bool Lib::movz(uint32_t va, uint64_t& v) const {
    const uint32_t i = u32(va);
    if ((i & 0x7f800000u) != 0x52800000u) return false;       // MOVZ (sf any)
    v = (uint64_t)((i >> 5) & 0xffff) << (16 * ((i >> 21) & 3));
    return true;
}
bool Lib::movk(uint32_t va, uint64_t& v) const {
    const uint32_t i = u32(va);
    if ((i & 0x7f800000u) != 0x72800000u) return false;       // MOVK
    const int sh = 16 * ((i >> 21) & 3);
    v = (v & ~((uint64_t)0xffff << sh)) | ((uint64_t)((i >> 5) & 0xffff) << sh);
    return true;
}
bool Lib::mov_imm(uint32_t va, int64_t& v) const {
    const uint32_t i = u32(va);
    const bool sf = (i >> 31) & 1;
    const uint64_t imm = (uint64_t)((i >> 5) & 0xffff) << (16 * ((i >> 21) & 3));
    if ((i & 0x7f800000u) == 0x52800000u) { v = sf ? (int64_t)imm : (int64_t)(int32_t)(uint32_t)imm; return true; }
    if ((i & 0x7f800000u) == 0x12800000u) { v = sf ? (int64_t)~imm : (int64_t)(int32_t)~(uint32_t)imm; return true; }
    return false;
}
bool Lib::fmov_imm(uint32_t va, double& v) const {
    const uint32_t i = u32(va);
    if ((i & 0xff201fe0u) != 0x1e201000u && (i & 0xff201fe0u) != 0x1e601000u) return false;
    const uint32_t imm8 = (i >> 13) & 0xff;
    const int sgn = imm8 >> 7, b6 = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
    // value = (-1)^s * (16 + efgh) / 16 * 2^(e), e in [-3, 4]: e = (b6 ? cd - 3 : cd + 1)
    const int e = b6 ? cd - 3 : cd + 1;
    double m = (16.0 + efgh) / 16.0;
    v = (sgn ? -m : m) * (e >= 0 ? (double)(1 << e) : 1.0 / (double)(1 << -e));
    return true;
}
bool Lib::cmp_imm(uint32_t va, int& v) const {
    const uint32_t i = u32(va);
    if ((i & 0x7f80001fu) != 0x7100001fu) return false;       // SUBS wzr/xzr, Rn, #imm12
    v = (int)((i >> 10) & 0xfff) << (((i >> 22) & 1) ? 12 : 0);
    return true;
}
bool Lib::adrp_ldr_target(uint32_t va_adrp, uint32_t va_ldr, uint32_t& target) const {
    const uint32_t a = u32(va_adrp), l = u32(va_ldr);
    if ((a & 0x9f000000u) != 0x90000000u) return false;
    int64_t imm = (int64_t)((((a >> 5) & 0x7ffff) << 2) | ((a >> 29) & 3));
    if (imm & (1 << 20)) imm -= (1 << 21);
    const uint64_t page = ((uint64_t)va_adrp & ~0xfffull) + (uint64_t)(imm << 12);
    // LDR (immediate, unsigned offset), SIMD&FP or GPR: size field selects the scale
    if ((l & 0x3b400000u) != 0x39400000u) return false;
    const uint32_t size = l >> 30, opc_v = (l >> 26) & 1;
    uint32_t scale = size;
    if (opc_v && ((l >> 23) & 1)) scale = 4;                  // 128-bit q
    target = (uint32_t)(page + (((l >> 10) & 0xfff) << scale));
    return true;
}

bool Lib::reloc_target(uint64_t slot, uint64_t& target) const {
    if (d.size() < 64 || std::memcmp(d.data(), "\x7f" "ELF", 4) != 0 || d[4] != 2) return false;
    uint64_t shoff; uint16_t shentsize, shnum;
    std::memcpy(&shoff, &d[0x28], 8); std::memcpy(&shentsize, &d[0x3a], 2); std::memcpy(&shnum, &d[0x3c], 2);
    for (uint16_t i = 0; i < shnum; ++i) {
        const size_t sh = (size_t)shoff + (size_t)i * shentsize;
        if (sh + 64 > d.size()) return false;
        uint32_t type; uint64_t off, size, entsize;
        std::memcpy(&type, &d[sh + 4], 4); std::memcpy(&off, &d[sh + 0x18], 8);
        std::memcpy(&size, &d[sh + 0x20], 8); std::memcpy(&entsize, &d[sh + 0x38], 8);
        if (type != 4 /* SHT_RELA */ || entsize != 24 || off + size > d.size()) continue;
        for (uint64_t r = off; r + 24 <= off + size; r += 24) {
            uint64_t ro, info; int64_t add;
            std::memcpy(&ro, &d[r], 8); std::memcpy(&info, &d[r + 8], 8); std::memcpy(&add, &d[r + 16], 8);
            if (ro == slot && (info & 0xffffffffu) == 1027 /* R_AARCH64_RELATIVE */) { target = (uint64_t)add; return true; }
        }
    }
    return false;
}
bool Lib::mov_any(uint32_t va, int64_t& v) const {
    if (mov_imm(va, v)) return true;
    const uint32_t i = u32(va);
    if ((i & 0x7f8003e0u) != 0x320003e0u) return false;      // ORR (immediate), Rn = ZR
    const bool sf = (i >> 31) & 1;
    const uint32_t N = (i >> 22) & 1, immr = (i >> 16) & 0x3f, imms = (i >> 10) & 0x3f;
    const uint32_t comb = (N << 6) | (~imms & 0x3f);
    int len = -1;
    for (int b = 6; b >= 0; --b) if (comb & (1u << b)) { len = b; break; }
    if (len < 1) return false;
    const uint32_t esize = 1u << len, levels = esize - 1;
    const uint32_t S = imms & levels, R = immr & levels;
    if (S == levels) return false;
    uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
    const uint64_t emask = esize >= 64 ? ~0ull : ((1ull << esize) - 1);
    welem &= emask;
    if (R) welem = ((welem >> R) | (welem << (esize - R))) & emask;
    uint64_t r = 0;
    for (uint32_t k = 0; k < 64; k += esize) r |= welem << k;
    v = sf ? (int64_t)r : (int64_t)(int32_t)(uint32_t)r;
    return true;
}
bool Lib::fmov_imm_or_zero(uint32_t va, double& v) const {
    const uint32_t i = u32(va);
    if ((i & 0xffffffe0u) == 0x1e2703e0u) { v = 0.0; return true; }   // FMOV sN, wzr
    return fmov_imm(va, v);
}

namespace {
std::mutex cache_mu;
std::map<std::string, std::unique_ptr<Lib>> cache;
}  // namespace

const Lib* get(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lk(cache_mu);
    auto it = cache.find(path);
    if (it != cache.end()) return it->second.get();
    auto L = std::make_unique<Lib>();
    if (!L->load(path, err)) return nullptr;
    const Lib* r = L.get();
    cache[path] = std::move(L);
    return r;
}

// app: frees the cached library images (end of a shot; pointers from get() are invalid afterwards)
void release_all() {
    std::lock_guard<std::mutex> lk(cache_mu);
    cache.clear();
}

}  // namespace sr71lib
