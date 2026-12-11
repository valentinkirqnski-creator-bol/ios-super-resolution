// ns71_lib.cpp - see ns71_lib.h (instruction decoders: ARMv8-A encodings).
#include "ns71_lib.h"

#include <cstdio>
#include <map>
#include <memory>
#include <mutex>

namespace ns71lib {

bool Lib::load(const std::string& p, std::string& err) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { err = "cannot open " + p; return false; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0) { std::fclose(f); err = "cannot read " + p; return false; }
    d.resize((size_t)n);
    bool ok = std::fread(d.data(), 1, d.size(), f) == d.size();
    std::fclose(f);
    if (!ok) { err = "cannot read " + p; return false; }
    path = p;
    if (!is_71015(*this)) { err = p + " is not libgcastartup.so 7.1.015"; return false; }
    return true;
}

bool is_71015(const Lib& L) {
    static const char tag[] = "GetPayloadBurstTetModel";
    // size of the 7.1.015 arm64 library, plus a string the planner's GetPayloadBurstTetModel logs
    if (L.d.size() != 37564528u) return false;
    for (size_t i = 0x100000; i + sizeof tag < 0xb2dbac; ++i)
        if (L.d[i] == 'G' && std::memcmp(&L.d[i], tag, sizeof tag) == 0) return true;
    return false;
}

bool Lib::movz(uint32_t va, uint64_t& v) const {
    const uint32_t i = u32(va);
    if ((i & 0x7f800000u) != 0x52800000u) return false;
    v = (uint64_t)((i >> 5) & 0xffff) << (16 * ((i >> 21) & 3));
    return true;
}
bool Lib::movk(uint32_t va, uint64_t& v) const {
    const uint32_t i = u32(va);
    if ((i & 0x7f800000u) != 0x72800000u) return false;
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
    // ORR Wd/Xd, WZR/XZR, #bitmask (the "mov" alias the assembler picks for bitmask immediates)
    if ((i & 0x7f8003e0u) == 0x320003e0u) {
        const uint32_t N = (i >> 22) & 1, immr = (i >> 16) & 0x3f, imms = (i >> 10) & 0x3f;
        int len = -1;
        const uint32_t x = (N << 6) | (~imms & 0x3f);
        for (int k = 6; k >= 0; --k) if (x & (1u << k)) { len = k; break; }
        if (len < 1 || (!sf && N)) return false;
        const uint32_t esize = 1u << len, levels = esize - 1;
        const uint32_t S = imms & levels, R = immr & levels;
        if (S == levels) return false;
        uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
        if (R) welem = ((welem >> R) | (welem << (esize - R))) & (esize == 64 ? ~0ull : ((1ull << esize) - 1));
        uint64_t r = 0;
        for (uint32_t k = 0; k < (sf ? 64u : 32u); k += esize) r |= welem << k;
        v = sf ? (int64_t)r : (int64_t)(int32_t)(uint32_t)r;
        return true;
    }
    return false;
}
bool Lib::fmov_imm(uint32_t va, double& v) const {
    const uint32_t i = u32(va);
    const bool scalar = (i & 0xff201fe0u) == 0x1e201000u;          // FMOV Sd / Dd, #imm (type bit masked)
    const bool vec2s = (i & 0xfff8fc00u) == 0x0f00f400u;      // FMOV Vd.2S, #imm
    if (!scalar && !vec2s) return false;
    const uint32_t imm8 = scalar ? (i >> 13) & 0xff : (((i >> 16) & 7) << 5) | ((i >> 5) & 0x1f);
    const int sgn = imm8 >> 7, b6 = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
    const int e = b6 ? cd - 3 : cd + 1;
    double m = (16.0 + efgh) / 16.0;
    v = (sgn ? -m : m) * (e >= 0 ? (double)(1 << e) : 1.0 / (double)(1 << -e));
    return true;
}
bool Lib::cmp_imm(uint32_t va, int& v) const {
    const uint32_t i = u32(va);
    if ((i & 0x7f80001fu) != 0x7100001fu) return false;
    v = (int)((i >> 10) & 0xfff) << (((i >> 22) & 1) ? 12 : 0);
    return true;
}
bool Lib::addsub_imm(uint32_t va, int64_t& delta) const {
    const uint32_t i = u32(va);
    const uint32_t op = i & 0xff800000u;
    const int64_t imm = (int64_t)((i >> 10) & 0xfff) << (((i >> 22) & 1) ? 12 : 0);
    if (op == 0x11000000u) { delta = imm; return true; }      // ADD Wd, Wn, #imm
    if (op == 0x51000000u) { delta = -imm; return true; }     // SUB Wd, Wn, #imm
    return false;
}
static bool adrp_page(uint32_t va, uint32_t a, uint64_t& page) {
    if ((a & 0x9f000000u) != 0x90000000u) return false;
    int64_t imm = (int64_t)((((a >> 5) & 0x7ffff) << 2) | ((a >> 29) & 3));
    if (imm & (1 << 20)) imm -= (1 << 21);
    page = ((uint64_t)va & ~0xfffull) + (uint64_t)(imm << 12);
    return true;
}
bool Lib::adrp_ldr_target(uint32_t va_adrp, uint32_t va_ldr, uint32_t& target) const {
    uint64_t page;
    if (!adrp_page(va_adrp, u32(va_adrp), page)) return false;
    const uint32_t l = u32(va_ldr);
    if ((l & 0x3b400000u) != 0x39400000u) return false;       // LDR (immediate, unsigned offset)
    const uint32_t size = l >> 30, opc_v = (l >> 26) & 1;
    uint32_t scale = size;
    if (opc_v && ((l >> 23) & 1)) scale = 4;                  // 128-bit q
    if (((l >> 5) & 31) != (u32(va_adrp) & 31)) return false;  // base register = the adrp destination
    target = (uint32_t)(page + (((l >> 10) & 0xfff) << scale));
    return true;
}
bool Lib::adrp_add_target(uint32_t va_adrp, uint32_t va_add, uint32_t& target) const {
    uint64_t page;
    if (!adrp_page(va_adrp, u32(va_adrp), page)) return false;
    const uint32_t a = u32(va_add);
    if ((a & 0xff800000u) != 0x91000000u) return false;       // ADD Xd, Xn, #imm
    target = (uint32_t)(page + (((a >> 10) & 0xfff) << (((a >> 22) & 1) ? 12 : 0)));
    return true;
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

}  // namespace ns71lib
