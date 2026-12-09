// COPIED (APP CHANGE: release_all, see below) from C:/Users/valen/gcam84_repro/night/ns/src (2026-12-09; nightsight84.exe, bit-exact vs Google) for
// the app's Night Sight mode (core/nightsight84_app.h).
#include "ns84_lib.h"

#include <cstdio>
#include <map>
#include <memory>
#include <mutex>

namespace ns84lib {

bool Lib::load(const std::string& p, std::string& err) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { err = "cannot open " + p; return false; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    d.resize((size_t)n);
    bool ok = std::fread(d.data(), 1, d.size(), f) == d.size();
    std::fclose(f);
    if (!ok || n < 0x3000000) { err = "cannot read " + p; return false; }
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

// APP CHANGE (FuzeFrame Night Sight): the cache lives at namespace scope so release_all() can free it (the library is
// 99 MB; the app reads its constants once per shot and releases it).
static std::mutex mu;
static std::map<std::string, std::unique_ptr<Lib>> cache;

void release_all() {
    std::lock_guard<std::mutex> lk(mu);
    cache.clear();
}

const Lib* get(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(path);
    if (it != cache.end()) return it->second.get();
    auto L = std::make_unique<Lib>();
    if (!L->load(path, err)) return nullptr;
    const Lib* r = L.get();
    cache[path] = std::move(L);
    return r;
}

}  // namespace ns84lib
