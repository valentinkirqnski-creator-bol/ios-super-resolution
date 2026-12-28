// See f71_lib.h.
#include "f71_lib.h"

#include <cstdio>
#include <map>
#include <memory>
#include <mutex>

namespace f71 {

namespace {
const char* const kLibMd5 = "7c27ee64010d96106f4673ebcb68b5b1";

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
            D = C; C = B; B = B + rol(A + F + K[i] + M[g], S[i]); A = t;
        }
        a += A; b += B; c += C; d += D;
    }
};
}  // namespace

std::string md5_hex(const uint8_t* data, size_t n) {
    Md5 m;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) m.block(data + i);
    uint8_t tail[128] = {0};
    const size_t r = n - i;
    std::memcpy(tail, data + i, r);
    tail[r] = 0x80;
    const size_t tl = r + 1 + 8 <= 64 ? 64 : 128;
    const uint64_t bits = (uint64_t)n * 8;
    for (int k = 0; k < 8; k++) tail[tl - 8 + k] = (uint8_t)(bits >> (8 * k));
    m.block(tail);
    if (tl == 128) m.block(tail + 64);
    char out[33];
    const uint32_t v[4] = {m.a, m.b, m.c, m.d};
    for (int k = 0; k < 16; k++) std::snprintf(out + 2 * k, 3, "%02x", (v[k / 4] >> (8 * (k % 4))) & 0xff);
    return std::string(out, 32);
}

bool Lib::open(const std::string& path, std::string& err, bool verify_md5) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open library " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0) { std::fclose(f); err = "empty library " + path; return false; }
    img_.resize((size_t)n);
    const size_t got = std::fread(img_.data(), 1, img_.size(), f);
    std::fclose(f);
    if (got != img_.size()) { img_.clear(); err = "short read " + path; return false; }
    if (verify_md5) {
        const std::string h = md5_hex(img_.data(), img_.size());
        if (h != kLibMd5) { img_.clear(); err = "library md5 " + h + " != expected 7.1.015 " + kLibMd5; return false; }
    }
    path_ = path;
    rel_built_ = false;
    rel_.clear();
    return true;
}

bool Lib::read(uint64_t vaddr, void* dst, size_t n) const {
    const uint64_t o = off(vaddr);
    if (o + n > img_.size()) { std::memset(dst, 0, n); return false; }
    std::memcpy(dst, img_.data() + o, n);
    return true;
}

uint64_t Lib::reloc_ptr(uint64_t slot) const {
    if (!rel_built_) {
        // .rela.dyn at 0x4c310 (size 0x1278d8): Elf64_Rela {offset, info, addend}; type 1027 = RELATIVE
        const uint64_t ro = 0x4c310, rs = 0x1278d8;
        for (uint64_t i = 0; i + 24 <= rs && ro + i + 24 <= img_.size(); i += 24) {
            uint64_t o, info;
            int64_t add;
            std::memcpy(&o, &img_[ro + i], 8);
            std::memcpy(&info, &img_[ro + i + 8], 8);
            std::memcpy(&add, &img_[ro + i + 16], 8);
            if ((info & 0xffffffffu) == 1027) rel_[o] = add;
        }
        rel_built_ = true;
    }
    auto it = rel_.find(slot);
    if (it != rel_.end()) return (uint64_t)it->second;
    return at<uint64_t>(slot);
}

bool Lib::fmov_imm(uint32_t w, float& out) {
    // FMOV Sd, #imm : 0001 1110 0010 0 imm8 100 00000 Rd
    if ((w & 0xFFE01FE0u) != 0x1E201000u) return false;
    const uint32_t imm8 = (w >> 13) & 0xFF;
    const uint32_t sign = imm8 >> 7, b6 = (imm8 >> 6) & 1, rest = imm8 & 0x3F;
    const uint32_t exp = ((b6 ^ 1) << 7) | (b6 ? 0x7C : 0) | (rest >> 4);
    const uint32_t bits = (sign << 31) | (exp << 23) | ((rest & 0xF) << 19);
    std::memcpy(&out, &bits, 4);
    return true;
}

uint64_t Lib::mov_seq(const std::vector<uint64_t>& addrs) const {
    uint64_t v = 0;
    for (uint64_t a : addrs) {
        const uint32_t w = insn(a);
        const bool sf = (w >> 31) & 1;
        const uint32_t opc = (w >> 29) & 3, hw = (w >> 21) & 3;
        const uint64_t imm16 = (w >> 5) & 0xFFFF;
        if (((w >> 23) & 0x3F) != 0x25) continue;      // not a move-wide
        if (opc == 2) v = imm16 << (16 * hw);                                   // MOVZ
        else if (opc == 0) v = ~(imm16 << (16 * hw));                            // MOVN
        else if (opc == 3) v = (v & ~(0xFFFFull << (16 * hw))) | (imm16 << (16 * hw));   // MOVK
        if (!sf) v &= 0xFFFFFFFFull;
    }
    return v;
}

uint64_t Lib::adrp_target(uint64_t a, uint64_t b) const {
    const uint32_t w = insn(a), y = insn(b);
    int64_t imm = (int64_t)((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3));
    if (imm & (1 << 20)) imm -= (1 << 21);
    const uint64_t page = (a & ~0xFFFull) + (uint64_t)(imm << 12);
    uint64_t lo = (y >> 10) & 0xFFF;
    if ((y & 0x3B000000u) == 0x39000000u) lo <<= (y >> 30);   // LDR/STR (unsigned offset): scaled by size
    return page + lo;
}

const Lib* lib_get(const std::string& path, std::string& err) {
    static std::mutex mu;
    static std::map<std::string, std::unique_ptr<Lib>> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(path);
    if (it != cache.end()) return it->second.get();
    auto l = std::make_unique<Lib>();
    if (!l->open(path, err)) return nullptr;
    const Lib* p = l.get();
    cache[path] = std::move(l);
    return p;
}

}  // namespace f71
