// COPIED from C:/Users/valen/gcam84_repro/sabre/src/lib84.h (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files":
// namespace sabre84; md5 check of the library (f5e5c600084a1f5cbd2214ad9884e179); no exit() (flag `bad`, checked by
// the engine); memory-mapped read-only on Apple platforms (clean file-backed pages: the 99 MB library never counts as
// dirty memory), read into memory elsewhere; the select / resolve tuning loaders read the same bytes (data(), size()).
//
// lib84.h - Google tuning DATA is never copied into our sources: it is read at run time from libgcastartup.so
// (GCam 8.4.167, arm64, md5 f5e5c600084a1f5cbd2214ad9884e179) by virtual address (.text / .rodata file offset == vaddr).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "md5.h"

namespace sabre84 {

// The only build these addresses are valid for.
constexpr const char *kLibGcam84Md5 = "f5e5c600084a1f5cbd2214ad9884e179";

struct LibData {
    std::string path;
    mutable bool bad = false;   // an out-of-range read / unexpected instruction happened (APP: no exit(); checked)
    std::string bad_what;       // the first one
    LibData() {}
    LibData(const LibData &) = delete;
    LibData &operator=(const LibData &) = delete;
    ~LibData() { release(); }
    // reads (maps) the file and checks its md5 (APP CHANGE: the reference loads without a check and exits on errors)
    bool load(const std::string &p, std::string *why = nullptr) {
        release();
#if defined(__APPLE__)
        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) { if (why) *why = "cannot open " + p; return false; }
        struct stat st;
        if (::fstat(fd, &st) != 0 || st.st_size < 0x2e00000) { ::close(fd); if (why) *why = "not the GCam 8.4.167 library: " + p; return false; }
        void *m = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) { if (why) *why = "cannot map " + p; return false; }
        map_ = (const uint8_t *)m;
        n_ = (size_t)st.st_size;
#else
        FILE *f = std::fopen(p.c_str(), "rb");
        if (!f) { if (why) *why = "cannot open " + p; return false; }
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        own_.resize(n > 0 ? (size_t)n : 0);
        const bool ok = n > 0x2e00000 && std::fread(own_.data(), 1, own_.size(), f) == own_.size();
        std::fclose(f);
        if (!ok) { release(); if (why) *why = "cannot read " + p + " (or not the GCam 8.4.167 library)"; return false; }
        map_ = own_.data();
        n_ = own_.size();
#endif
        if (md5_hex(map_, n_) != kLibGcam84Md5) {
            release();
            if (why) *why = "libgcastartup.so is not the GCam 8.4.167 arm64 build (md5 mismatch)";
            return false;
        }
        path = p;
        bad = false;
        bad_what.clear();
        return true;
    }
    void release() {
#if defined(__APPLE__)
        if (map_ && n_) ::munmap((void *)map_, n_);
#endif
        std::vector<uint8_t>().swap(own_);
        map_ = nullptr;
        n_ = 0;
    }
    bool loaded() const { return map_ != nullptr; }
    const uint8_t *data() const { return map_; }
    size_t size() const { return n_; }
    void flag(const char *what, uint32_t va) const {
        if (!bad) {
            char b[160];
            std::snprintf(b, sizeof b, "lib84: %s at %#x", what, va);
            const_cast<LibData *>(this)->bad_what = b;
        }
        bad = true;
    }
    bool chk(uint32_t va, size_t n) const {
        if (!map_ || (size_t)va + n > n_) { flag("address out of range", va); return false; }
        return true;
    }
    float f32(uint32_t va) const { if (!chk(va, 4)) return 0.0f; float v; std::memcpy(&v, map_ + va, 4); return v; }
    int32_t i32(uint32_t va) const { if (!chk(va, 4)) return 0; int32_t v; std::memcpy(&v, map_ + va, 4); return v; }
    uint8_t u8(uint64_t va) const { if (!chk((uint32_t)va, 1)) return 0; return map_[va]; }
    // "fmov sN, #imm" at va (VFPExpandImm of imm8)
    float fmov_imm_f32(uint32_t va) const {
        const uint32_t ins = (uint32_t)i32(va), imm8 = (ins >> 13) & 0xff;
        if ((ins & 0xff201fe0u) != 0x1e201000u) { flag("no fmov-imm", va); return 0.0f; }
        const uint32_t sgn = imm8 >> 7, b6 = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
        const uint32_t exp = ((b6 ^ 1) << 7) | (b6 ? 0x7c : 0) | cd;
        const uint32_t bits = (sgn << 31) | (exp << 23) | (efgh << 19);
        float f; std::memcpy(&f, &bits, 4); return f;
    }
    // "mov wN, #imm16" (MOVZ, 32-bit) at va
    uint32_t movz_u32(uint32_t va) const {
        const uint32_t ins = (uint32_t)i32(va);
        if ((ins & 0xff800000u) != 0x52800000u) { flag("no movz", va); return 0; }
        return ((ins >> 5) & 0xffff) << (16 * ((ins >> 21) & 3));
    }
    // 32-bit value built by "movz wN, #a" then "movk wN, #b, lsl #16"
    uint32_t movz_movk_u32(uint32_t va_movz, uint32_t va_movk) const {
        uint32_t v = movz_u32(va_movz);
        const uint32_t b = (uint32_t)i32(va_movk);
        if ((b & 0xff800000u) != 0x72800000u) { flag("no movk", va_movk); return 0; }
        const uint32_t sh = 16 * ((b >> 21) & 3);
        return (v & ~(0xffffu << sh)) | (((b >> 5) & 0xffff) << sh);
    }
    float movz_movk_f32(uint32_t a, uint32_t b) const { uint32_t v = movz_movk_u32(a, b); float f; std::memcpy(&f, &v, 4); return f; }
    // byte offset of the n-th (0-based) occurrence of text, or -1 (APP: replaces the reference's std::string copy of the
    // whole library for the kFilterVarianceScale search)
    long long find_text(const char *text, int nth) const {
        const size_t L = std::strlen(text);
        if (!map_ || L == 0 || n_ < L) return -1;
        int seen = 0;
        const uint8_t first = (uint8_t)text[0];
        for (size_t i = 0; i + L <= n_; ++i) {
            const void *q = std::memchr(map_ + i, first, n_ - L + 1 - i);
            if (!q) return -1;
            i = (size_t)((const uint8_t *)q - map_);
            if (std::memcmp(map_ + i, text, L) == 0 && seen++ == nth) return (long long)i;
        }
        return -1;
    }

private:
    const uint8_t *map_ = nullptr;
    size_t n_ = 0;
    std::vector<uint8_t> own_;
};
extern LibData LIB;

// Virtual addresses in libgcastartup.so 8.4.167 of the DATA we read (README.md says where each is used).
namespace va84 {
// SABRE tuning builder (0x29111a8): 14 default render params (7 float pairs) and the SNR curves of p0..p5
// (std::map<float, float>, (x, y) float pairs), interpolated by 0x2911768 over x = snr * sqrt(N / 12).
constexpr uint32_t kDefaults[7] = {0x364068, 0x365498, 0x366368, 0x364c98, 0x363388, 0x3640f0, 0x365b58};
constexpr uint32_t kCurve[6] = {0x3695e0, 0xaf93c4, 0xaf93dc, 0x36fc90, 0x364b38, 0x364740};
constexpr int kCurveN[6] = {2, 3, 5, 4, 1, 1};
// alignment tile-size curve (std::map<float, int>, tuning builder): four (x, tile) points
constexpr uint32_t kTileX0Fmov = 0x29115a0;                 // fmov s0, #0.5 -> x0 = nextafterf(0.5, 0)
constexpr uint32_t kTileY0X1 = 0x364e38;                    // int y0, float x1
constexpr uint32_t kTileY1Mov = 0x29115b4;                  // mov w8, #y1
constexpr uint32_t kTileX2Movz = 0x29115bc, kTileX2Movk = 0x29115c0;   // float -> x2 = nextafterf(it, 0)
constexpr uint32_t kTileY2X3 = 0x363390;                    // int y2, float x3
constexpr uint32_t kTileY3Mov = 0x29115e0;                  // mov w8, #y3
// merge params block driver A (0x280dfe8) hands to SabreBurstMerge: p14, p15 (colour-difference multipliers),
// p16, p17 (motion boost and its variance threshold), p18 (motion threshold factor, an immediate)
constexpr uint32_t kColorDiff = 0x36bb08;
constexpr uint32_t kBoostVar = 0x365800;
constexpr uint32_t kMotionMovz = 0x280e010, kMotionMovk = 0x280e018;
// unblocker scale / offset immediates (call of UnblockerRaw16Halide, 0x28144f4..0x2814504)
constexpr uint32_t kUnbScaleMovz = 0x28144f4, kUnbScaleMovk = 0x2814500;
constexpr uint32_t kUnbOffsetMovz = 0x28144f8, kUnbOffsetMovk = 0x2814504;
// per-frame flow-grid jitter tables (10 floats each), used by 0x2912194
constexpr uint32_t kJitterX = 0xaf950c, kJitterY = 0xaf9534;
}  // namespace va84

}  // namespace sabre84
