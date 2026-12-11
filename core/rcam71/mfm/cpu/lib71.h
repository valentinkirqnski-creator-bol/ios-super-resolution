// lib71.h - Google tuning DATA is never copied into our sources: it is read at run time from libgcastartup.so
// (RCam 7.1.015, arm64, md5 7c27ee64010d96106f4673ebcb68b5b1) by virtual address (.text / .rodata file offset == vaddr).
// Started from the 8.4 replica's lib84.h; the addresses below are 7.1's.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

struct LibData {
    std::vector<uint8_t> bytes;
    std::string path;
    bool load(const std::string &p) {
        FILE *f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        bytes.resize((size_t)n);
        bool ok = std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        path = p;
        return ok && n > 0x1b00000;
    }
    void chk(uint32_t va, size_t n) const {
        if ((size_t)va + n > bytes.size()) { std::fprintf(stderr, "lib71: address %#x out of range\n", va); std::exit(3); }
    }
    float f32(uint32_t va) const { chk(va, 4); float v; std::memcpy(&v, &bytes[va], 4); return v; }
    int32_t i32(uint32_t va) const { chk(va, 4); int32_t v; std::memcpy(&v, &bytes[va], 4); return v; }
    // "fmov sN, #imm" at va (VFPExpandImm of imm8)
    float fmov_imm_f32(uint32_t va) const {
        const uint32_t ins = (uint32_t)i32(va), imm8 = (ins >> 13) & 0xff;
        if ((ins & 0xff201fe0u) != 0x1e201000u) { std::fprintf(stderr, "lib71: no fmov-imm at %#x\n", va); std::exit(3); }
        const uint32_t sgn = imm8 >> 7, b6 = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
        const uint32_t exp = ((b6 ^ 1) << 7) | (b6 ? 0x7c : 0) | cd;
        const uint32_t bits = (sgn << 31) | (exp << 23) | (efgh << 19);
        float f; std::memcpy(&f, &bits, 4); return f;
    }
    // "mov wN, #imm16" (MOVZ, 32-bit) at va
    uint32_t movz_u32(uint32_t va) const {
        const uint32_t ins = (uint32_t)i32(va);
        if ((ins & 0xff800000u) != 0x52800000u) { std::fprintf(stderr, "lib71: no movz at %#x\n", va); std::exit(3); }
        return ((ins >> 5) & 0xffff) << (16 * ((ins >> 21) & 3));
    }
    // "mov wN, #imm" in either encoding: MOVZ, or ORR wN, wzr, #bitmask-immediate
    uint32_t mov_imm_u32(uint32_t va) const {
        const uint32_t ins = (uint32_t)i32(va);
        if ((ins & 0xff800000u) == 0x52800000u) return movz_u32(va);
        if ((ins & 0xffc003e0u) != 0x320003e0u) { std::fprintf(stderr, "lib71: no mov-imm at %#x\n", va); std::exit(3); }
        const uint32_t immr = (ins >> 16) & 0x3f, imms = (ins >> 10) & 0x3f;
        int esize = 32;
        while (esize > 2 && (imms & (esize >> 1))) esize >>= 1;   // element size from the leading ones of imms
        const uint32_t ones = (imms & (esize - 1)) + 1, r = immr & (esize - 1);
        uint64_t e = (ones >= 64) ? ~0ull : ((1ull << ones) - 1);
        const uint64_t emask = (esize == 64) ? ~0ull : ((1ull << esize) - 1);
        e = ((e >> r) | (e << ((esize - r) % esize))) & emask;
        uint32_t v = 0;
        for (int p = 0; p < 32; p += esize) v |= (uint32_t)(e << p);
        return v;
    }
    // 32-bit value built by "movz wN, #a" then "movk wN, #b, lsl #16"
    uint32_t movz_movk_u32(uint32_t va_movz, uint32_t va_movk) const {
        uint32_t v = movz_u32(va_movz);
        const uint32_t b = (uint32_t)i32(va_movk);
        if ((b & 0xff800000u) != 0x72800000u) { std::fprintf(stderr, "lib71: no movk at %#x\n", va_movk); std::exit(3); }
        const uint32_t sh = 16 * ((b >> 21) & 3);
        return (v & ~(0xffffu << sh)) | (((b >> 5) & 0xffff) << sh);
    }
    float movz_movk_f32(uint32_t a, uint32_t b) const { uint32_t v = movz_movk_u32(a, b); float f; std::memcpy(&f, &v, 4); return f; }
    float movz_f32(uint32_t va) const { uint32_t v = movz_u32(va); float f; std::memcpy(&f, &v, 4); return f; }
    // "sub wD, wN, #imm12{, lsl #12}" at va applied to the 32-bit value v
    uint32_t sub_imm_u32(uint32_t va, uint32_t v) const {
        const uint32_t ins = (uint32_t)i32(va);
        if ((ins & 0xff800000u) != 0x51000000u) { std::fprintf(stderr, "lib71: no sub-imm at %#x\n", va); std::exit(3); }
        const uint32_t imm = ((ins >> 10) & 0xfff) << (((ins >> 22) & 1) ? 12 : 0);
        return v - imm;
    }
    // 64-bit value built by "mov xN, #a" (MOVZ) then three "movk xN, #b, lsl #16/32/48"
    uint64_t movz_movk_u64(const uint32_t va[4]) const {
        uint64_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const uint32_t ins = (uint32_t)i32(va[k]);
            const uint32_t opc = ins & 0xff800000u;
            if (k == 0 ? opc != 0xd2800000u : opc != 0xf2800000u) { std::fprintf(stderr, "lib71: no movz/movk x at %#x\n", va[k]); std::exit(3); }
            const uint32_t sh = 16 * ((ins >> 21) & 3);
            v = (v & ~(0xffffull << sh)) | ((uint64_t)((ins >> 5) & 0xffff) << sh);
        }
        return v;
    }
    // "cmp wN, #imm12" (SUBS wzr) at va
    int32_t cmp_imm(uint32_t va) const {
        const uint32_t ins = (uint32_t)i32(va);
        if ((ins & 0xff80001fu) != 0x7100001fu) { std::fprintf(stderr, "lib71: no cmp-imm at %#x\n", va); std::exit(3); }
        return (int32_t)(((ins >> 10) & 0xfff) << (((ins >> 22) & 1) ? 12 : 0));
    }
    // "adrp xN, page; ldr sM, [xN, #off]" pair -> the float it loads
    float adrp_ldr_f32(uint32_t va_adrp, uint32_t va_ldr) const {
        const uint32_t a = (uint32_t)i32(va_adrp), l = (uint32_t)i32(va_ldr);
        if ((a & 0x9f000000u) != 0x90000000u || (l & 0xffc00000u) != 0xbd400000u) { std::fprintf(stderr, "lib71: no adrp/ldr s at %#x\n", va_adrp); std::exit(3); }
        const int64_t imm = ((int64_t)(((a >> 5) & 0x7ffff) << 2 | ((a >> 29) & 3)) << 43) >> 31;   // sign-extended page delta
        const uint64_t page = ((uint64_t)va_adrp & ~0xfffull) + (uint64_t)imm;
        return f32((uint32_t)(page + ((l >> 10) & 0xfff) * 4));
    }
};
extern LibData LIB;   // app: defined once in lib71.cpp, shared by the MFM and the Wiener merge (same file)

// app (lib71.cpp): the GPU model's measured tables from Resources/rcam84/mfm84_alu.bin (gpu71.h), once per shot
bool alu71_load(const std::string &alu_path, std::string &err);
// app: frees LIB's bytes and the GPU model tables (end of a shot; the next merge reloads them)
void lib71_release();

// Virtual addresses in libgcastartup.so 7.1.015 of the DATA we read (../SPEC.md says where each is used).
namespace va71 {
// MFM tuning ctor 0x1131f64: 14 default render params p0..p13 (three 16-byte .rodata quads + a 64-bit immediate built
// by mov/movk), read by the params builder 0x11324f4, which then replaces p0..p5 by six SNR curves (std::vector of
// (x, y) float pairs, sorted by x) interpolated at x = snr * sqrt(N / 12).
constexpr uint32_t kDefaultQuads[3] = {0x17ab50, 0x17a8b0, 0x17cf50};   // p0..p3, p4..p7, p8..p11
constexpr uint32_t kDefaultP12Mov[4] = {0x1131fdc, 0x1131fe0, 0x1131fe4, 0x1131fe8};   // p12, p13 (x8 immediate)
// curve points: .rodata (x, y) pairs and immediates of the tuning ctor
constexpr uint32_t kP0Pts = 0x17c510;                     // 2 points
constexpr uint32_t kP1Pts = 0x17d390;                     // 2 points + (x = mov w24 #27, y = (mov w23 #10) - (sub ..))
constexpr uint32_t kP1X2Mov = 0x1132048, kP1Y2Mov = 0x1132044, kP1Y2Sub = 0x113204c;
constexpr uint32_t kP2PtsA = 0x17dc50, kP2PtsB = 0x17e150;   // 2 + 2 points + (x = mov w24, y = movz/movk)
constexpr uint32_t kP2Y4Movz = 0x11320bc, kP2Y4Movk = 0x11320c0;
constexpr uint32_t kP3PtsA = 0x17d9c0, kP3PtsB = 0x17bab0;   // 2 + 2 points
constexpr uint32_t kP4Pt = 0x179438, kP5Pt = 0x179218;       // 1 point each
// alignment tile-size curve (tuning +0xf0, read by 0x1132930): four (x float, tile int) points
constexpr uint32_t kTileX0Fmov = 0x1132360;                 // fmov s0, #0.5 -> x0 = nextafterf(it, 0)
constexpr uint32_t kTileY0X1 = 0x179598;                    // int y0, float x1
constexpr uint32_t kTileY1Mov = 0x113237c;                  // mov w8, #y1
constexpr uint32_t kTileX2Adrp = 0x1132384, kTileX2Ldr = 0x113238c;   // float -> x2 = nextafterf(it, 0)
constexpr uint32_t kTileY2X3 = 0x1786e8;                    // int y2, float x3
constexpr uint32_t kTileY3Mov = 0x11323a4;                  // mov w8, #y3
// merge params block of the GL driver 0x110ac24: p14, p15 (colour-difference multipliers), p16, p17 (motion boost, its
// variance threshold), p18 (motion threshold factor, immediate), force-RGB SNR threshold (immediate)
constexpr uint32_t kColorDiff = 0x17cf68;
constexpr uint32_t kBoostVar = 0x179aa8;
constexpr uint32_t kMotionMovz = 0x110ad28, kMotionMovk = 0x110ad2c;
constexpr uint32_t kForceRgbMovz = 0x110ad34;
// rejection pass: unblocker_reduction_threshold = (kFlowRef / guide width) * kUnbThresh; the motion threshold uses the
// same factor (per-frame pass 0x110f7b4)
constexpr uint32_t kFlowRef = 0x253274, kUnbThresh = 0x25312c;
// unblocker (0x1110c58 -> UnblockerRaw16 Halide 0x111d8e4): scale, offset (tile 8 = immediate at the call)
constexpr uint32_t kUnbScale = 0x253734, kUnbOffset = 0x253398;
// accumulated_weight_scale(N) 0x1132478: compares against immediates, returns fmov immediates / .rodata floats
constexpr uint32_t kWsCmp[7] = {0x1132478, 0x1132480, 0x1132488, 0x1132490, 0x1132498, 0x11324a0, 0x11324a8};
constexpr uint32_t kWsFmov[5] = {0x11324c0, 0x11324c8, 0x11324d0, 0x11324d8, 0x11324e0};
constexpr uint32_t kWsAdrp = 0x11324e8, kWsLdr = 0x11324ec;   // n < cmp[5]
constexpr uint32_t kWsTable = 0x178e00;                     // [n > cmp[6]]
// per-frame flow-grid jitter tables (10 floats each), used by 0x113377c
constexpr uint32_t kJitterX = 0x68de38, kJitterY = 0x68de60;
// CPU resolve (driver 0x110ac24 -> MfmResolve 0x11112e0 -> ResolveMfmHalide 0x1113624):
//   green_imbalance = curve(snr), tuning +0xd8 = 2 (snr, value) float pairs copied by the tuning ctor from .rodata
//   demosaic_blend_start / end = MFM kernel params +0x18 / +0x1c, initialised by the driver from .rodata
//   noise-model scale g (shot * g^2/g, read * g^2) applied by the wrapper, a .rodata float
//   output black / white = mov w6 / mov w7 immediates at the Halide call in the wrapper
constexpr uint32_t kResGreenCurve = 0x17b4a0;             // 2 x (snr, value)
constexpr uint32_t kResBlendRange = 0x17a8b8;             // start, end
constexpr uint32_t kResNoiseScale = 0x25333c;
constexpr uint32_t kResBlackMov = 0x1111690, kResWhiteMov = 0x1111694;
// MergeRaw's TileLayout tile curve (MergeOptions +0x18): the shot copies Tuning +0x128, which Tuning() 0x12601e8 sets
// to one (snr float, tile int) pair loaded from this .rodata address (the same 8 bytes MergeOptions() 0x125cf24 uses
// for its default +0x00 / +0x18 curves). MergeRaw 0x106de80: tile = 1 << int(log2(int(lround-interpolated curve(snr)))).
constexpr uint32_t kMergeTilePair = 0x178918;
}  // namespace va71

}  // namespace rcam71m
