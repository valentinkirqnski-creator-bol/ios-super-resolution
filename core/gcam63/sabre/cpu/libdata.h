// COPIED from scratchpad/sabre63_repro/src/libdata.h (the reference program, our own clean-room C++), wrapped in
// namespace sabre63 for the app; see core/gcam63/sabre/README.md for every change.
// libdata.h - Google's tuning DATA (constants, tables) is never copied into our sources: it is read at run time
// from the shipped libgcam_jni.so (6.3.017, arm64) by virtual address (.rodata file offset == vaddr).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "md5.h"

namespace sabre63 {

// The only build these addresses are valid for: GCam 6.3.017 arm64 libgcam_jni.so (bundled as an app resource).
constexpr const char *kLibGcamMd5 = "6e0c8ea2fa3a28e2f913458ea2b0bc16";

struct LibData {
    std::vector<uint8_t> bytes;
    mutable bool bad = false;   // an out-of-range read happened (app: no exit(), the caller checks)
    // reads the file and checks its md5 (APP CHANGE: the reference loads without a check and exits on errors)
    bool load(const std::string &path, std::string *why = nullptr) {
        bytes.clear();
        FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) { if (why) *why = "cannot open " + path; return false; }
        std::fseek(f, 0, SEEK_END);
        long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        bytes.resize(n > 0 ? (size_t)n : 0);
        bool ok = n > 0 && std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        if (!ok) { bytes.clear(); if (why) *why = "cannot read " + path; return false; }
        if (md5_hex(bytes.data(), bytes.size()) != kLibGcamMd5) {
            bytes.clear();
            if (why) *why = "libgcam_jni.so is not the GCam 6.3.017 arm64 build (md5 mismatch)";
            return false;
        }
        bad = false;
        return true;
    }
    void release() { std::vector<uint8_t>().swap(bytes); }
    float f32(uint32_t vaddr) const {
        if ((size_t)vaddr + 4 > bytes.size()) { bad = true; return 0.0f; }
        float v; std::memcpy(&v, &bytes[vaddr], 4); return v;
    }
    double f64(uint32_t vaddr) const {
        if ((size_t)vaddr + 8 > bytes.size()) { bad = true; return 0.0; }
        double v; std::memcpy(&v, &bytes[vaddr], 8); return v;
    }
    int32_t i32(uint32_t vaddr) const {
        if ((size_t)vaddr + 4 > bytes.size()) { bad = true; return 0; }
        int32_t v; std::memcpy(&v, &bytes[vaddr], 4); return v;
    }
    // a float the code materialises with "movz wN, #imm16, lsl #16" at vaddr (code constant)
    float movz_f32(uint32_t vaddr) const {
        const uint32_t ins = (uint32_t)i32(vaddr);
        uint32_t b = ((ins >> 5) & 0xffff) << (16 * ((ins >> 21) & 3));
        float f; std::memcpy(&f, &b, 4); return f;
    }
    // "fmov sN, #imm" at vaddr (VFPExpandImm of imm8)
    float fmov_imm_f32(uint32_t vaddr) const {
        const uint32_t ins = (uint32_t)i32(vaddr), imm8 = (ins >> 13) & 0xff;
        const uint32_t sgn = imm8 >> 7, b6 = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
        const uint32_t exp = ((b6 ^ 1) << 7) | (b6 ? 0x7c : 0) | cd;
        const uint32_t bits = (sgn << 31) | (exp << 23) | (efgh << 19);
        float f; std::memcpy(&f, &bits, 4); return f;
    }
    // "mov wN, #imm" at vaddr: MOVZ (32-bit) or its ORR-with-wzr bitmask-immediate alias
    int32_t movz_i32(uint32_t vaddr) const {
        const uint32_t ins = (uint32_t)i32(vaddr);
        if ((ins & 0x7f800000u) == 0x52800000u)                        // MOVZ
            return (int32_t)(((ins >> 5) & 0xffff) << (16 * ((ins >> 21) & 3)));
        if ((ins & 0xffc003e0u) == 0x320003e0u) {                       // ORR wd, wzr, #bitmask (N = 0)
            const uint32_t immr = (ins >> 16) & 63, imms = (ins >> 10) & 63;
            int len = 5;
            while (len > 0 && ((~imms >> len) & 1) == 0) --len;         // highest set bit of NOT(imms) (6 bits)
            const uint32_t esize = 1u << len, lv = esize - 1, S = imms & lv, R = immr & lv;
            uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
            const uint64_t emask = esize == 64 ? ~0ull : ((1ull << esize) - 1);
            uint64_t elem = R ? (((welem >> R) | (welem << (esize - R))) & emask) : welem;
            uint32_t v = 0;
            for (uint32_t i = 0; i < 32; i += esize) v |= (uint32_t)(elem << i);
            return (int32_t)v;
        }
        bad = true;   // APP CHANGE: the reference prints and exits(3)
        return 0;
    }
};
extern LibData LIB;

// addresses (vaddr) of the scalar constants we use
namespace libaddr {
constexpr uint32_t kUnblockerScale = 0x170b60;              // kSabreUnblockerScale
constexpr uint32_t kUnblockerOffset = 0x170800;             // kSabreUnblockerOffset
constexpr uint32_t kFlowScaleRef = 0x170718;                // reference width for the flow-variation thresholds
constexpr uint32_t kUnblockerReduction = 0x1705e0;          // unblocker reduction threshold factor
constexpr uint32_t kColorDiffRgb = 0x16eda8, kColorDiffGreen = 0x16edac;
constexpr uint32_t kMotionBoost = 0x16f1f0, kMotionBoostVar = 0x16f1f4, kMotionThresh = 0x16f1f8;
// alignment tile-size curve (built at the end of the SABRE tuning builder 0x148f1b4)
constexpr uint32_t kTileX0Fmov = 0x148f56c;                 // fmov s0, #0.5 (x0 = nextafterf(it, 0))
constexpr uint32_t kTileY0X1 = 0x171a20;                    // int y0, float x1
constexpr uint32_t kTileY1Mov = 0x148f588;                  // mov w8, #y1
constexpr uint32_t kTileX2 = 0x17071c;                      // float (x2 = nextafterf(it, 0))
constexpr uint32_t kTileY2X3 = 0x170d40;                    // int y2, float x3
constexpr uint32_t kTileY3Mov = 0x148f5b0;                  // mov w8, #y3
}  // namespace libaddr

}  // namespace sabre63
