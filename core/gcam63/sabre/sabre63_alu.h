// sabre63_alu.h - loads Resources/gcam63/sabre63_alu.bin: the GPU-model tables of gpu/sb_gpu_model.h that the GCam
// robustness (core/rob63s) needs. (The 6.3 engine of git f2b29a7 memory-mapped the full 91 MB version-3 blob; this
// app ships its robustness subset, deflate-compressed, tools/gcam63_sabre/pack_alu63.py.)
// The file is a small container around a zlib stream:
//   0  "S63Z"      magic
//   4  u32 1       container version
//   8  u32         inflated size (the blob the kernels read, sb_gpu_model.h layout, version 3, robustness subset)
//   12 u32         CRC-32 of the inflated blob
//   16 u32         size of the zlib stream that follows
//   20 ...         zlib stream (level 9)
// open() reads the compressed bytes (1.6 MB); inflate_into() unpacks them ONCE straight into the buffer the GPU reads
// (allocated on the device: no second host copy), checks the CRC and the blob header, and frees the compressed bytes.
// Run-time cost = the inflated size (43.8 MB). The decoder is core/gcam84/sabre/sabre84_inflate.h (our own; no libz).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../gcam84/sabre/sabre84_inflate.h"
#include "gpu/sb_gpu_model.h"

namespace sabre63 {

constexpr int32_t kAluRobustnessSubset = 0x31424f52;   // header int 7 of the subset ("ROB1"), pack_alu63.py

inline uint32_t alu_crc32(const uint8_t *p, size_t n) {
    static uint32_t tab[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
            tab[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) c = tab[(c ^ p[i]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

class AluBlob63z {
public:
    bool open(const std::string &path, std::string *why) {
        z_.clear();
        FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) { if (why) *why = "cannot open " + path; return false; }
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> b(n > 0 ? (size_t)n : 0);
        const bool ok = n > 20 && std::fread(b.data(), 1, b.size(), f) == b.size();
        std::fclose(f);
        if (!ok) { if (why) *why = "cannot read " + path; return false; }
        uint32_t h[5];
        std::memcpy(h, b.data(), 20);
        if (std::memcmp(b.data(), "S63Z", 4) != 0 || h[1] != 1u || h[2] < (uint32_t)SB_ALU_EXP_UP || (size_t)h[4] + 20 != b.size()) {
            if (why) *why = "sabre63_alu.bin: wrong format";
            return false;
        }
        raw_ = h[2];
        crc_ = h[3];
        file_ = b.size();
        z_.assign(b.begin() + 20, b.end());
        return true;
    }
    size_t raw_bytes() const { return raw_; }
    size_t file_bytes() const { return file_; }
    // unpacks into dst (>= raw_bytes()), checks it; the compressed bytes are released either way
    bool inflate_into(void *dst, size_t cap, std::string *why) {
        size_t got = 0;
        const bool ok = cap >= raw_ && sabre84::zlib_inflate(z_.data(), z_.size(), (uint8_t *)dst, raw_, &got) && got == raw_;
        std::vector<uint8_t>().swap(z_);
        if (!ok) { if (why) *why = "sabre63_alu.bin: corrupt (inflate failed)"; return false; }
        if (alu_crc32((const uint8_t *)dst, raw_) != crc_) { if (why) *why = "sabre63_alu.bin: corrupt (CRC)"; return false; }
        int32_t h[8];
        std::memcpy(h, dst, sizeof h);
        if ((uint32_t)h[0] != SB_ALU_MAGIC0 || (uint32_t)h[1] != SB_ALU_MAGIC1 || h[2] != 3 || (size_t)h[3] != raw_ ||
            h[7] != kAluRobustnessSubset) {
            if (why) *why = "sabre63_alu.bin: wrong blob version";
            return false;
        }
        return true;
    }

private:
    std::vector<uint8_t> z_;
    size_t raw_ = 0, file_ = 0;
    uint32_t crc_ = 0;
};

}  // namespace sabre63
