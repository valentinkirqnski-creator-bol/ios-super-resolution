// COPIED from C:/Users/valen/gcam84_repro/sabre/src/png.h (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// png.h - minimal 8-bit grayscale / RGB PNG writer with our own deflate (LZ77 + fixed Huffman), no zlib needed.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace sabre84 {

// channels: 1 (gray) or 3 (RGB); rows of w * channels bytes
bool write_png(const std::string &path, const uint8_t *px, int w, int h, int channels);
std::vector<uint8_t> zlib_compress(const uint8_t *data, size_t n);

}  // namespace sabre84
