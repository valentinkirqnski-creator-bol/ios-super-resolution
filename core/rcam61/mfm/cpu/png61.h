// Own clean-room C++ of the RCam 6.1 MFM merge.
// png.h - minimal 8-bit grayscale / RGB PNG writer with our own deflate (LZ77 + fixed Huffman), no zlib needed.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace mfm61 {

// channels: 1 (gray) or 3 (RGB); rows of w * channels bytes
bool write_png(const std::string &path, const uint8_t *px, int w, int h, int channels);
std::vector<uint8_t> zlib_compress(const uint8_t *data, size_t n);

}  // namespace mfm61
