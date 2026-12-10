// COPIED from C:/Users/valen/rcam84_repro/mfm/src/png.h (the reference program mfm84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/rcam84/mfm/README.md "Changes to the copied files".
// png.h - minimal 8-bit grayscale / RGB PNG writer with our own deflate (LZ77 + fixed Huffman), no zlib needed.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace mfm84 {

// channels: 1 (gray) or 3 (RGB); rows of w * channels bytes
bool write_png(const std::string &path, const uint8_t *px, int w, int h, int channels);
std::vector<uint8_t> zlib_compress(const uint8_t *data, size_t n);

}  // namespace mfm84
