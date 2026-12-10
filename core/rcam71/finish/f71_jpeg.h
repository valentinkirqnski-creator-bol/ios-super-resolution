// Baseline JPEG encoder reproducing RCam 7.1.015's WriteJpgToMemory (0x186e438) output byte for byte:
// JFIF 1.02, 8-bit, YCbCr 4:2:0 (h2v2), quality-scaled standard tables, standard (non-optimised) Huffman tables,
// integer "slow" DCT, no restart markers.  The base quantisation tables, Huffman tables and zig-zag order are read
// at runtime from libgcastartup.so (the copy of libjpeg statically linked into it).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace f71j {

struct JpegTables {
    uint32_t base_q[2][64];          // natural order (luminance, chrominance)
    uint8_t bits[4][17];             // DC lum, DC chrom, AC lum, AC chrom (bits[0] unused, IJG layout)
    std::vector<uint8_t> vals[4];
    int natural[64];                 // zig-zag index -> natural index
};

// Reads the tables from the library file (addresses documented in gjpeg.cpp). Returns false on failure.
bool load_jpeg_tables(const std::string& lib_path, JpegTables& t, std::string& err);

// rgb: interleaved 8-bit RGB, row stride = 3 * w.
std::vector<uint8_t> encode_jpeg(const JpegTables& t, const uint8_t* rgb, int w, int h, int quality);

}  // namespace f71j
