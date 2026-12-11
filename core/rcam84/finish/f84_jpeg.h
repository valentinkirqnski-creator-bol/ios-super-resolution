// RCam 8.4.167 finishing reproduction: baseline JPEG encoder reproducing RCam's WriteJpgToMemory (8-bit RGB,
// JpgEncodeOptions {quality, 1, no metadata, pixel format RGB}) byte for byte.
//
// Format: JFIF 1.02 (density 1:1, no units), 8-bit baseline, YCbCr 4:2:0 (h2v2), integer "slow" DCT, standard
// (non-optimised) Huffman tables, no restart markers, no EXIF/APPn beyond APP0.
// Quantisation: RCam does not use libjpeg's standard tables. It maps the requested quality through a small
// piecewise-linear curve (float knots, interpolated in float, rounded half away from zero), converts the result
// with libjpeg's quality -> percentage scaling (5000/q below 50, 200-2q above) and scales its own base luma /
// chroma tables with it ((base*scale + 50)/100, clamped to [1, 255]).
// All Google / libjpeg data (curve knots, base tables, Huffman tables, zig-zag order) are read from
// libgcastartup.so at run time (addresses in f84_jpeg.cpp).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "f84_lib.h"

namespace f84 {

struct JpegTables {
    uint32_t base_q[2][64];          // RCam base tables, natural order (luma, chroma)
    float knot_q[8], knot_v[8];      // quality curve knots (sorted by quality)
    int n_knots = 0;
    uint8_t bits[4][17];             // DC lum, DC chrom, AC lum, AC chrom (IJG layout, bits[0] unused)
    std::vector<uint8_t> vals[4];
    int natural[64];                 // zig-zag index -> natural index
};

// Reads the tables from the library. Returns false (with err) on a failed sanity check.
bool jpeg_load_tables(const Lib& lib, JpegTables& t, std::string& err);

// The effective libjpeg quality RCam derives from the requested quality (exposed for tests).
int jpeg_effective_quality(const JpegTables& t, int quality);

// rgb: interleaved 8-bit RGB, row stride 3*w. Appends nothing else: out = the complete JPEG file.
bool encode_jpeg(const Lib& lib, const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out,
                 std::string& err);
// Same with preloaded tables (no library access).
void encode_jpeg_tables(const JpegTables& t, const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out);

}  // namespace f84
