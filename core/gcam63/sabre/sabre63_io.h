// sabre63_io.h - outputs of the SABRE 6.3 engine:
//   * AdobeDngWriter: DNG 1.4 in the Adobe layout Lightroom (desktop and mobile) expects -- IFD0 = 8-bit RGB preview +
//     the camera / colour tags, SubIFD = 3-sample 16-bit LinearRaw, uncompressed strips, no ExtraSamples -- written
//     like C:/Users/valen/gcam63_sabre_tool/app/dngwrite.py, but streamed (rows in, preview last);
//   * dng_tags_from_source: the IFD0 camera / colour tags of the burst's base DNG (dngwrite.py tags_from_source);
//   * write_png_gray8: 8-bit grayscale PNG (the GCam-style masks of post.py).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace sabre63 {

struct DngTag {
    uint16_t code = 0, type = 0;
    uint32_t count = 0;
    std::vector<uint8_t> data;   // little-endian value bytes
};
// TIFF types: 1 BYTE, 2 ASCII, 3 SHORT, 4 LONG, 5 RATIONAL, 7 UNDEFINED, 9 SLONG, 10 SRATIONAL, 11 FLOAT, 12 DOUBLE
DngTag dng_tag_ascii(uint16_t code, const std::string &s);
DngTag dng_tag_short(uint16_t code, const std::vector<uint16_t> &v);
DngTag dng_tag_long(uint16_t code, const std::vector<uint32_t> &v);
DngTag dng_tag_rational(uint16_t code, const std::vector<uint32_t> &num_den);
DngTag dng_tag_srational(uint16_t code, const std::vector<int32_t> &num_den);
DngTag dng_tag_bytes(uint16_t code, uint16_t type, const std::vector<uint8_t> &v);

// the tags post.py copies from the source DNG's IFD0 (Make, Model, Orientation, UniqueCameraModel, colour matrices,
// illuminants, forward matrices, AnalogBalance, AsShotNeutral, Baseline*, LinearResponseLimit, profile, original name)
std::vector<DngTag> dng_tags_from_source(const std::string &dng_path);

class AdobeDngWriter {
public:
    ~AdobeDngWriter();
    bool open(const std::string &path, int W, int H, int PW, int PH, const std::vector<DngTag> &tags, int black, int white,
              const std::string &software);
    bool write_rows(const uint16_t *rgb, int rows);   // rows x W x 3, top to bottom
    bool close(const uint8_t *preview_rgb8);          // PH x PW x 3
    void abort();
private:
    FILE *f_ = nullptr;
    int W_ = 0, H_ = 0, PW_ = 0, PH_ = 0, rows_done_ = 0;
    uint64_t off_prev_ = 0;
    std::string path_;
};

// longest side <= max_side preview size of a W x H image
void dng_preview_size(int W, int H, int max_side, int &PW, int &PH);

bool write_png_gray8(const std::string &path, const uint8_t *px, int w, int h);

}  // namespace sabre63
