// mfm61_io.h - outputs of the RCam 6.1 MFM engine:
//   * DngWriter61: DNG 1.4 in the standard layout raw converters expect -- IFD0 = 8-bit RGB preview +
//     the camera / colour tags, SubIFD = 3-sample 16-bit LinearRaw, uncompressed strips, no ExtraSamples -- written
//     streamed (rows in, preview last);
//   * dng_tags_from_source: the IFD0 camera / colour tags of the burst's base DNG ;
//   * write_png_gray8: 8-bit grayscale PNG (the robustness masks).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace mfm61 {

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

// the tags copied from the source DNG's IFD0 (Make, Model, Orientation, UniqueCameraModel, colour matrices,
// illuminants, forward matrices, AnalogBalance, AsShotNeutral, Baseline*, LinearResponseLimit, original name) plus the
// WHOLE camera profile (name, embed policy, hue/sat map dims + data 1/2, look table dims + data, tone curve, encodings,
// calibration signature, copyright, BaselineExposureOffset, DefaultBlackRender): without its tables a camera profile
// renders pale (its ForwardMatrix is low-saturation by design)
std::vector<DngTag> dng_tags_from_source(const std::string &dng_path);

class DngWriter61 {
public:
    ~DngWriter61();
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

// Camera RGB (the stored LinearRaw samples, (v - black) / (white - black), NOT white balanced) -> linear sRGB (D65),
// as a DNG reader builds it from the tags (DNG spec "Mapping Camera Color Space to CIE XYZ Space"): the white between
// the two calibration illuminants from the as-shot neutral (inverse-CCT weight), ForwardMatrix * diag(1 / neutral)
// when ForwardMatrix tags exist, else Bradford(white -> D50) * ColorMatrix^-1; the neutral maps to Y = 1; then
// XYZ (D50) -> sRGB. Row-major out[9]. The profile's hue/sat and look tables are NOT applied (preview only).
// false when the tags have no usable ColorMatrix.
bool dng_camera_to_srgb(const std::vector<DngTag> &tags, const float neutral[3], float out[9]);
// BaselineExposure (+ BaselineExposureOffset) of the tags in EV, 0 when absent
float dng_baseline_exposure(const std::vector<DngTag> &tags);
// The DNG preview, rendered from the file's own tags the way a raw reader applies the embedded profile: camera RGB ->
// ProPhoto linear (camera_to_pcs as above), ProfileHueSatMap (maps 1 / 2 blended by the illuminant weight), the fixed
// exposure 2^BaselineExposure (no per-image stretch), ProfileLookTable, clip, sRGB. No tone curve (raw converters's default
// curve is the reader's choice). cam: n_px x 3 floats, (v - black) / (white - black), not white balanced; out: n_px x 3.
// Without a usable ColorMatrix: white balance + exposure only.
void dng_render_preview(const std::vector<DngTag> &tags, const float neutral[3], const float *cam, size_t n_px, uint8_t *out);

// longest side <= max_side preview size of a W x H image
void dng_preview_size(int W, int H, int max_side, int &PW, int &PH);

bool write_png_gray8(const std::string &path, const uint8_t *px, int w, int h);
// a GW x GH mask, turned by the photo's TIFF orientation
bool write_mask_png(const std::string &path, const std::vector<uint8_t> &m, int GW, int GH, int orientation);

}  // namespace mfm61
