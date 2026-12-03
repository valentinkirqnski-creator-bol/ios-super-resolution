// ref_88759c3.h - API of ref_88759c3.cpp: the ORIGINAL 88759c3 code (estimate_kernels, accumulate_comp, accumulate_ref,
// tune_config_snr, the num / den normalisation) on plain arrays, for the bit-identity test.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ref88 {

struct Shot {
    int W = 0, H = 0, scale = 1;
    int cfa[4] = {0, 1, 1, 2};          // Config::cfa.p row-major (0 R, 1 G, 2 B)
    float alpha_dng[3] = {0, 0, 0}, beta_dng[3] = {0, 0, 0};
    float k_detail = 0, k_denoise = 0, D_th = 0, D_tr = 0, k_stretch = 0, k_shrink = 0;
    int selection = 1;
};
// FlowField: dense per-raw-pixel (dense_w x dense_h x 2, scale 1) or per-tile (nx x ny x 2, tile_size)
struct Flow {
    int nx = 1, ny = 1, tile_size = 16;
    const float *tile = nullptr;
    const float *dense = nullptr;
    int dense_w = 0, dense_h = 0;
};

// img = normalised Bayer plane W x H (the merge's input)
void tune_snr(const Shot &s, const float *ref_img, float &k_detail, float &k_denoise, float &D_th, float &D_tr, float &brightness);
void estimate_kernels(const Shot &s, const float *img, std::vector<float> &cov4, int &GW, int &GH);
// band rows [y0, y0 + rows) of the OW-wide output; num / den: rows x OW x 3, accumulated into.
// R: rob_raw (H x W float, raw dims) or rob8 (OH x OW u8, gcam_sabre_merge_res path)
void comp_band(const Shot &s, const float *img, const float *cov4, int GW, int GH, const Flow &flow, const float *rob_raw,
               const uint8_t *rob8, int OW, int OH, int y0, int rows, float *num, float *den);
void ref_band(const Shot &s, const float *img, const float *cov4, int GW, int GH, int OW, int y0, int rows, float *num, float *den);
void normalise(const float *num, const float *den, size_t n, float *rgb);

}  // namespace ref88
