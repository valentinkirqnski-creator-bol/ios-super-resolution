// GCam 6.3.017 finishing port: run-time reader of libgcam_jni.so (6.3.017, md5 6e0c8ea2fa3a28e2f913458ea2b0bc16).
// The library is bundled with the app as a resource (another agent adds it; its path is passed in). Every Google
// table / constant the finishing needs is read from it here, by address, after the md5 check -- nothing of Google's
// data is stored in our sources. Addresses: vaddr == file offset for the rodata/data/text used (Ghidra = +0x100000).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Gf63LibConsts {
    // exposure fusion: local-contrast / detail-compression level ranges {lcf_lo, lcf_hi, dhs_lo, dhs_hi}
    float fusion_thr[4];
    // Dehaze constants (st_dehaze.cpp)
    float dh_off, dh_div, dh_frac, dh_dmax, dh_k1, dh_k2, dh_k3, dh_wh, dh_eps;
    // RGB -> YUV noise propagation constants (st_params.cpp)
    float np_A[4], np_B[4], np_D, np_one, np_zero, np_c64c, np_cbf8, np_c844, np_ca48;
    // GuidedUpsample ordered dither, 16 rows x 128
    uint8_t dither[2048];
    // JPEG (libjpeg tables statically linked into the library)
    uint32_t jpeg_q[2][64];
    uint8_t jpeg_bits[4][17];
    std::vector<uint8_t> jpeg_vals[4];
    int jpeg_natural[64];
    // RAISR (ResampleRAISR2018, 2x bank)
    int r_gray_w[3];
    uint16_t r_hash[3][5];
    int16_t r_interp_center;
    float r_gw_gain, r_gw_max, r_gw_bias;
    float r_four, r_half, r_one, r_eps, r_f255, r_f127, r_angle_base;
    int r_atan_c0, r_atan_c1;
    float r_third, r_two_thirds, r_coh_scale, r_coh_full;
    int r_num_angles, r_n_str, r_n_coh, r_taps, r_n_shifts, r_n_filters;
    float r_thr[4];
    float r_grain_k0[2], r_grain_base[2], r_grain_c_mul, r_grain_c_add, r_grain_scale;
    float rs_unit, rs_lobes, rs_pi_unit, rs_eps, rs_third_unit, rs_pi3_unit, rs_unit_px, rs_lim, rs_nlim, rs_q;
    int rs_round;
    std::vector<int16_t> r_filters;   // [n_shifts][n_filters][taps][taps]
};

// Loads (once per path, cached for the process) and verifies the library, extracts the constants.
// Returns nullptr with err on failure (missing file, wrong md5, unexpected instruction encodings).
const Gf63LibConsts* gf63_lib_consts(const std::string& lib_path, std::string& err);

// The whole library image, md5-checked (the parameter generators in gen/ read the AE training set, curve knots and
// tuning immediates from it by address). Read at run time per generation and freed by the caller (28.5 MB).
bool gf63_lib_load_image(const std::string& lib_path, std::vector<uint8_t>& bytes, std::string& err);

// md5 of a byte range as 32 lowercase hex digits (exposed for tests)
std::string gf63_md5_hex(const uint8_t* data, size_t n);
