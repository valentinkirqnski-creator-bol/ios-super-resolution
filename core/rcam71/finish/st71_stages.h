// Entry points of our re-implementation of RCam 7.1.015's front finishing stages
// (the 7.1 library: RgbRawToYuv, LumaDenoise, BoxDownsample, ChromaDenoise).
//
// All buffers are planar in Halide order: x fastest, then y, then channel, with no row padding.  Each function
// returns 0 on success.  It returns -8 (Halide's constraint-violation code) without writing the output when
// the reference's pipeline rejects the buffer sizes, and -1 for arguments outside the supported range.  The headers of
// st71_rgb2yuv.cpp, st71_denoise.cpp, st71_boxdown.cpp and st71_chroma.cpp give the exact formulas and
// the reference's argument lists.
#pragma once
#include <cstdint>

namespace f71 {

// RgbRawToYuv (0x120f9e0).  raw: u16 [3][H][W] (R, G, B planes).  black[3] and gains[3] are per channel.
// out: i16 [3][OH][OW] (Y, U, V).  the reference requires OW % 128 == 0 and OH % 16 == 0.  The input may be any size
// and is edge-clamped.
int rgb_raw_to_yuv(const uint16_t* raw, int W, int H, const float black[3], const float gains[3], int16_t* out,
                   int OW, int OH);

// LumaDenoise (0x11f81c0).  in: i16 [H][W] luma.  strength[4] and revert_factor[4] are per pyramid level, 0 =
// finest.  out: i16 [OH][OW].  the reference requires OW % 128 == 0 and OH % 16 == 0.  The input is edge-clamped.
int luma_denoise(const int16_t* in, int W, int H, const float strength[4], const float revert_factor[4],
                 float shot_noise, float read_noise, int16_t* out, int OW, int OH);
// app speed (not a the reference entry point): output rows [y0, y1) of luma_denoise only, identical to the whole-image call's
// rows (y0 % 16 == 0, y1 % 16 == 0 or y1 == OH); other rows of out are left untouched
int luma_denoise_rows(const int16_t* in, int W, int H, const float strength[4], const float revert_factor[4],
                      float shot_noise, float read_noise, int16_t* out, int OW, int OH, int y0, int y1);

// BoxDownsample (0x11a2e94).  y: i16 [H][W].  uv: i16 [2][H][W] (Halide channel min 1).  log2_factor is in 0..16.
// out: i16 [3][OH][OW] (Y, U, V).  the reference requires W % 128 == 0 and H % 16 == 0.
int box_downsample(const int16_t* y, const int16_t* uv, int W, int H, int log2_factor, int16_t* out, int OW,
                   int OH);

// ChromaDenoise (0x11aa054).  yuv: i16 [3][H][W].  shot3x3[9] is row-major.  read[3] and strength[4] are
// per channel and per level.  uv_out: i16 [2][OH][OW] (Halide channel min 1).  the reference requires OW and OH even.
// The input is edge-clamped.
int chroma_denoise(const int16_t* yuv, int W, int H, const float shot3x3[9], const float read[3],
                   const float strength[4], int16_t* uv_out, int OW, int OH);

}  // namespace f71
