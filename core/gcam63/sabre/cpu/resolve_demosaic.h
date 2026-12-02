// COPIED from scratchpad/sabre63_repro/demosaic/resolve_demosaic.h (the reference program, our own clean-room C++), wrapped in
// namespace sabre63 for the app; see core/gcam63/sabre/README.md for every change.
// resolve_demosaic.h - base-frame demosaic term of GCam 6.3.017 SABRE "resolve" (ResolveSabreHalide),
// re-expressed in our own C++ and bit-exact with Google's integer pipeline (see SPEC.md).
//
// The resolve step blends the normalised merged image with an integer demosaic computed from that
// same image: every pixel keeps only its own CFA colour, the mosaic is re-demosaiced in a 4095-ish
// integer scale and the result is blended in where few frames merged.
//
//   v_c(x, y) = merged_c(x+1, y+1) * (1 - b) + b * float(D_c(x, y)) * resolve_demosaic_inv_scale(p)
//
// This header provides D (int16) and the exact float scale. The blend weight b and the u16 output
// conversion are not part of this module.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sabre63 {

struct ResolveDemosaicParams {
    // ResolveSabreHalide integer arg 1 (w1). CFA phase of the input:
    //   2: R at input (1,1) (BGGR)   3: R at input (0,1) (GRBG)   4: R at input (1,0) (GBRG)
    //   anything else (1 = RGGB, 0, ...): R at input (0,0).
    // Output pixel (x, y) is centred on input pixel (x+ox, y+oy), (ox, oy) = R position above, and the
    // output grid is always R at (even, even), G at (odd, even) and (even, odd), B at (odd, odd).
    int bayer = 2;
    // ResolveSabreHalide integer arg 3 (w3), "demosaic white level" (GCam passes 4095).
    // Google keeps it as 16 bits: values above 32767 behave as their int16 reinterpretation.
    int demosaic_white = 4095;
    // float args s3 (safe gain, GCam passes 1.0) and s0 (green imbalance, GCam passes 0.0).
    float safe_gain = 1.0f;
    float green_imbalance = 0.0f;
    // Halide input buffers "shot_noise_factor" (register x4) and "read_noise_var" (register x5), 4
    // entries in CFA-channel order; only the two green entries [1] and [2] are used.
    float shot_noise_factor[4] = {0, 0, 0, 0};
    float read_noise_var[4] = {0, 0, 0, 0};
};

// Green-imbalance clamp threshold t (int16), computed once per call from the parameters:
//   t = rint( sqrt( sum_{g=1,2} fma(sg*sg, read[g], (shot[g]*sg) * (0.18f*Wd)) ) * 0.353f + Wd*gimb )   (last op fused)
// with Wd = float(int16(demosaic_white)); NaN gives 0, otherwise clamped to int16.
int16_t resolve_demosaic_green_threshold(const ResolveDemosaicParams& p);

// float multiplier that turns D into the resolve's blend operand: 1.0f / (float(int16(white)) * safe_gain).
float resolve_demosaic_inv_scale(const ResolveDemosaicParams& p);

// Computes D for every output pixel.
//   img       : input "sabre_accumulated_color", IEEE half-float BITS (uint16). Pixel (x, y) channel c
//               (c = 0 R, 1 G, 2 B; the alpha channel is never read) is img[y*row_stride + x*px_stride + c].
//               GCam: RGBA interleaved, px_stride = 4, row_stride = 4*width.
//   width, height : input = output extents. Google's pipeline only accepts even extents (it returns an
//               error otherwise); this function accepts any size >= 1 and applies the same edge rule.
//   out       : int16 D, out[y*out_row_stride + x*out_px_stride + c], c = 0 R, 1 G, 2 B.
//   threads   : worker threads (0 = hardware concurrency). The result does not depend on it.
void resolve_demosaic(const uint16_t* img, int width, int height, ptrdiff_t px_stride, ptrdiff_t row_stride,
                      const ResolveDemosaicParams& p, int16_t* out, ptrdiff_t out_px_stride,
                      ptrdiff_t out_row_stride, int threads = 0);

// ---------------------------------------------------------------- optional: the whole resolve output
// Not part of the demosaic itself; provided because the demosaic enters the image only through this blend,
// whose float operation order differs between Google's compiled code paths (SPEC.md, "Resolve output").
struct ResolveOutputParams {
    ResolveDemosaicParams dem;   // same values as passed to resolve_demosaic
    float blend_scale = -8.0f;   // ResolveSabreHalide float arg s1 (GCam: -N)
    float blend_bias = 4.0f;     // float arg s2
    float final_gain[3] = {1, 1, 1};  // Halide input "final_gains" (register x6)
    int black = 1024;            // integer arg 7 (w7)
    int white = 16383;           // first stack argument (read as 16 bits)
};
// out[y*out_row_stride + x*out_px_stride + c] (uint16) = GCam's resolve output for pixel (x, y), channel c:
//   b = clamp(fma(blend_scale, alpha(x+1, y+1), blend_bias), 0, 1)
//   v = b * D_c * inv + (1 - b) * merged_c(x+1, y+1)       (one of two fused orders, by code path)
//   u = clamp(rint(fma(v * final_gain_c, int16(white - black), int16(black))), 0, 65535)
// img: same layout as resolve_demosaic's input (alpha channel = index 3 is read here); dem: D from resolve_demosaic.
void resolve_sabre_output(const uint16_t* img, int width, int height, ptrdiff_t px_stride, ptrdiff_t row_stride,
                          const int16_t* dem, ptrdiff_t dem_px_stride, ptrdiff_t dem_row_stride,
                          const ResolveOutputParams& q, uint16_t* out, ptrdiff_t out_px_stride,
                          ptrdiff_t out_row_stride);

// APP CHANGE: row-range versions (band processing), identical results; see resolve_demosaic.cpp
void resolve_demosaic_rows(const uint16_t* img, int img_y0, int width, int height, ptrdiff_t px_stride,
                           ptrdiff_t row_stride, const ResolveDemosaicParams& p, int y0, int y1, int16_t* out,
                           ptrdiff_t out_px_stride, ptrdiff_t out_row_stride, int threads = 0);
void resolve_sabre_output_rows(const uint16_t* img, int img_y0, int width, int height, ptrdiff_t px_stride,
                               ptrdiff_t row_stride, const int16_t* dem, ptrdiff_t dem_px_stride,
                               ptrdiff_t dem_row_stride, const ResolveOutputParams& q, int y0, int y1, uint16_t* out,
                               ptrdiff_t out_px_stride, ptrdiff_t out_row_stride);

}  // namespace sabre63
