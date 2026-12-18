// Own clean-room C++ of the RCam 9.8 MFM merge (started from core/rcam84/mfm; the 9.8 changes are noted inline).
// resolve98.h - clean-room reproduction of the CPU "resolve" step of RCam 9.8's MFM merge
// (MfmResolve wrapper -> ResolveMfmHalide, then
// DecimateMergeMaskHalide). Bit-exact with RCam's compiled code.
//
// The resolve turns MFM's normalised merge texture (RGBA half floats: rgb = merged colour, a = blend alpha)
// into 3-channel camera RGB uint16:
//   * an integer re-demosaic of the merged image's own CFA mosaic (each pixel keeps its own colour),
//   * a per-pixel blend between the merged colour and that demosaic, driven by alpha,
//   * per-channel final gain, black level and white level.
// The decimate step turns the alpha channel into the quarter-resolution "merged frame count" map (256 per frame).
//
// Everything is CPU, deterministic and independent of the thread count.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace rcam98 {

// ------------------------------------------------------------------------------------------------ resolve
struct ResolveParams {
    // CFA phase of the texture (RCam StaticMetadata bayer_pattern): 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG.
    // Any other value behaves like 1. Output pixel (x, y) is centred on texture pixel (x + ox, y + oy):
    // (ox, oy) = (1, 1) for 2, (1, 0) for 3, (0, 1) for 4, (0, 0) otherwise.
    int bayer = 2;
    // APP (not RCam): false = no (ox, oy) offset, output pixel (x, y) is texture pixel (x, y). For merges on a 2x grid:
    // there the offset is one OUTPUT pixel, i.e. the whole picture half a raw pixel up / left of the frames (every
    // texture pixel is a full-colour estimate, so the demosaic needs no particular phase). true = RCam (1x).
    bool cfa_phase_shift = true;
    // Per output channel (R, G, B): multiplier applied to the blended normalised value, and the black level
    // added at the end (both float). RCam: gain = 1 / AWB gain, black = gray_scale * frame-0 black level.
    float final_gain[3] = {1, 1, 1};
    float final_black[3] = {0, 0, 0};
    // White level (RCam reads it as a 16-bit SIGNED integer). RCam: gray_scale * StaticMetadata white_level.
    int white = 16380;
    // Strength of the green-imbalance correction input (RCam: SNR curve value, 0..1). 1 keeps the raw greens,
    // 0 replaces each green by the average of itself and its four diagonal greens. Converted once to a 16-bit
    // weight: w = trunc(clamp(green_keep * 65536, 0, 65535)), NaN -> 0.
    float green_keep = 1.0f;
    // Blend: b = clamp(blend_scale * alpha + blend_bias, 0, 1) (two float ops, not fused); b = weight of the
    // demosaic, 1 - b = weight of the merged colour. RCam: blend_scale = N * -(end - start),
    // blend_bias = end / (end - start), with demosaic_blend_start/end = 3, 4 -> (-N, 4).
    float blend_scale = -8.0f;
    float blend_bias = 4.0f;
    // Integer demosaic scale: the mosaic is rint(value * demosaic_scale) as int16; the demosaic result is
    // brought back with * (1 / demosaic_scale). RCam: float(gray_scale * white_level) * safe_gain.
    float demosaic_scale = 16380.0f;
};

// Full resolve.
//   tex: IEEE half-float bit patterns, RGBA. Pixel (x, y) channel c (0 R, 1 G, 2 B, 3 alpha) is
//        tex[y * tex_row_stride + x * tex_px_stride + c]. RCam layout: px_stride 4, row_stride 4 * width.
//   width, height: texture extent = output extent (RCam requires both even; odd sizes are accepted here
//        with the same edge rule but have no reference).
//   out: uint16, out[y * out_row_stride + x * out_px_stride + c] for c = 0 R, 1 G, 2 B.
//        Interleaved RGB: px_stride 3, row_stride 3 * width. Planar (as RCam's nda array): use
//        resolve98_strided below with px_stride 1, row_stride = plane width, channel_stride = plane size.
//   threads: 0 = hardware concurrency.
void resolve98(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride, ptrdiff_t tex_row_stride,
               const ResolveParams& p, uint16_t* out, ptrdiff_t out_px_stride, ptrdiff_t out_row_stride,
               int threads = 0);

// Same, with an explicit output channel stride (out[y*row + x*px + c*channel_stride]).
void resolve98_strided(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride,
                       ptrdiff_t tex_row_stride, const ResolveParams& p, uint16_t* out, ptrdiff_t out_px_stride,
                       ptrdiff_t out_row_stride, ptrdiff_t out_channel_stride, int threads = 0);

// The integer demosaic alone (int16 values in the demosaic_scale domain, R G B interleaved per pixel):
// dem[y * dem_row_stride + x * 3 + c]. Exposed for tests and debugging.
void resolve98_demosaic(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride,
                        ptrdiff_t tex_row_stride, const ResolveParams& p, int16_t* dem, ptrdiff_t dem_row_stride,
                        int threads = 0);

// ------------------------------------------------------------------------------------------------ merge count
// DecimateMergeMaskHalide: quarter-resolution map of the merged frame count, 256 per frame.
//   out(i, j) = clamp(rint((1 / (0.25 * (((a(4j, 4i) + a(4j+2, 4i)) + a(4j, 4i+2)) + a(4j+2, 4i+2)))) * 256),
//                     0, 65535), NaN -> 0
// with a(x, y) the alpha of texture pixel (x, y) (half -> float), (i, j) = (row, column) of the output.
// out[i * out_row_stride + j] for i < out_height, j < out_width. RCam: out_width = width / 4,
// out_height = height / 4 (all reads then stay inside the texture; other sizes clamp reads to the texture).
void decimate_merge_count98(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride,
                            ptrdiff_t tex_row_stride, uint16_t* out, int out_width, int out_height,
                            ptrdiff_t out_row_stride);

// ------------------------------------------------------------------------------------------------ APP: bands
// The resolve of output rows [ys, ye) only. tex holds texture rows [tex_y0, ...) (row r at tex + (r - tex_y0) *
// tex_row_stride); it must contain rows [r0, r1) of resolve98_rows_needed (up to 8 rows above ys and 9 below ye - 1).
// out = output row ys (rows ys .. ye - 1, interleaved RGB). Bit-identical to the same rows of resolve98.
void resolve98_rows(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                    ptrdiff_t tex_row_stride, const ResolveParams& p, int ys, int ye, uint16_t* out,
                    ptrdiff_t out_px_stride, ptrdiff_t out_row_stride, int threads = 0);
void resolve98_rows_needed(const ResolveParams& p, int height, int ys, int ye, int* r0, int* r1);
// APP (not RCam): resolve98_rows with the demosaic blend weight forced to 0 -- no re-demosaic, no green-imbalance
// step; only final gain, black and white level, rounding and the CFA-phase pixel offset (bit-identical to what
// resolve98_rows gives where its blend weight is 0). Same texture rows needed as resolve98_rows (a subset suffices).
void resolve98_rows_passthrough(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                                ptrdiff_t tex_row_stride, const ResolveParams& p, int ys, int ye, uint16_t* out,
                                ptrdiff_t out_px_stride, ptrdiff_t out_row_stride);
// decimate_merge_count98 output rows [i0, i1) (texture rows 4 i0 .. 4 (i1 - 1) + 2 clamped must be held), out = row i0
void decimate_merge_count98_rows(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                                 ptrdiff_t tex_row_stride, uint16_t* out, int out_width, int i0, int i1,
                                 ptrdiff_t out_row_stride);
// APP: the constants resolve98_rows derives from p, for the device resolve (gpu/sb98_resolve.h): CFA offset, the 16-bit
// green weight, 1 / demosaic_scale and the per-channel range (white as int16 - final black)
void resolve98_device_constants(const ResolveParams& p, int* oy, int* ox, uint32_t* keep, float* inv, float range[3]);
// ------------------------------------------------------------------------------------------------ parameters
// Tuning the parameters depend on (embedded values, tuning98.h).
struct ResolveTuning {
    // kernel tuning "demosaic_blend_start / end"
    float demosaic_blend_start = 0, demosaic_blend_end = 0;
    // SNR -> green_keep curve, 3 (snr, value) pairs
    int curve_n = 0;
    float curve_snr[8] = {0}, curve_val[8] = {0};
    bool ok = false;
};
// Fills the embedded values (always true).
bool default_resolve_tuning(ResolveTuning* t);

// Shot data as RCam has it when it calls the resolve (all from frame 0 = the base frame, plus static metadata).
struct ResolveShot {
    int bayer = 2;                      // StaticMetadata bayer_pattern (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG)
    int white_level = 4095;             // StaticMetadata white_level (raw DN)
    int gray_scale = 4;                 // MfmProcessor::Run's int argument (MergeRaw: max(16384 / (white + 1), 1))
    int num_frames = 8;                 // frames passed to MfmProcessor::Run (all of them, before any rejection)
    float wb_gains_rggb[4] = {1, 1, 1, 1};     // frame 0 FrameMetadata AWB gains (R, Gr, Gb, B), float
    float black_levels_bayer[4] = {0, 0, 0, 0};  // frame 0 black_levels_bayer, CFA readout order (0,0) (0,1) (1,0) (1,1)
    float snr = 0;                      // RCam EstimateSnr(frame-0 noise model, frame-0 mean signal level, bayer)
    float safe_gain = 1.0f;             // 1 unless AeResults are valid; RCam tuning +0x218
};
// Computes ResolveParams exactly as RCam's driver and MfmResolve wrapper do.
// Returns false if the blend range is not increasing (RCam CHECK-fails there).
bool resolve_params_from_shot(const ResolveShot& s, const ResolveTuning& t, ResolveParams* p);

// RCam's SNR curve lookup (std::map<float,float> piecewise linear, clamped at the ends, 0 for an empty curve).
float resolve_curve_lookup(const ResolveTuning& t, float x);

// ResolveShot::safe_gain as MfmProcessor::Run sets it (tuning +0x218): 1 when the AeResults fail RCam's
// validity check (the harness passes zeroed AeResults -> 1), otherwise
// minNum(ae_float4 / ((exp_time_ms * analog_gain) * applied_digital_gain), 1) with the frame-0 FrameMetadata
// values and ae_float4 = the float at AeResults + 4.
float resolve_safe_gain(bool ae_valid, float ae_float4, float exp_time_ms, float analog_gain, float applied_digital_gain);

// AWB gain as the RCam harness stores it from a DNG AsShotNeutral entry: float(1 / neutral) (double division,
// one rounding to float). FrameMetadata gains (R, Gr, Gb, B) = (g(n0), g(n1), g(n1), g(n2)).
float awb_gain_from_neutral(double neutral);

}  // namespace rcam98
