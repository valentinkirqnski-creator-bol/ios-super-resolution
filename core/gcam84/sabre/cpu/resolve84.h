// COPIED from C:/Users/valen/gcam84_repro/sabre/resolve/resolve84.h (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// resolve84.h - clean-room reproduction of the CPU "resolve" step of GCam 8.4.167's SABRE merge
// (libgcastartup.so: SabreResolve wrapper 0x2814aa0 -> ResolveSabreHalide 0x2821620, then
// DecimateMergeMaskHalide 0x281f760). Bit-exact with Google's compiled code; see SPEC.md.
//
// The resolve turns SABRE's normalised merge texture (RGBA half floats: rgb = merged colour, a = blend alpha)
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

namespace gcam84 {

// ------------------------------------------------------------------------------------------------ resolve
struct ResolveParams {
    // CFA phase of the texture (GCam StaticMetadata bayer_pattern): 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG.
    // Any other value behaves like 1. Output pixel (x, y) is centred on texture pixel (x + ox, y + oy):
    // (ox, oy) = (1, 1) for 2, (1, 0) for 3, (0, 1) for 4, (0, 0) otherwise.
    int bayer = 2;
    // Per output channel (R, G, B): multiplier applied to the blended normalised value, and the black level
    // added at the end (both float). GCam: gain = 1 / AWB gain, black = gray_scale * frame-0 black level.
    float final_gain[3] = {1, 1, 1};
    float final_black[3] = {0, 0, 0};
    // White level (Google reads it as a 16-bit SIGNED integer). GCam: gray_scale * StaticMetadata white_level.
    int white = 16380;
    // Strength of the green-imbalance correction input (GCam: SNR curve value, 0..1). 1 keeps the raw greens,
    // 0 replaces each green by the average of itself and its four diagonal greens. Converted once to a 16-bit
    // weight: w = trunc(clamp(green_keep * 65536, 0, 65535)), NaN -> 0.
    float green_keep = 1.0f;
    // Blend: b = clamp(blend_scale * alpha + blend_bias, 0, 1) (two float ops, not fused); b = weight of the
    // demosaic, 1 - b = weight of the merged colour. GCam: blend_scale = N * -(end - start),
    // blend_bias = end / (end - start), with demosaic_blend_start/end = 3, 4 -> (-N, 4).
    float blend_scale = -8.0f;
    float blend_bias = 4.0f;
    // Integer demosaic scale: the mosaic is rint(value * demosaic_scale) as int16; the demosaic result is
    // brought back with * (1 / demosaic_scale). GCam: float(gray_scale * white_level) * safe_gain.
    float demosaic_scale = 16380.0f;
};

// Full resolve.
//   tex: IEEE half-float bit patterns, RGBA. Pixel (x, y) channel c (0 R, 1 G, 2 B, 3 alpha) is
//        tex[y * tex_row_stride + x * tex_px_stride + c]. GCam layout: px_stride 4, row_stride 4 * width.
//   width, height: texture extent = output extent (Google requires both even; odd sizes are accepted here
//        with the same edge rule but have no reference).
//   out: uint16, out[y * out_row_stride + x * out_px_stride + c] for c = 0 R, 1 G, 2 B.
//        Interleaved RGB: px_stride 3, row_stride 3 * width. Planar (as GCam's nda array): use
//        resolve84_strided below with px_stride 1, row_stride = plane width, channel_stride = plane size.
//   threads: 0 = hardware concurrency.
void resolve84(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride, ptrdiff_t tex_row_stride,
               const ResolveParams& p, uint16_t* out, ptrdiff_t out_px_stride, ptrdiff_t out_row_stride,
               int threads = 0);

// Same, with an explicit output channel stride (out[y*row + x*px + c*channel_stride]).
void resolve84_strided(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride,
                       ptrdiff_t tex_row_stride, const ResolveParams& p, uint16_t* out, ptrdiff_t out_px_stride,
                       ptrdiff_t out_row_stride, ptrdiff_t out_channel_stride, int threads = 0);

// The integer demosaic alone (int16 values in the demosaic_scale domain, R G B interleaved per pixel):
// dem[y * dem_row_stride + x * 3 + c]. Exposed for tests and debugging.
void resolve84_demosaic(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride,
                        ptrdiff_t tex_row_stride, const ResolveParams& p, int16_t* dem, ptrdiff_t dem_row_stride,
                        int threads = 0);

// ------------------------------------------------------------------------------------------------ merge count
// DecimateMergeMaskHalide: quarter-resolution map of the merged frame count, 256 per frame.
//   out(i, j) = clamp(rint((1 / (0.25 * (((a(4j, 4i) + a(4j+2, 4i)) + a(4j, 4i+2)) + a(4j+2, 4i+2)))) * 256),
//                     0, 65535), NaN -> 0
// with a(x, y) the alpha of texture pixel (x, y) (half -> float), (i, j) = (row, column) of the output.
// out[i * out_row_stride + j] for i < out_height, j < out_width. GCam: out_width = width / 4,
// out_height = height / 4 (all reads then stay inside the texture; other sizes clamp reads to the texture).
void decimate_merge_count84(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride,
                            ptrdiff_t tex_row_stride, uint16_t* out, int out_width, int out_height,
                            ptrdiff_t out_row_stride);

// ------------------------------------------------------------------------------------------------ APP: bands
// The resolve of output rows [ys, ye) only. tex holds texture rows [tex_y0, ...) (row r at tex + (r - tex_y0) *
// tex_row_stride); it must contain rows [r0, r1) of resolve84_rows_needed (up to 8 rows above ys and 9 below ye - 1).
// out = output row ys (rows ys .. ye - 1, interleaved RGB). Bit-identical to the same rows of resolve84.
void resolve84_rows(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                    ptrdiff_t tex_row_stride, const ResolveParams& p, int ys, int ye, uint16_t* out,
                    ptrdiff_t out_px_stride, ptrdiff_t out_row_stride, int threads = 0);
void resolve84_rows_needed(const ResolveParams& p, int height, int ys, int ye, int* r0, int* r1);
// APP (not Google): resolve84_rows with the demosaic blend weight forced to 0 -- no re-demosaic, no green-imbalance
// step; only final gain, black and white level, rounding and the CFA-phase pixel offset (bit-identical to what
// resolve84_rows gives where its blend weight is 0). Same texture rows needed as resolve84_rows (a subset suffices).
void resolve84_rows_passthrough(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                                ptrdiff_t tex_row_stride, const ResolveParams& p, int ys, int ye, uint16_t* out,
                                ptrdiff_t out_px_stride, ptrdiff_t out_row_stride);
// decimate_merge_count84 output rows [i0, i1) (texture rows 4 i0 .. 4 (i1 - 1) + 2 clamped must be held), out = row i0
void decimate_merge_count84_rows(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                                 ptrdiff_t tex_row_stride, uint16_t* out, int out_width, int i0, int i1,
                                 ptrdiff_t out_row_stride);
// ------------------------------------------------------------------------------------------------ parameters
// Google tuning data the parameters depend on, read from libgcastartup.so 8.4.167 at run time (by vaddr).
struct ResolveTuning {
    // SABRE kernel tuning "demosaic_blend_start / end" (default-constructed tuning, 2 floats at vaddr 0x364c98).
    float demosaic_blend_start = 0, demosaic_blend_end = 0;
    // SNR -> green_keep curve (default tuning map, 3 (snr, value) float pairs at vaddr 0xaf941c).
    int curve_n = 0;
    float curve_snr[8] = {0}, curve_val[8] = {0};
    bool ok = false;
};
// Reads the tables above from the library file (ELF program headers map vaddr -> file offset).
// Returns false (and leaves ok = false) if the file cannot be read or does not look like the expected build.
bool load_resolve_tuning(const std::string& libgcastartup_path, ResolveTuning* t);
// APP: the same from the library's bytes (the engine's md5-checked mapping; no second read of the file)
bool load_resolve_tuning_mem(const uint8_t* lib, size_t n, ResolveTuning* t);

// Shot data as GCam has it when it calls the resolve (all from frame 0 = the base frame, plus static metadata).
struct ResolveShot {
    int bayer = 2;                      // StaticMetadata bayer_pattern (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG)
    int white_level = 4095;             // StaticMetadata white_level (raw DN)
    int gray_scale = 4;                 // SabreProcessor::Run's int argument (MergeRaw: max(16384 / (white + 1), 1))
    int num_frames = 8;                 // frames passed to SabreProcessor::Run (all of them, before any rejection)
    float wb_gains_rggb[4] = {1, 1, 1, 1};     // frame 0 FrameMetadata AWB gains (R, Gr, Gb, B), float
    float black_levels_bayer[4] = {0, 0, 0, 0};  // frame 0 black_levels_bayer, CFA readout order (0,0) (0,1) (1,0) (1,1)
    float snr = 0;                      // GCam EstimateSnr(frame-0 noise model, frame-0 mean signal level, bayer)
    float safe_gain = 1.0f;             // 1 unless AeResults are valid (see SPEC.md); GCam tuning +0x218
};
// Computes ResolveParams exactly as GCam's driver (0x280df24) and SabreResolve wrapper do.
// Returns false if the blend range is not increasing (GCam CHECK-fails there).
bool resolve_params_from_shot(const ResolveShot& s, const ResolveTuning& t, ResolveParams* p);

// GCam's SNR curve lookup (std::map<float,float> piecewise linear, clamped at the ends, 0 for an empty curve).
float resolve_curve_lookup(const ResolveTuning& t, float x);

// ResolveShot::safe_gain as SabreProcessor::Run sets it (tuning +0x218): 1 when the AeResults fail GCam's
// validity check (SPEC.md; the harness passes zeroed AeResults -> 1), otherwise
// minNum(ae_float4 / ((exp_time_ms * analog_gain) * applied_digital_gain), 1) with the frame-0 FrameMetadata
// values and ae_float4 = the float at AeResults + 4.
float resolve_safe_gain(bool ae_valid, float ae_float4, float exp_time_ms, float analog_gain, float applied_digital_gain);

// AWB gain as the GCam harness stores it from a DNG AsShotNeutral entry: float(1 / neutral) (double division,
// one rounding to float). FrameMetadata gains (R, Gr, Gb, B) = (g(n0), g(n1), g(n1), g(n2)).
float awb_gain_from_neutral(double neutral);

}  // namespace gcam84
