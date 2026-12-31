// mfm61_engine.h - the RCam 6.1 MFM engine (own code; every tuning number embedded in cpu/tuning61.h): a burst of raw
// frames in, the merged image out as a linear DNG (camera RGB, 3 x 16 bit), optional robustness masks.
//
//   CPU: view / crop / RAW10 requantisation + packing, shot setup (mean signal level, SNR, tile layout, tuning curves,
//        gains, denoiser noise model: cpu/shot61.h), noise-estimates LUT, unblocker, the 6.1 tile aligner
//        (cpu/align61.h; worker threads, overlapped with the device passes), DNG + masks.
//   Device (MfmDevice61): per comparison frame guide + kernel covariance, rejection, dilate, accumulated weights; then
//        per band of output rows the per-frame merge of every comparison frame, the base-frame merge, two bilateral
//        denoise passes and the final pass (gpu/Mfm61Kernels.metal = gpu/mfm61_passes.h).
//   Wronski merge option (EngineOptions::wronski_merge, gpu/mfm61_wronski.h): the per-frame merge, the base-frame
//        merge and the denoise passes are replaced by the Wronski kernel merge (per band and frame the kernel
//        covariance of the quad rows it reads, then its fusion; num / den goes straight to the final encoding). It
//        reads the 6.1 flow and per-frame robustness (dilated weights) and the frames' sensor values (u16 view, kept per
//        frame).
//
// Geometry: the frames' view (a centred crop for digital zoom; GRBG / GBRG mosaics start one column in, so every view is
// RGGB or BGGR -- the two layouts the reference's shaders have) is merged onto an output grid of S x its size (S = 1 or 2:
// the reference's own scale path, every output-grid quantity times S). Output = that viewport (OW x OH = S W x S H).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cpu/rawio61.h"
#include "mfm61_device.h"
#include "mfm61_io.h"

namespace mfm61 {

struct EngineOptions {
    int scale = 1;                 // output grid scale S: 1 or 2
    double crop_zoom = 1.0;        // > 1: the centred crop of sensor / zoom (digital zoom); 1 = the full frame
    bool fast = false;             // the device runs the fast kernels, its mask passes exact if it can; false = all exact
    std::string alu_path;          // mfm61_alu.bin (exact path only)
    std::string mask_path;         // mfm61_mask.bin (fast path: the mask tables of its exact mask passes)
    bool grid_offset = false;      // per-frame tile-grid offset of the aligner (off = the reference)
    bool grid_offset_fix3 = false; // with grid_offset: frame 3's vertical offset -0.375 stride (off = the table's +0.46)
    bool centred_lookup = false;   // every flow lookup takes the tile whose centre is nearest (fso61); off = the reference
    // Rigid Flow (off = the reference's translation): the last alignment stage gives every tile a rotation as well
    // (cpu/rigid61.h); rejection and both merges evaluate the tile's motion at each pixel (sb61_flow_at)
    bool rigid_flow = false;
    // Global Pre-Alignment (off = the reference): one shift + roll per frame (cpu/prealign61.h) before the tile aligner,
    // which then works on the frame resampled by it; composed into the flow, with or without rigid_flow
    bool prealign = false;
    bool robustness_off = false;   // no rejection: every comparison frame's weight 1 (the outside-the-frame test stays)
    // Learned Robustness (learnedrob61.h): a network's weights replace the 6.1 rejection's. With the Wronski or SR merge
    // only (its inputs are the sensor values these keep); ignored otherwise and with robustness_off
    bool learned_rob = false;
    std::string learned_rob_path;  // its network file
    float green_impact = 10.0f;    // guide's green-difference impact (merge parameter 10; 10 = the reference), 0 .. 20
    // the Wronski merge replaces the per-frame merge, base merge and denoise passes (alignment and robustness stay the
    // 6.1 passes'); k_detail 0.17 and k_denoise 1.0 by default (wr_k_detail, wr_k_denoise), k_stretch 3, k_shrink 1, D_th 0.76, D_tr 1.12 fixed. The device must
    // provide its kernels (Metal: made with them). Its GAT noise model: the mean over R, G, B of the base frame's DNG
    // NoiseProfile planes (RawFrame::noise_prof; the last plane repeated when fewer than 3)
    bool wronski_merge = false;
    // SR merge (gpu/mfm61_srmerge.h): with wronski_merge and scale 2 (else ignored) a least-squares merge replaces the
    // Wronski one: same setup, inputs and encoding, no kernel sizes. No Few-Frame Clean-Up after it
    bool sr_merge = false;
    // Few-Frame Clean-Up (fewframe61.h): a network over the final merged rows where few frames were merged. wronski_merge at
    // scale 2 only; ignored otherwise
    bool few_frame = false;
    bool few_frame_all = false;    // it works on the whole image, not only where few frames were merged
    std::string few_frame_path;    // its network file
    // RCam 9.8's resolve (resolve61.h) over the merged rows, with either merge at 1x or 2x: a demosaic of the merged mosaic
    // where 3 frames or fewer were merged, blended out up to 4. Runs before the Few-Frame Clean-Up
    bool resolve = false;
    float wr_k_detail = 0.17f;     // wronski_merge: k_detail (0.17 = the default), 0.05 .. 0.40
    // wronski_merge: the 6.1 base merge's kernel enlargement for the base frame: where the other frames' accumulated weight
    // is below 4 frames (its two constants, kernel_blurring_params: 4 and 0.3), the precision x 0.3 = a 1.8 times wider kernel
    bool wr_ref_kernel = false;
    float wr_k_denoise = 1.0f;     // wronski_merge: k_denoise (1.0 = the default), 0 .. 4
    int max_frames = 15;           // the first frames of the burst (frame 0 = the base frame)
    // memory guard: comparison frames are dropped (from the end) until the per-frame device storage fits this many bytes
    size_t frame_budget_bytes = (size_t)1200 << 20;
    int band_rows = 512;           // output rows per band (any value: the same result)
    int align_threads = 0;         // cores for the CPU steps (0 = all, 1 = one; the result is the same)
    // outputs
    std::string dng_path;          // empty: no DNG
    std::vector<DngTag> dng_tags;  // IFD0 camera / colour tags; empty + files given: those of the base DNG
    std::string software = "RCam 6.1 MFM";
    std::string mask_prefix;       // non-empty: <prefix>_fraction_of_frames_merged.png only -- the accumulated weight of all
                                   //   comparison frames as a fraction of N - 1 (8-bit grey, guide size)
    int preview_max_side = 1024;
    std::function<void(const std::string &, float)> progress;
    // test taps: the final pass's rows (white-balanced u16 RGB, black 1024 / white 16383, viewport rows y0 ..), per-frame
    // flow textures (tw x th RGBA16F bits; 4th channel: Rigid Flow's sin(theta)) with their flow_scale_offset, masks ("rej" / "dil" per frame k, "accw")
    std::function<void(int y0, int rows, const uint16_t *rgb)> on_rgb;
    std::function<void(int k, const uint16_t *tex, int tw, int th, const float fso[4])> on_flow;
    std::function<void(const char *kind, int k, const uint8_t *px, int w, int h)> on_mask;
};

struct EngineResult {
    bool ok = false;
    std::string why;
    int sensor_w = 0, sensor_h = 0, crop_x0 = 0, crop_y0 = 0;
    int W = 0, H = 0, GW = 0, GH = 0, OW = 0, OH = 0, S = 1, frames = 0, frames_in = 0;
    int bayer = 2;                 // of the view: 1 RGGB, 2 BGGR
    float msl = 0, snr = 0;
    // wronski_merge: its noise model, the green white-balance gain the encoding multiplies back, the largest covariance
    // window (quad rows)
    float wr_alpha = 0, wr_beta = 0, wr_sg[3] = {1, 1, 1};   // Wronski merge: noise model, DNG row gains
    float wr_k_detail = 0, wr_k_denoise = 0;                 // Wronski merge: the k_detail / k_denoise used
    int wr_window_rows = 0;
    float sr_a[2] = {0, 0};        // SR merge: its two step lengths
    double resolve_share = -1;     // resolve: share of the image's tiles it ran on (-1: not run)
    double few_frame_share = -1;   // Few-Frame Clean-Up: share of the image it worked on (-1: not run)
    int learned_tiles = -1;        // Learned Robustness: tiles its network did (-1: not asked for)
    double learned_net_s = 0;      // seconds inside the network (overlapped with the device passes)
    std::string learned_note;      // why it did not run, or not everywhere
    int layout[6] = {0, 0, 0, 0, 0, 0};   // tw, th, tile, stride, ox, oy
    // seconds per stage: 0 read / view / pack / setup (LUT, unblocker), 1 alignment (wall, overlapped with 2),
    // 2 per-frame device passes (wait), 3 merge + denoise + final (bands), 4 DNG + preview + masks
    enum { kTSetup = 0, kTAlign, kTFrames, kTMerge, kTWrite, kTCount };
    double t[kTCount] = {0, 0, 0, 0, 0};
    double align_cpu = 0;          // summed aligner thread time
    double seconds = 0;
    std::vector<uint8_t> preview;  // PH x PW x 3 sRGB (the DNG preview)
    int PW = 0, PH = 0;
    std::vector<std::string> mask_files;
    size_t device_peak = 0;
    // debug log: the engine thread's steps in order (they add up to about `seconds`), the aligner's steps summed over its
    // threads, the thread count
    Prof61 steps, align_steps;
    int align_threads = 0;
    std::string device, diag;
};

// frames: decoded raw frames (sensor mosaic + metadata), burst order, frame 0 = the base frame; their pixels are
// released as they are packed. files: the frames' DNGs (for the output tags; may be empty).
bool run_mfm61(std::vector<RawFrame> &frames, const std::vector<std::string> &files, const EngineOptions &opt,
               MfmDevice61 &dev, EngineResult &res);
// the run as text for the debug log: size, steps, alignment, kernels, device memory (also after a failed run)
std::string engine_report(const EngineResult &res, const MfmDevice61 &dev);

}  // namespace mfm61
