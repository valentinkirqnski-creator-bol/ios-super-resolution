import AVFoundation
import Photos
import UIKit
import SwiftUI
import Combine
import ImageIO
import AudioToolbox
import CoreMotion
import CoreImage

/// Final save format after SR (DNG always produced; JPG is a tone-mapped export).
enum ExportFormat: String, CaseIterable, Identifiable, Codable {
    case dng
    case jpg

    var id: String { rawValue }

    var label: String {
        switch self {
        case .dng: return "DNG"
        case .jpg: return "JPG"
        }
    }
}

/// Back wide (1×), ultra-wide (0.5×), or front selfie camera.
enum CameraSelection: String, CaseIterable, Identifiable {
    case wide
    case ultraWide
    case telephoto
    case front

    var id: String { rawValue }

    var label: String {
        switch self {
        case .wide: return "1×"
        case .ultraWide: return "0.5×"
        case .telephoto: return "Tele"
        case .front: return "Front"
        }
    }
}

/// Lens/zoom mode for back-camera RAW capture (2× = center crop before SR).
enum LensZoomMode: Equatable {
    case ultraWide
    case wide1x
    case wide2x
    case telephoto

    var label: String {
        switch self {
        case .ultraWide: return "0.5×"
        case .wide1x: return "1×"
        case .wide2x: return "2×"
        case .telephoto: return "Tele"
        }
    }

}

/// Algorithm zoom/output size for the 1x wide camera.
enum OutputResolutionMode: String, CaseIterable, Identifiable {
    case native12mp
    case super48mp

    var id: String { rawValue }

    var label: String {
        switch self {
        case .native12mp: return "12MP"
        case .super48mp: return "48MP"
        }
    }

    var algorithmScale: Float {
        switch self {
        case .native12mp: return 1.0
        case .super48mp: return 2.0
        }
    }
}

/// Holds the C++ algorithm tuning parameters for live adjustments.
struct TuningParams: Equatable, Codable {
    // Match 460-main params.py
    var r_t: Float = 0.12
    var r_s1: Float = 2.0
    var r_s2: Float = 12.0
    var r_Mt: Float = 0.8
    // true = full-res FFT low-pass, false = 2x2 Bayer quad average at half res
    var alignment_grey_fft: Bool = true
    var hf_min_texture_snr: Float = 4.0
    var flow_regularize_aperture_ratio: Float = 0.15
    var flow_reject_1d_ambiguity_ratio: Float = 1.10
    var k_detail: Float = 0.17
    var k_denoise: Float = 1.0
    var k_stretch: Float = 3.0
    var k_shrink: Float = 1.0
    /// Merge-kernel structure tensor from 16 Bayer-green gradients (GCam's tensor) instead of 4.
    var kernel_tensor16: Bool = true
    /// Wronski raw-res robustness: Eq. 9's 5x5 minimum on the raw-resolution R.
    var wronski_raw_res_min: Bool = true
    /// Wronski path: GCam's x6 motion boost instead of the Mth motion prior.
    var wronski_motion_boost: Bool = false
    /// Wronski raw-res: Algorithm 6 literal noise correction (moving-frame sigma_p, lookup at mu_p).
    var wronski_alg6_moving_stats: Bool = true
    /// SRSR: the whole burst through the GCam 6.1 SABRE Metal pipeline (core/SRSRKernels.metal).
    var srsr_enabled: Bool = false
    var srsr_denoise: Bool = true
    var srsr_unblocker: Bool = false
    var srsr_align_overlap16: Bool = true
    /// RawLens engines (core/rawlens, Vulkan via MoltenVK): the whole burst through RawLens's MFSR or LK-R Lite.
    var rawlens_mfsr_enabled: Bool = false
    var rawlens_lkr_enabled: Bool = true
    /// Wronski et al. + Unblocker engine (core/wronski): the whole burst through the wronskietalplusunblocker port.
    var wronskietal_enabled: Bool = false
    var wronskietal_unblocker: Bool = true
    var wronskietal_edge_shift: Bool = true
    var wronskietal_gcam63_align: Bool = true
    // SABRE 6.3 robustness tuning (GCam 6.3.017 defaults; resetWronskiSabreTuning() restores them)
    var wronskietal_sabre_mult_rgb: Float = 0.15
    var wronskietal_sabre_mult_green: Float = 1.5
    var wronskietal_sabre_green_only_ratio: Float = 3.0
    var wronskietal_sabre_boost: Float = 6.0
    var wronskietal_sabre_boost_var_ratio: Float = 25.0
    var wronskietal_sabre_motion_factor: Float = 0.0001
    var wronskietal_sabre_unblocker_factor: Float = 0.0001
    var wronskietal_sabre_unblocker_scale: Float = 0.2
    var wronskietal_sabre_unblocker_offset: Float = 0.45
    var wronskietal_sabre_dilate_divisor: Float = 3.0
    /// GCam 6.3.017 SABRE, exact (core/gcam63/sabre): our bit-exact reproduction of Google Camera 6.3's SABRE merge on
    /// the GPU. Overrides every other merge engine. 1x = 12 MP merge, 2x = merge on the 2x grid (48 MP).
    var gcam63_sabre_enabled: Bool = false
    /// GCam-style masks (per-frame rejection / dilated weight, fraction of frames merged) beside the output.
    var gcam63_sabre_save_mask: Bool = false
    /// Robustness on (exact GCam) / off (no rejection: every frame merges with weight 1).
    var gcam63_robustness: Bool = true
    /// Robustness tuning, defaults = GCam 6.3.017 (constants, or x1 multipliers of per-shot values). A value equal to
    /// its default is sent as -1 = "GCam's own value", so the default path stays bit-exact.
    var gcam63_rob_mult_rgb: Float = 0.15
    var gcam63_rob_mult_green: Float = 1.5
    var gcam63_rob_green_ratio: Float = 3.0
    var gcam63_rob_boost: Float = 6.0
    var gcam63_rob_boost_var: Float = 25.0
    var gcam63_rob_motion_factor: Float = 0.0001
    var gcam63_rob_unb_factor: Float = 0.0001
    var gcam63_rob_unb_scale: Float = 0.2
    var gcam63_rob_unb_offset: Float = 0.45
    var gcam63_rob_dilate_div: Float = 3.0
    var gcam63_rob_noise_mult: Float = 1.0
    var gcam63_rob_wscale_mult: Float = 1.0
    mutating func resetGcam63RobustnessTuning() {
        gcam63_rob_mult_rgb = 0.15
        gcam63_rob_mult_green = 1.5
        gcam63_rob_green_ratio = 3.0
        gcam63_rob_boost = 6.0
        gcam63_rob_boost_var = 25.0
        gcam63_rob_motion_factor = 0.0001
        gcam63_rob_unb_factor = 0.0001
        gcam63_rob_unb_scale = 0.2
        gcam63_rob_unb_offset = 0.45
        gcam63_rob_dilate_div = 3.0
        gcam63_rob_noise_mult = 1.0
        gcam63_rob_wscale_mult = 1.0
    }
    /// "Robustness stress test": Google Camera 6.3's own alignment-corruption debug hook (CreateAlignTexture),
    /// reproduced exactly (core/gcam63/sabre/cpu/stress.h). p = fraction of tiles whose vector gets 64 x N(0,1)
    /// gray px, sigma = N(0,1) noise in gray px on every vector (Google's two flags, 1:1). SABRE then runs twice on
    /// the same corrupted flow: <stem>_stress_robustON.dng (robustness on) and <stem>_stress_robustOFF.dng.
    var gcam63_stress: Bool = false
    var gcam63_stress_p: Float = 0.2
    var gcam63_stress_sigma: Float = 1.0
    mutating func resetGcam63Stress() {
        gcam63_stress_p = 0.2
        gcam63_stress_sigma = 1.0
    }
    var gcam63RobustnessIsDefault: Bool {
        // arrays, not one long && chain (keeps the Swift type checker fast)
        let values: [Float] = [gcam63_rob_mult_rgb, gcam63_rob_mult_green, gcam63_rob_green_ratio, gcam63_rob_boost,
                               gcam63_rob_boost_var, gcam63_rob_motion_factor, gcam63_rob_unb_factor, gcam63_rob_unb_scale,
                               gcam63_rob_unb_offset, gcam63_rob_dilate_div, gcam63_rob_noise_mult, gcam63_rob_wscale_mult]
        let defaults: [Float] = [0.15, 1.5, 3.0, 6.0, 25.0, 0.0001, 0.0001, 0.2, 0.45, 3.0, 1.0, 1.0]
        return gcam63_robustness && values == defaults
    }
    mutating func resetWronskiSabreTuning() {
        wronskietal_sabre_mult_rgb = 0.15
        wronskietal_sabre_mult_green = 1.5
        wronskietal_sabre_green_only_ratio = 3.0
        wronskietal_sabre_boost = 6.0
        wronskietal_sabre_boost_var_ratio = 25.0
        wronskietal_sabre_motion_factor = 0.0001
        wronskietal_sabre_unblocker_factor = 0.0001
        wronskietal_sabre_unblocker_scale = 0.2
        wronskietal_sabre_unblocker_offset = 0.45
        wronskietal_sabre_dilate_divisor = 3.0
    }
    /// MFSR: RawLens's alignment + robustness, then FuzeFrame's Wronski kernel merge with these kernel parameters.
    var rawlens_mfsr_fuze_merge: Bool = true
    var rawlens_mfsr_k_detail: Float = 0.17
    var rawlens_mfsr_k_denoise: Float = 1.0
    /// MFSR alignment tile size: 0 = RawLens's SNR rule, else 16 / 32 / 64.
    var rawlens_mfsr_tile_size: Int = 0
    /// MFSR Wronski merge: minimum kernel width (std, sensor px) and colour-difference merge.
    var rawlens_mfsr_sigma_floor: Float = 0.6
    var rawlens_mfsr_colour_diff: Bool = true
    /// Coarse gradient-overlay frame gate (drop rotated / parallax frames).
    var frame_drop_enabled: Bool = false
    var frame_drop_radius: Int = 9
    var frame_drop_tile_score: Float = 0.7
    var frame_drop_max_bad_pct: Float = 0
    var frame_drop_min_frames: Int = 2
    var snr_auto_tune: Bool = false
    var alignment_tile_size: Int = 16
    /// Offset (-5...+5) applied to the coarsest pyramid level's block-match search radius.
    var coarsest_search_radius_delta: Int = 0
    /// Coarsest search radius fixed at +-4 (the offset above is ignored while on).
    var coarsest_search_radius_fixed4: Bool = false
    var global_prealignment_enabled: Bool = false
    /// Off: keeps frame 0 as the merge base, which lets the pre-alignment run
    /// inside the analysis loop instead of as a separate decode pass.
    var global_prealignment_choose_reference: Bool = false
    var global_prealignment_rotation_range_deg: Float = 0.0
    var global_prealignment_rotation_step_deg: Float = 0.25
    var global_prealignment_max_shift: Int = 24
    /// Off merges every frame at full weight everywhere. Diagnostic: it shows
    /// what the alignment actually produced, with no mask hiding the errors.
    var robustness_enabled: Bool = true
    var robustness_save_mask: Bool = false
    /// Per-frame structure-tensor map (reference included), saved to Photos.
    var structure_map_save: Bool = false
    /// Consensus refiner NN (core/cref.h): refines the Wronski / GCam mask using the other frames.
    var cref_enabled: Bool = false
    /// Demosaiced-reference fallback (core/ref_demosaic.h): where every comparison frame
    /// is rejected, blend the reference toward its own edge-directed demosaic.
    /// HF-artifact NN (core/hfnn.h): replaces HF artifact rejection (exclusive); no second alignment.
    var hfnn_enabled: Bool = false
    /// Fusion NN (core/fusion_nn.h): learned per-frame merge weights replace the Wronski mask.
    var fusion_nn_enabled: Bool = false
    var hfnn_gate: Float = 0.35
    var hfnn_strictness: Float = 0
    /// Misalignment-artifact NN (core/mann.h): irregular-flow tiles only; replaces HF rejection,
    /// the HF NN and the SABRE Unblocker (exclusive); no second alignment.
    var mann_enabled: Bool = false
    var mann_gate: Float = 1.0
    var mann_strictness: Float = 0
    /// Forward-backward flow confidence (core/fb_confidence.h): multiplies the mask by exp(-e^2/2tau^2).
    var fb_conf_enabled: Bool = false
    var fb_conf_full: Bool = false
    var fb_conf_tau_px: Float = 0.75
    var fb_conf_subdiv: Int = 4
    var fb_consensus_enabled: Bool = false
    var fb_consensus_tau_px: Float = 0.75
    var fb_conf_along_edges: Bool = false
    var ref_demosaic_fallback: Bool = false
    /// Reference share of a pixel's merge weight where the blend starts / is complete.
    var ref_demosaic_share_lo: Float = 0.5
    var ref_demosaic_share_hi: Float = 0.9
    /// Codec for the output DNG image strip. Every option is lossless -- the
    /// decoded 16-bit samples are identical to the bit -- so this trades file
    /// size against write cost, never quality.
    ///   0 = none (Compression 1), 292.6MB on a 48MP merge
    ///   1 = lossless JPEG (Compression 7), 172.6MB, encodes on all cores
    ///   2 = Deflate (Compression 8), 256.8MB, single-threaded
    var dng_codec: Int = 1
    /// Store the output DNG un-white-balanced (real AsShotNeutral) so editors
    /// keep the sensor's full highlight headroom (~1 stop of R/B).
    var dng_store_unwhitened: Bool = true
    /// 0 = pick the cheaper merge architecture by working-set size, 1 = always
    /// band, 2 = always merge online. Online keeps memory flat in frame count
    /// but its accumulator scales with output pixels, so it is not always the
    /// smaller of the two.
    /// 0 = pick by working-set size, 1 = band, 2 = force online. Banded is the
    /// default now that every frame stays GPU-resident: the fused band kernel
    /// keeps num/den in registers, so it needs one 22.5MB output buffer where
    /// online needs a 1.17GB accumulator at 48MP -- and the frames it holds
    /// instead are ones the analysis already produced.
    var merge_arch: Int32 = 1   // banded + fused
    /// Adapt the enlargement to the merged frame count instead of the
    /// reference implementation's step. Off reproduces the reference exactly.
    /// Run ICA after block matching on every pyramid level, as the reference
    /// implementation does, instead of only on the finest. Half-res 2x2 grey
    /// only -- the full-res FFT path is unaffected either way.
    /// Extend the above to the full-res FFT grey. Without it that path feeds
    /// integer-only flow into a finest level whose search radius is 1, so the
    /// correction budget is already spent when level 0 starts. Costs roughly
    /// +120MB at 12MP, because the reference gradient cache goes resident.
    /// Match the alignment stage to Handheld-Multi-Frame-Super-Resolution-1.4:
    /// finest search radius -> 1, bilinear inter-level flow upscale (not the 460
    /// three-candidate re-match), and per-level ICA on the FFT grey. Off keeps
    /// the 460-derived behaviour. Algorithm parity, not bit parity.
    /// Default false: run the 460-main alignment (single finest-level ICA +
    /// three-candidate flow upscale), not 1.4's per-level ICA + bilinear upscale.
    var align_match_14: Bool = false
    /// Per-tile affine motion model. Fits a local affine (translation + flow
    /// Jacobian) per tile so rotation/yaw/pitch/smooth-parallax warp correctly
    /// within the tile instead of by one constant vector. Experimental, off by
    /// default. Applies on the resident (fused) merge path.
    var affine_flow_enabled: Bool = false
    /// Global homography warp-then-refine for large camera roll / global
    /// perspective: estimate one homography per comparison frame, warp it into
    /// the reference before alignment, compose back at merge time. Experimental,
    /// off by default. Helps large roll; does not fix parallax/moving objects.
    var global_homography_enabled: Bool = false
    /// ImageStackAlignator-style global pre-alignment (FFT phase-correlation
    /// rotation+shift scan) with a sub-pixel rigid Lucas-Kanade refine. Warps
    /// each comparison frame into the reference before block matching. Off by default.
    var isa_prealign_enabled: Bool = false
    var isa_prealign_rot_range_deg: Float = 3.0
    var isa_prealign_refine_dim: Int = 384
    /// Overlapping tiles for alignment (IPOL author's suggestion): after the
    /// normal align, re-measure the finest flow on a stride-Ts/2 grid (2x tiles,
    /// 50% overlap), each cell block-matched on its own Ts window. Captures
    /// motion that varies inside a 16px tile instead of averaging it. Runs on
    /// CPU for both align backends. Off by default.
    /// Local search radius (grey px) for the overlapping re-measurement.
    /// Render the robustness guide as a real display RGB before d/sigma: keep
    /// white balance, apply the camera->sRGB matrix, and a transfer curve. Makes
    /// the colour distance separate true mismatches from noise. Run with the
    /// noise model off (the LUT is calibrated in the sqrt-raw guide domain).
    /// Build the robustness guide as display RGB instead of sensor space:
    /// white balance kept, camera->sRGB matrix, IEC sRGB curve. One switch and
    /// one code path, separate from the three guide_* flags below, which it
    /// overrides while on.
    ///
    /// The colour distance is then measured between two pictures rather than
    /// two sets of sensor readings, so a genuine colour mismatch separates from
    /// noise. The cost is that the noise curves are calibrated in the sqrt-raw
    /// guide domain and no longer describe this guide, so r_t wants its own
    /// tuning here (or run with the noise model off).
    /// How a coarse pyramid level seeds the next finer one.
    ///
    /// ON: the paper's content-aware upsample -- three coarse candidates (the
    /// nearest tile plus the next-nearest in each dimension), each re-checked
    /// against the image, lowest L1 residual wins. OFF: plain bilinear resize.
    ///
    /// Forced OFF by align_match_14, which is what 1.4 does.
    /// Default true: 460-main uses the three-candidate content-aware upscale.
    var flow_upsample_candidates: Bool = true
    /// HDR+ sub-pixel block matching: after each pyramid level's integer search,
    /// fit a quadratic to the 3x3 cost neighbourhood and move to its analytic
    /// minimum (L2 levels only, PD + range safeguards). Removes the ±0.5 px
    /// quantisation before the upsample factor multiplies it between levels.
    var bm_subpixel_enabled: Bool = false
    /// Fresh per-level Lucas-Kanade: refine every pyramid level's block-match
    /// translations by 3 Gauss-Newton iterations against that level's pixels,
    /// with a per-tile accept gate (never worse than the seed). Polishes the
    /// seed BEFORE the upsample factor multiplies its error between levels.
    var lk_every_level_enabled: Bool = false
    /// Half-tile final refinement: subdivide the finished flow 2x2 (children
    /// seeded from the per-tile affine model, parent flow statistics carried so
    /// the mask's priors don't inflate), then a gated LK polish per child; the
    /// mask and merge consume the flow at half the tile size. Targets motion
    /// DISCONTINUITIES (subject/depth boundaries) one tile model can't follow.
    var halftile_refine_enabled: Bool = false
    /// Target tile size for the refined flow: 0 = ts/2 (one level, the original),
    /// 8 or 4 = absolute target (the core derives the levels from the actual
    /// alignment tile size, so ts=4 is ts=4 at any tile size incl. Auto). A finer
    /// tile lattice at full resolution, without dense per-pixel waviness.
    var halftile_refine_target_ts: Int = 0
    /// Dense per-pixel optical flow: refine the finalized tile/affine/half-tile
    /// flow to one vector per grey pixel (windowed Lucas-Kanade, eigenvalue- and
    /// accept-gated vs the seed). The finest motion representation; resolves
    /// within-tile and discontinuous motion the coarser models can't. CPU
    /// merge/robustness consume it (the Metal merge/robustness dense twin is a
    /// later build), off by default.
    var dense_flow_enabled: Bool = false
    /// Feature-metric alignment refinement: a tiny learned CNN maps the greys to
    /// feature planes and a per-tile affine Lucas-Kanade refines the flow on those
    /// features (core/feat_metric.cpp). Scene-aware; measured +16–37% alignment
    /// accuracy over classical on held-out real bursts, rotation-safe. Produces
    /// the same dense field as dense_flow (wins when both on). Host-side like
    /// dense, off by default.
    var feat_metric_refine_enabled: Bool = false
    /// One toggle: half-res decimate alignment + dense per-pixel flow. Forces the
    /// Bayer-decimate (half-res) alignment grey and refines the plain block-match
    /// tile vectors (no affine) to one vector per grey pixel with 3 LK iterations.
    var decimate_dense_align_enabled: Bool = false
    var real_rgb_guide: Bool = false
    var guide_white_balance: Bool = false
    var guide_color_matrix: Bool = false
    /// -1 auto (follow sqrt guide), 0 none, 1 sqrt, 2 gamma, 3 srgb.
    /// Default 0 (none/linear): 460-main's guide is linear raw, no VST.
    var guide_curve: Int = 0   // None (460 linear guide)
    /// Per-pixel motion scale s (Wronski's per-pixel M): sample s bilinearly per
    /// pixel instead of one value per 16px tile, removing the tile-block R the
    /// paper never had. Off by default.
    /// Geometry-aware rejection: drop pixels where the per-tile translation is a
    /// poor model of local motion (flow-gradient × offset, weighted by |∇I|).
    /// Cleans rotation tile-ghosts by rejecting the worst pixels (they fall back
    /// to the reference); inert under one-direction motion. A hiding fix — it
    /// trades some burst samples for artifact-free output.
    /// Default false: 460-main has no geometry rejection. Users can re-enable it
    /// in Settings (Geometry Rejection) to trade burst samples for fewer ghosts.
    var motion_geom_reject_enabled: Bool = false
    /// ISA per-channel robustness: a separate Wronski mask per guide R/G/B channel
    /// (reference-only statistics, per-channel Wiener shrink), instead of one scalar
    /// mask summed across channels. Only has effect with the Bayer (3-channel) guide;
    /// a no-op on the grey guide. Default false = 460-main's single cross-channel mask.
    var robustness_per_channel: Bool = false
    /// GCam-form robustness (reverse-engineered behaviour, original math): contrast-
    /// normalized + aliasing-tolerant + Wiener weight with a flow-irregularity
    /// strictness boost. Measured to catch ~58% of visible ghosts at ~0% aliasing
    /// over-rejection (vs ~1% baseline); ceiling 58% (subtle sub-pixel band needs
    /// flow/consensus). Runs on the CPU raw-res path; UNVERIFIED on device. Off by default.
    var robustness_gcam_enabled: Bool = false
    /// GCam-form robustness constants (all A/B-tunable on device; Pixel's own
    /// values are sensor-calibrated and don't transfer, so these are starting
    /// points). mult = overall strictness; thresh = dead-zone width (distance <
    /// thresh -> R=1); boost = extra strictness in irregular+textured tiles;
    /// tex_gate = boost only where sqrt ref std > this * noise std; irr_gate =
    /// boost only where per-tile flow irregularity exceeds this (raw px);
    /// green_k = green-difference aliasing tolerance (0 = off); dilate_soft =
    /// soft 5x5 dilation (1 = hard Eq.9 min, <1 softens the rejection spread).
    var gcam_mult: Float = 1.0
    var gcam_thresh: Float = 0.5
    var gcam_boost: Float = 8.0
    var gcam_tex_gate: Float = 1.5
    var gcam_irr_gate: Float = 0.5
    var gcam_green_k: Float = 0.0
    var gcam_dilate_soft: Float = 1.0
    // GCam SABRE exact path (SABRE_robustness_exact_instructions.md). Active
    // whenever robustness_gcam_enabled is on: it replaces the older gcam knobs
    // above (which go inert). Defaults are GCam's measured constants.
    var gcam_sabre_green_factor: Float = 3.0
    var gcam_sabre_clip_point: Float = 1.0
    var gcam_sabre_k_rgb: Float = 0.0898866
    var gcam_sabre_k_green: Float = 0.211665
    /// Robustness-operator noise scale (§3.6). 0 = match the measured device
    /// (noise-blind, most aggressive); 1 = the paper's full noise subtraction.
    var gcam_sabre_rob_noise: Float = 0.0
    var gcam_sabre_mult_rgb: Float = 0.07
    var gcam_sabre_mult_green: Float = 0.35
    var gcam_sabre_boost: Float = 6.0
    var gcam_sabre_boost_var_mult: Float = 25.0
    var gcam_sabre_motion_thresh: Float = 1.9236641e-4
    var gcam_sabre_dilate_deadzone: Float = 0.2
    var gcam_sabre_dilate_div: Float = 2.0
    /// Run the §5 operator on the Metal GPU kernel (rob_gcam_sabre) instead of the
    /// CPU reference. Guides are still built on the host and §7 dilation runs on the
    /// CPU; only the per-pixel loop moves to the GPU. Falls back to CPU if the kernel
    /// is unavailable. Off by default — the kernel is unverified until a device build.
    var gcam_sabre_gpu: Bool = true
    var gcam_sabre_gpu_guide: Bool = true
    // DEFAULT ON: gcam stats are upsampled+warped to input-frame res; R + §7 run there.
    var gcam_sabre_raw_res: Bool = true
    var gcam_sabre_dilate_guide_equiv: Bool = true
    var gcam_save_reference: Bool = false
    /// GCam mode: request optical image stabilization (OIS) for every burst frame.
    var gcam_burst_ois: Bool = false
    var gcam_sabre_bilinear_upscale: Bool = false
    var gcam_sabre_min5x5: Bool = false
    /// Size n of the gcam hard ComputeLocalMin window (n x n). 5 = paper's 5x5.
    var gcam_sabre_min_window: Int = 5
    /// Compute R + the 5x5 at the merge-output (48MP) grid. Mutually exclusive with raw-res.
    var gcam_sabre_merge_res: Bool = false
    /// Build the Monte-Carlo noise model from the DNG NoiseProfile and apply it
    /// (guide green-only gate + operator noise subtraction, §3-§6). Off = device
    /// noise-blind (the reconstructed affine stand-in). Requires the GCam toggle.
    var gcam_sabre_noise_model: Bool = false
    /// §7: dilate AND 2× downsample the mask like GCam (coarser/blockier), then
    /// upsample back for our merge. true = byte-for-byte GCam. false = keep the mask
    /// at full guide resolution (finer, sharper boundaries).
    // DEFAULT OFF: the real DilateMask shader is a same-res 5x5 dilate (no 2x downsample).
    var gcam_sabre_dilate_2x: Bool = false
    /// GCam REJECTION_ONLY: on EVERY path, sample ref+comp with the sharper biquadratic
    /// (SampleBiquadraticAbsolute) + the biquadratic kFilterVarianceScale pair instead of
    /// the cubic B-spline (SampleBicubicAbsolute) + bicubic pair. Off = the exact
    /// non-REJECTION_ONLY (#else) match.
    var gcam_sabre_rejection_only: Bool = false
    /// Bilinear motion field: per-tile flow interpolated between tile centres, fetched
    /// by both the merge and the gcam robustness mask. Off by default (both nearest).
    var gcam_sabre_flow_bilinear: Bool = false
    /// GCam add-on: multiply the mask by a reference-vs-comparison structure-tensor match.
    var gcam_structure_match: Bool = false
    /// SABRE Unblocker (GCam path; exclusive with HF artifact rejection). Defaults 8.0 / 0.15 make it act
    /// (GCam's build constants 0.2 / 0.45 are inert: m never exceeds 0.265).
    var gcam_unblocker_enabled: Bool = false
    var gcam_unblocker_scale: Float = 8.0
    var gcam_unblocker_offset: Float = 0.15
    var gcam_structure_tau_strength: Float = 0.7
    var gcam_structure_tau_angle: Float = 0.35
    var gcam_structure_noise_k: Float = 1.0
    var gcam_structure_min_window: Int = 3
    /// GCam ComputeGuideImage o_gauss_cov: build the MERGE kernel from the GCam structure
    /// tensor (ConstructGaussianCovariance) instead of estimate_kernels. Opt-in, merge-
    /// critical; the six covariance constants default to the realshot2 2x-SRZ capture
    /// (per-shot in GCam, so re-tune for a different zoom/ISO).
    var gcam_sabre_kernel: Bool = false
    /// Offset-unit / size calibration for the GCam kernel (P = ln2 * scale * rr).
    var gcam_cov_scale: Float = 1.0
    /// kFilterVarianceScale (Config::gcam_filter_var_scale). 1.0 = off; GCam's
    /// literal RGB value is 0.090. Defaulted off because our variances are already
    /// measured on the filtered guide (see the Config comment).
    var gcam_filter_var_scale: Float = 1.0
    /// Paper-exact robustness upsampling (SIGGRAPH 2019 step 3): compute R at the
    /// half-res guide resolution and bilinearly upsample it to the merge grid,
    /// instead of our default full-resolution R with a nearest upsample. Off by
    /// default; for A/B against the default. May soften the mask / re-admit faint
    /// edge ghosts (we moved to full-res R for a measured dB gain).
    var robustness_guide_res_bilinear: Bool = false
    /// Bilinearly sample the robustness mask R in the merge (instead of the
    /// default nearest/round fetch) — the paper's "bilinearly upsampled to the
    /// merge grid" at fetch time. Softens the 0↔1 rejection boundary; on our
    /// full-res mask this was measured to re-admit faint ghosts at rejection
    /// edges, so it is off by default. For A/B.
    var merge_robustness_bilinear: Bool = false
    /// Sample the half-res guide stats with a cubic B-spline (SABRE SampleBicubic)
    /// instead of our Dodgson quadratic when warping them for the robustness
    /// comparison. Smoother/blurrier sub-pixel sampling; applied to ref and comp
    /// alike. The paper uses Dodgson, so this is a SABRE divergence; off by
    /// default. A sampling-smoothness choice — does not reject sub-pixel ghosts.
    var robustness_bicubic_guide: Bool = false
    /// Perceptual-space robustness: compute the mask's local std and colour distance
    /// on sqrt(max(x,0)) of the guide — the variance-stabilizing / perceptual
    /// transform for the Poisson-Gaussian sensor — with a matching sqrt-space noise
    /// term, so one threshold means one perceptual / one-sigma error at every
    /// brightness (shadows included). Off by default.
    var robustness_perceptual_sqrt: Bool = false
    /// High-frequency artifact rejection (Wronski et al.): force R=0 where the
    /// reference patch is almost entirely high-frequency (a low-pass destroys most
    /// of its local variance, loss > hf_variance_loss_threshold) AND the local flow
    /// field is irregular (the r_Mt motion-prior test). Block matching cannot
    /// resolve repetitive fine texture (the aperture problem), so it locks onto the
    /// wrong period and produces blocky ghosts; both conditions together catch that
    /// while sparing cleanly-tracked detail (hair, fur) and noisy flats. Off by
    /// default — it changes which pixels merge.
    var hf_artifact_removal_enabled: Bool = false
    /// loss = 1 - variance_lowpass / variance_original, both noise-corrected; above
    /// this a patch counts as high-frequency. Reference points: flat wall ~0.04,
    /// face ~0.19, brick ~0.83, checkerboard ~0.92.
    var hf_variance_loss_threshold: Float = 0.75
    /// Forward-backward consistency check in alignment: align comp->ref as well as
    /// ref->comp, and where the round-trip disagrees (a blunder: bad block match,
    /// occlusion, repeated-pattern lock) replace the tile's flow with the median of
    /// its consistent neighbours. Improves the optical flow itself, not a merge
    /// weight. ~2x alignment cost. Off by default.
    /// Gyro-seeded global pre-alignment (IMU sensor fusion). When on, the app
    /// integrates the gyroscope between frame timestamps and feeds a per-frame
    /// rigid seed to the global pre-align, in place of the image FFT angle scan.
    /// Scene-independent, so it works where image estimation fails. Off by default;
    /// requires the capture-side gyro (CMMotionManager) to produce a seed.
    var gyro_prealign_enabled: Bool = false
    var flow_fb_consistency_enabled: Bool = false
    /// FB gate e_FB^2 > alpha*(|F|^2+|B|^2) + beta (beta in grey-px^2). Lower = stricter
    /// (flags more). Defaults keep sub-pixel offsets safe, flag ~>1.5px contradictions.
    var flow_fb_alpha: Float = 0.05
    var flow_fb_beta: Float = 1.0
    /// Multi-frame trajectory consensus (Cheng et al., doi:10.1038/nmeth.2472).
    /// Measures the adjacent-frame ("chain") shifts in addition to each frame's
    /// direct shift to the reference and robustly solves each tile's trajectory,
    /// so a block-match blunder (repeated-pattern mis-lock, occlusion) is out-voted
    /// and corrected while parallax -- consistent across the direct and chained
    /// paths -- is preserved. Costs an extra coarse pass over the burst. Off by
    /// default; changes the displacement field.
    var flow_consensus_enabled: Bool = false
    /// A tile's refined flow is replaced by the consensus only when the two disagree
    /// by more than this (grey px) -- a blunder, not a sub-pixel refinement.
    var flow_consensus_reject_px: Float = 3.0
    /// |∇I|·|E| threshold (intensity units). Must be LOW to reject anything:
    /// ~0.02 rejects ~15%, 0.03 ~10%, 0.06 ~3% (near-inert). Lower = cleaner but
    /// drops more burst samples.
    var motion_geom_reject_threshold: Float = 0.0045
    /// Exposure-invariant geometry rejection: weight the within-tile error by
    /// contrast (∇g/g, noise-floor-subtracted) instead of absolute gradient, so
    /// misalignments are caught equally in bright and low light. Uses the
    /// relative threshold below.
    var motion_geom_relative: Bool = false
    var motion_geom_noise_floor_mult: Float = 1.5
    var motion_geom_reject_threshold_relative: Float = 0.04
    // Edge-misalignment rejection: attenuates only edges where the two frames
    // actually disagree (measured normal shift / genuine double). Aligned edges
    // kept at full weight. See Config::edge_misalign_*.
    var edge_misalign_enabled: Bool = false
    var edge_misalign_edge_snr: Float = 4.0
    var edge_misalign_radius: Int = 3
    var edge_misalign_shift_z: Float = 2.0
    var edge_misalign_ghost_z: Float = 3.0
    var edge_misalign_min_conf: Float = 0.0
    /// Route alignment through the bundled PWCNet Core ML model instead of
    /// the classical block-matching pyramid, feeding the result into the
    /// same robustness/merge math either way. Falls back to the classical
    /// path per-frame if the model isn't bundled or fails to load.
    /// ImageStackAlignator's rule for unreliable block matches: when a
    /// tile's best and second-best costs are near-tied (flat patch, aperture,
    /// repetition -- no precise shift determinable), apply NO shift and keep
    /// the seed from the coarser level / global estimate, instead of
    /// trusting a match indistinguishable from noise. Acts on the flow
    /// itself, unlike the s1 demotion, which is inert under rotation where
    /// every tile is on s1 already. Off by default -- A/B before adopting.
    var align_ambiguous_fallback_enabled: Bool = false
    /// Drop a comparison frame that can't be aligned (confidence = fraction of
    /// mask confidently accepted; below the threshold the frame is skipped).
    /// Reuses the existing mask pass; removes merge work, no added RAM/GPU.
    var frame_discard_enabled: Bool = false
    var frame_discard_min_fraction: Float = 0.25
    /// Debug: zero the noise model as read by the robustness mask ONLY.
    /// R is then scored from the raw measured local variance and the raw
    /// (unshrunk) pixel difference. SNR auto-tune, the alignment tile size
    /// and kernel estimation are unaffected -- the gate lives on the mask's
    /// own curve builds, not the shared noise accessors.
    var debug_noise_model_disabled: Bool = false
    /// Sample the per-tile flow bilinearly between tile centres everywhere it
    /// is consumed, instead of taking the containing tile's vector.
    // Default false = 1.4 / HDR+ parity: consume the flow (and the robustness
    // map) NEAREST-per-tile so R grades the tile-constant warp and can reject
    // rotation misalignment. Bilinear smooths the warp so R can't reject it.
    /// Merge-kernel selection law. true = 'linear' (Python 1.4 default, a
    /// continuous anisotropy ramp); false = 'hard_threshold' (460-main, snap
    /// past A=1.95). They coincide at A==1 and A==2 and differ only for
    /// moderately anisotropic tiles. Default true = 1.4 parity.
    var kernel_selection_linear: Bool = true
    /// Computes d^2/sigma^2/R at RAW resolution (Dodgson-quadratic upscale +
    /// flow-warp of the guide-resolution local stats) instead of directly at
    /// guide resolution, which this port otherwise does. The statistics stay
    /// half-resolution either way -- what changes is where the ratio is
    /// evaluated and where the local-min runs: at raw resolution the min is
    /// a double 5x5 (= 9x9 raw), keeping the paper's ~10x10-raw physical
    /// margin while the rejection boundary lands at raw-pixel precision. Only takes effect when "Alignment Grey:
    /// FFT" below is OFF (Decimate) -- that path's flow is already coarser
    /// than FFT's, so the guide-resolution mask on top compounds two sources
    /// of lost precision. ~4x the pixel count for the mask.
    var use_neural_robustness: Bool = false
    /// Learned REFINEMENT of the analytic mask -- a different network with the
    /// opposite relationship to it from use_neural_robustness above. That one
    /// replaces Wronski Eq. 5-9; this one keeps it authoritative and may only
    /// multiply its output down, by at most refine_max_reduction, and leaves
    /// anything inside refine_deadzone bit-identical. Targets the residual
    /// sub-pixel misalignment that one flow vector per tile leaves under
    /// rotation and parallax, which d^2/sigma^2 scores as MORE trustworthy
    /// rather than less. Off by default; falls back to leaving R untouched if
    /// the model is missing. See tools/rob_refine.
    var robustness_refine_nn_enabled: Bool = false
    /// Build-105 "new" darken-only NN mask refiner (tools/nn_mask_refine): a
    /// tiny 9-feature net trained on synthetic bursts with corrupted alignment
    /// vectors; +6.4% merged-MSE on held-out synthetic. Needs the multi-frame
    /// consensus pre-pass. CPU/harness path today; device Metal apply pending.
    var rob_mask_nn_enabled: Bool = false
    /// tools/robust_nn (v21 weights): learned refinement of the analytic robustness
    /// mask (R = sigmoid(logit(R0) + delta)), one fused Metal kernel. Off by default.
    var robust_nn_enabled: Bool = false
    /// Match every frame's brightness to the reference before alignment / masking / merging, from each frame's
    /// exposure metadata (shutter x ISO); locked bursts are untouched. On by default.
    var exposure_match_enabled: Bool = true
    /// Content-aware pixel net v39 (opt-in, on top of robust_nn_enabled; the v15 kernels over a frozen v21 base):
    /// sees the pixels, ~3x the mask step's GPU time and ~25 MB of band buffers on a 12 MP burst; falls back to v21
    /// if it cannot run.
    var robust_nn_v15_enabled: Bool = false
    /// robust_nn output: R below this -> exactly 0 (rejected). v14/v17/v21/v22 default 0.20.
    /// Stored under new keys (…_v14) so a value saved by an earlier build cannot override the new default.
    var robust_nn_reject_below: Float = 0.20
    /// robust_nn output: R above this -> exactly 1 (fully trusted). v14/v17/v21/v22 default 0.90.
    var robust_nn_accept_above: Float = 0.90
    /// kappa: the most weight the network may take from any one pixel.
    var robustness_refine_max_reduction: Float = 1.0
    /// Below this much predicted reduction the pixel is passed through exactly
    /// as the analytic mask produced it, so the stage stays a sparse
    /// correction. 0.2 is measured: it moves 3% of the frame and captures 77%
    /// of the available merge-error improvement (see types.h for the sweep).
    var robustness_refine_deadzone: Float = 0.05
    /// FALSE. It is now a Settings toggle, so its stored value is what the user
    /// sees; defaulting it to true while the gate also demands the decimate grey
    /// made it read "on" while being inert, which is worse than off.
    ///
    /// 460-parity: false also makes robustness_fft_guide_active() false, so the
    /// robustness guide is the half-res 3-channel RGB Bayer guide 460-main uses
    /// (compute_guide_image) on every path. The Metal robustness backend already
    /// builds that guide unconditionally, so this does not change device output;
    /// it aligns the CPU/reference path and the config flags with what ships.
    var robustness_raw_resolution_enabled: Bool = false
    // HDR JPG finish (core/finish_hdr.cpp), the render behind the JPG export and
    // the DNG's Photos preview. Defaults mirror FinishHdrParams; keep them in
    // step or Settings will show one value and the render use another.
    //
    // Fraction of sampled pixels the render puts on pure black -- the black
    // level. A percentile rather than a fixed offset, so one setting behaves the
    // same on a flat scene and a contrasty one; the subtraction is still capped
    // by display_black_max so a low-key shot cannot have its shadows crushed.
    var hdr_black_percentile: Float = 0.050
    // Saturation boost weighted (1 - sat)^2 toward muted colours and faded out in
    // the brightest tones, so it lifts the picture without re-saturating a
    // highlight.
    var hdr_vibrance: Float = 0.50

    // JPEG/preview rendering (core/render_isp.cpp). Defaults mirror the C++
    // exactly; they were tuned against real DNG/reference pairs, so changing one
    // here without changing the other silently splits the two.
    var jpeg_match_python14: Bool = false
    var isp_enabled: Bool = true
    var isp_exposure_ev: Float = 0.0
    var isp_highlight_knee: Float = 0.90   // highlight recovery
    var isp_local_strength: Float = 0.75
    var isp_highlight: Float = 0.02        // highlight rolloff
    var isp_shadow: Float = 0.86           // shadow lift
    var isp_black_point: Float = 0.065
    var isp_warmth: Float = 0.05
    var isp_colour_strength: Float = 1.0
    var isp_contrast: Float = 0.55
    var isp_vibrance: Float = 0.50
    /// Chroma noise reduction. Luma is preserved exactly, so this cannot
    /// soften detail -- only fine colour variation.
    var isp_chroma_denoise: Float = 0.0
    var isp_chroma_radius: Float = 12.0
    var isp_saturation: Float = 1.0
    var isp_local_contrast: Float = 0.20
    var isp_skin_protect: Bool = true

    /// App defaults — also applied by the settings Reset button.
    static let appDefaults = TuningParams()

    /// Legacy name used by the Reset button.
    static let ghostReductionPreset = TuningParams.appDefaults

    enum CodingKeys: String, CodingKey {
        case r_t, r_s1, r_s2, r_Mt
        case alignment_grey_fft
        case hf_min_texture_snr
        case flow_regularize_aperture_ratio
        case flow_reject_1d_ambiguity_ratio
        case k_detail, k_denoise, k_stretch, k_shrink, kernel_tensor16, wronski_raw_res_min, wronski_motion_boost, wronski_alg6_moving_stats,
             srsr_enabled, srsr_denoise, srsr_unblocker, srsr_align_overlap16,
             rawlens_mfsr_enabled, rawlens_lkr_enabled, wronskietal_enabled, wronskietal_unblocker, wronskietal_edge_shift, wronskietal_gcam63_align, wronskietal_sabre_mult_rgb, wronskietal_sabre_mult_green, wronskietal_sabre_green_only_ratio, wronskietal_sabre_boost, wronskietal_sabre_boost_var_ratio, wronskietal_sabre_motion_factor, wronskietal_sabre_unblocker_factor, wronskietal_sabre_unblocker_scale, wronskietal_sabre_unblocker_offset, wronskietal_sabre_dilate_divisor, gcam63_sabre_enabled, gcam63_sabre_save_mask, gcam63_robustness, gcam63_rob_mult_rgb, gcam63_rob_mult_green, gcam63_rob_green_ratio, gcam63_rob_boost, gcam63_rob_boost_var, gcam63_rob_motion_factor, gcam63_rob_unb_factor, gcam63_rob_unb_scale, gcam63_rob_unb_offset, gcam63_rob_dilate_div, gcam63_rob_noise_mult, gcam63_rob_wscale_mult, gcam63_stress, gcam63_stress_p, gcam63_stress_sigma, rawlens_mfsr_fuze_merge, rawlens_mfsr_k_detail, rawlens_mfsr_k_denoise,
             rawlens_mfsr_tile_size, rawlens_mfsr_sigma_floor, rawlens_mfsr_colour_diff
        case frame_drop_enabled, frame_drop_radius, frame_drop_tile_score, frame_drop_max_bad_pct, frame_drop_min_frames
        case snr_auto_tune, alignment_tile_size, coarsest_search_radius_delta, coarsest_search_radius_fixed4
        case global_prealignment_enabled, global_prealignment_choose_reference
        case global_prealignment_rotation_range_deg, global_prealignment_rotation_step_deg
        case global_prealignment_max_shift
        case robustness_enabled, robustness_save_mask, structure_map_save, cref_enabled
        case ref_demosaic_fallback, ref_demosaic_share_lo, ref_demosaic_share_hi
        case hfnn_enabled, hfnn_gate, hfnn_strictness
        case fusion_nn_enabled
        case mann_enabled, mann_gate, mann_strictness
        case fb_conf_enabled, fb_conf_full, fb_conf_tau_px, fb_conf_subdiv
        case fb_consensus_enabled, fb_consensus_tau_px, fb_conf_along_edges
        case dng_codec, dng_store_unwhitened
        case merge_arch
        case align_match_14
        case affine_flow_enabled
        case global_homography_enabled
        case isa_prealign_enabled, isa_prealign_rot_range_deg, isa_prealign_refine_dim
        case guide_white_balance, guide_color_matrix, guide_curve
        case real_rgb_guide, flow_upsample_candidates
        case bm_subpixel_enabled, lk_every_level_enabled, halftile_refine_enabled, halftile_refine_target_ts
        case dense_flow_enabled
        case feat_metric_refine_enabled
        case decimate_dense_align_enabled
        case robustness_per_channel, robustness_gcam_enabled
        case gcam_mult, gcam_thresh, gcam_boost, gcam_tex_gate, gcam_irr_gate, gcam_green_k, gcam_dilate_soft, gcam_filter_var_scale
        case gcam_sabre_green_factor, gcam_sabre_clip_point, gcam_sabre_k_rgb, gcam_sabre_k_green, gcam_sabre_rob_noise
        case gcam_sabre_mult_rgb, gcam_sabre_mult_green, gcam_sabre_boost, gcam_sabre_boost_var_mult, gcam_sabre_motion_thresh
        case gcam_sabre_gpu_guide = "gcam_sabre_gpu_guide_v2"
        case gcam_sabre_dilate_deadzone, gcam_sabre_dilate_div, gcam_sabre_gpu = "gcam_sabre_gpu_v2", gcam_sabre_noise_model, gcam_sabre_dilate_2x, gcam_sabre_raw_res, gcam_sabre_dilate_guide_equiv, gcam_save_reference, gcam_burst_ois, gcam_sabre_bilinear_upscale, gcam_sabre_min5x5, gcam_sabre_merge_res, gcam_sabre_min_window, gcam_sabre_rejection_only, gcam_sabre_flow_bilinear, gcam_sabre_kernel, gcam_cov_scale,
             gcam_unblocker_enabled, gcam_unblocker_scale, gcam_unblocker_offset,
             gcam_structure_match, gcam_structure_tau_strength, gcam_structure_tau_angle, gcam_structure_noise_k, gcam_structure_min_window
        case robustness_guide_res_bilinear, merge_robustness_bilinear, robustness_bicubic_guide
        case robustness_perceptual_sqrt
        case hf_artifact_removal_enabled, hf_variance_loss_threshold
        case gyro_prealign_enabled
        case flow_consensus_enabled, flow_consensus_reject_px
        case flow_fb_consistency_enabled, flow_fb_alpha, flow_fb_beta
        case motion_geom_reject_enabled, motion_geom_reject_threshold
        case motion_geom_relative, motion_geom_noise_floor_mult, motion_geom_reject_threshold_relative
        case edge_misalign_enabled, edge_misalign_edge_snr, edge_misalign_radius
        case edge_misalign_shift_z, edge_misalign_ghost_z, edge_misalign_min_conf
        case align_ambiguous_fallback_enabled
        case frame_discard_enabled, frame_discard_min_fraction
        case debug_noise_model_disabled, robustness_raw_resolution_enabled
        case kernel_selection_linear
        case use_neural_robustness
        case robustness_refine_nn_enabled, robustness_refine_max_reduction
        case robustness_refine_deadzone
        case rob_mask_nn_enabled
        case robust_nn_enabled
        case exposure_match_enabled
        case robust_nn_v15_enabled
        case robust_nn_reject_below = "robust_nn_reject_below_v14"
        case robust_nn_accept_above = "robust_nn_accept_above_v14"
        case hdr_black_percentile, hdr_vibrance
        case jpeg_match_python14
        case isp_enabled, isp_exposure_ev, isp_local_strength, isp_highlight
        case isp_shadow, isp_black_point, isp_warmth, isp_contrast
        case isp_vibrance, isp_saturation, isp_local_contrast, isp_skin_protect
        case isp_chroma_denoise, isp_chroma_radius
        case isp_colour_strength, isp_highlight_knee
    }

    init() {}

    /// Keys that saved presets may still carry but that are no longer stored
    /// properties. They cannot live in CodingKeys: the synthesized
    /// `encode(to:)` requires every case there to name a stored property, and a
    /// leftover case fails the Encodable conformance outright.
    private enum LegacyKeys: String, CodingKey {
        case dng_lossless_compress
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        r_t = try c.decodeIfPresent(Float.self, forKey: .r_t) ?? r_t
        r_s1 = try c.decodeIfPresent(Float.self, forKey: .r_s1) ?? r_s1
        r_s2 = try c.decodeIfPresent(Float.self, forKey: .r_s2) ?? r_s2
        r_Mt = try c.decodeIfPresent(Float.self, forKey: .r_Mt) ?? r_Mt
        alignment_grey_fft = try c.decodeIfPresent(Bool.self, forKey: .alignment_grey_fft) ?? alignment_grey_fft
        hf_min_texture_snr = try c.decodeIfPresent(Float.self, forKey: .hf_min_texture_snr) ?? hf_min_texture_snr
        flow_regularize_aperture_ratio = try c.decodeIfPresent(Float.self, forKey: .flow_regularize_aperture_ratio) ?? flow_regularize_aperture_ratio
        flow_reject_1d_ambiguity_ratio = try c.decodeIfPresent(Float.self, forKey: .flow_reject_1d_ambiguity_ratio) ?? flow_reject_1d_ambiguity_ratio
        k_detail = try c.decodeIfPresent(Float.self, forKey: .k_detail) ?? k_detail
        k_denoise = try c.decodeIfPresent(Float.self, forKey: .k_denoise) ?? k_denoise
        k_stretch = try c.decodeIfPresent(Float.self, forKey: .k_stretch) ?? k_stretch
        k_shrink = try c.decodeIfPresent(Float.self, forKey: .k_shrink) ?? k_shrink
        kernel_tensor16 = try c.decodeIfPresent(Bool.self, forKey: .kernel_tensor16) ?? kernel_tensor16
        wronski_raw_res_min = try c.decodeIfPresent(Bool.self, forKey: .wronski_raw_res_min) ?? wronski_raw_res_min
        wronski_motion_boost = try c.decodeIfPresent(Bool.self, forKey: .wronski_motion_boost) ?? wronski_motion_boost
        wronski_alg6_moving_stats = try c.decodeIfPresent(Bool.self, forKey: .wronski_alg6_moving_stats) ?? wronski_alg6_moving_stats
        srsr_enabled = try c.decodeIfPresent(Bool.self, forKey: .srsr_enabled) ?? srsr_enabled
        srsr_denoise = try c.decodeIfPresent(Bool.self, forKey: .srsr_denoise) ?? srsr_denoise
        srsr_unblocker = try c.decodeIfPresent(Bool.self, forKey: .srsr_unblocker) ?? srsr_unblocker
        srsr_align_overlap16 = try c.decodeIfPresent(Bool.self, forKey: .srsr_align_overlap16) ?? srsr_align_overlap16
        rawlens_mfsr_enabled = try c.decodeIfPresent(Bool.self, forKey: .rawlens_mfsr_enabled) ?? rawlens_mfsr_enabled
        rawlens_lkr_enabled = try c.decodeIfPresent(Bool.self, forKey: .rawlens_lkr_enabled) ?? rawlens_lkr_enabled
        wronskietal_enabled = try c.decodeIfPresent(Bool.self, forKey: .wronskietal_enabled) ?? wronskietal_enabled
        gcam63_sabre_enabled = try c.decodeIfPresent(Bool.self, forKey: .gcam63_sabre_enabled) ?? gcam63_sabre_enabled
        gcam63_sabre_save_mask = try c.decodeIfPresent(Bool.self, forKey: .gcam63_sabre_save_mask) ?? gcam63_sabre_save_mask
        gcam63_robustness = try c.decodeIfPresent(Bool.self, forKey: .gcam63_robustness) ?? gcam63_robustness
        gcam63_rob_mult_rgb = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_mult_rgb) ?? gcam63_rob_mult_rgb
        gcam63_rob_mult_green = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_mult_green) ?? gcam63_rob_mult_green
        gcam63_rob_green_ratio = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_green_ratio) ?? gcam63_rob_green_ratio
        gcam63_rob_boost = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_boost) ?? gcam63_rob_boost
        gcam63_rob_boost_var = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_boost_var) ?? gcam63_rob_boost_var
        gcam63_rob_motion_factor = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_motion_factor) ?? gcam63_rob_motion_factor
        gcam63_rob_unb_factor = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_unb_factor) ?? gcam63_rob_unb_factor
        gcam63_rob_unb_scale = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_unb_scale) ?? gcam63_rob_unb_scale
        gcam63_rob_unb_offset = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_unb_offset) ?? gcam63_rob_unb_offset
        gcam63_rob_dilate_div = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_dilate_div) ?? gcam63_rob_dilate_div
        gcam63_rob_noise_mult = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_noise_mult) ?? gcam63_rob_noise_mult
        gcam63_rob_wscale_mult = try c.decodeIfPresent(Float.self, forKey: .gcam63_rob_wscale_mult) ?? gcam63_rob_wscale_mult
        gcam63_stress = try c.decodeIfPresent(Bool.self, forKey: .gcam63_stress) ?? gcam63_stress
        gcam63_stress_p = try c.decodeIfPresent(Float.self, forKey: .gcam63_stress_p) ?? gcam63_stress_p
        gcam63_stress_sigma = try c.decodeIfPresent(Float.self, forKey: .gcam63_stress_sigma) ?? gcam63_stress_sigma
        wronskietal_unblocker = try c.decodeIfPresent(Bool.self, forKey: .wronskietal_unblocker) ?? wronskietal_unblocker
        wronskietal_edge_shift = try c.decodeIfPresent(Bool.self, forKey: .wronskietal_edge_shift) ?? wronskietal_edge_shift
        wronskietal_gcam63_align = try c.decodeIfPresent(Bool.self, forKey: .wronskietal_gcam63_align) ?? wronskietal_gcam63_align
        wronskietal_sabre_mult_rgb = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_mult_rgb) ?? wronskietal_sabre_mult_rgb
        wronskietal_sabre_mult_green = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_mult_green) ?? wronskietal_sabre_mult_green
        wronskietal_sabre_green_only_ratio = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_green_only_ratio) ?? wronskietal_sabre_green_only_ratio
        wronskietal_sabre_boost = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_boost) ?? wronskietal_sabre_boost
        wronskietal_sabre_boost_var_ratio = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_boost_var_ratio) ?? wronskietal_sabre_boost_var_ratio
        wronskietal_sabre_motion_factor = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_motion_factor) ?? wronskietal_sabre_motion_factor
        wronskietal_sabre_unblocker_factor = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_unblocker_factor) ?? wronskietal_sabre_unblocker_factor
        wronskietal_sabre_unblocker_scale = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_unblocker_scale) ?? wronskietal_sabre_unblocker_scale
        wronskietal_sabre_unblocker_offset = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_unblocker_offset) ?? wronskietal_sabre_unblocker_offset
        wronskietal_sabre_dilate_divisor = try c.decodeIfPresent(Float.self, forKey: .wronskietal_sabre_dilate_divisor) ?? wronskietal_sabre_dilate_divisor
        rawlens_mfsr_fuze_merge = try c.decodeIfPresent(Bool.self, forKey: .rawlens_mfsr_fuze_merge) ?? rawlens_mfsr_fuze_merge
        rawlens_mfsr_k_detail = try c.decodeIfPresent(Float.self, forKey: .rawlens_mfsr_k_detail) ?? rawlens_mfsr_k_detail
        rawlens_mfsr_k_denoise = try c.decodeIfPresent(Float.self, forKey: .rawlens_mfsr_k_denoise) ?? rawlens_mfsr_k_denoise
        rawlens_mfsr_tile_size = try c.decodeIfPresent(Int.self, forKey: .rawlens_mfsr_tile_size) ?? rawlens_mfsr_tile_size
        rawlens_mfsr_sigma_floor = try c.decodeIfPresent(Float.self, forKey: .rawlens_mfsr_sigma_floor) ?? rawlens_mfsr_sigma_floor
        rawlens_mfsr_colour_diff = try c.decodeIfPresent(Bool.self, forKey: .rawlens_mfsr_colour_diff) ?? rawlens_mfsr_colour_diff
        frame_drop_enabled = try c.decodeIfPresent(Bool.self, forKey: .frame_drop_enabled) ?? frame_drop_enabled
        frame_drop_radius = try c.decodeIfPresent(Int.self, forKey: .frame_drop_radius) ?? frame_drop_radius
        frame_drop_tile_score = try c.decodeIfPresent(Float.self, forKey: .frame_drop_tile_score) ?? frame_drop_tile_score
        frame_drop_max_bad_pct = try c.decodeIfPresent(Float.self, forKey: .frame_drop_max_bad_pct) ?? frame_drop_max_bad_pct
        frame_drop_min_frames = try c.decodeIfPresent(Int.self, forKey: .frame_drop_min_frames) ?? frame_drop_min_frames
        snr_auto_tune = try c.decodeIfPresent(Bool.self, forKey: .snr_auto_tune) ?? snr_auto_tune
        alignment_tile_size = try c.decodeIfPresent(Int.self, forKey: .alignment_tile_size) ?? alignment_tile_size
        coarsest_search_radius_delta = try c.decodeIfPresent(Int.self, forKey: .coarsest_search_radius_delta) ?? coarsest_search_radius_delta
        coarsest_search_radius_fixed4 = try c.decodeIfPresent(Bool.self, forKey: .coarsest_search_radius_fixed4) ?? coarsest_search_radius_fixed4
        global_prealignment_enabled = try c.decodeIfPresent(Bool.self, forKey: .global_prealignment_enabled) ?? global_prealignment_enabled
        global_prealignment_choose_reference = try c.decodeIfPresent(Bool.self, forKey: .global_prealignment_choose_reference) ?? global_prealignment_choose_reference
        global_prealignment_rotation_range_deg = try c.decodeIfPresent(Float.self, forKey: .global_prealignment_rotation_range_deg) ?? global_prealignment_rotation_range_deg
        global_prealignment_rotation_step_deg = try c.decodeIfPresent(Float.self, forKey: .global_prealignment_rotation_step_deg) ?? global_prealignment_rotation_step_deg
        global_prealignment_max_shift = try c.decodeIfPresent(Int.self, forKey: .global_prealignment_max_shift) ?? global_prealignment_max_shift
        robustness_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_enabled) ?? robustness_enabled
        robustness_save_mask = try c.decodeIfPresent(Bool.self, forKey: .robustness_save_mask) ?? robustness_save_mask
        structure_map_save = try c.decodeIfPresent(Bool.self, forKey: .structure_map_save) ?? structure_map_save
        cref_enabled = try c.decodeIfPresent(Bool.self, forKey: .cref_enabled) ?? cref_enabled
        ref_demosaic_fallback = try c.decodeIfPresent(Bool.self, forKey: .ref_demosaic_fallback) ?? ref_demosaic_fallback
        hfnn_enabled = try c.decodeIfPresent(Bool.self, forKey: .hfnn_enabled) ?? hfnn_enabled
        fusion_nn_enabled = try c.decodeIfPresent(Bool.self, forKey: .fusion_nn_enabled) ?? fusion_nn_enabled
        hfnn_gate = try c.decodeIfPresent(Float.self, forKey: .hfnn_gate) ?? hfnn_gate
        hfnn_strictness = try c.decodeIfPresent(Float.self, forKey: .hfnn_strictness) ?? hfnn_strictness
        mann_enabled = try c.decodeIfPresent(Bool.self, forKey: .mann_enabled) ?? mann_enabled
        mann_gate = try c.decodeIfPresent(Float.self, forKey: .mann_gate) ?? mann_gate
        mann_strictness = try c.decodeIfPresent(Float.self, forKey: .mann_strictness) ?? mann_strictness
        fb_conf_enabled = try c.decodeIfPresent(Bool.self, forKey: .fb_conf_enabled) ?? fb_conf_enabled
        fb_conf_full = try c.decodeIfPresent(Bool.self, forKey: .fb_conf_full) ?? fb_conf_full
        fb_conf_tau_px = try c.decodeIfPresent(Float.self, forKey: .fb_conf_tau_px) ?? fb_conf_tau_px
        fb_conf_subdiv = try c.decodeIfPresent(Int.self, forKey: .fb_conf_subdiv) ?? fb_conf_subdiv
        fb_consensus_enabled = try c.decodeIfPresent(Bool.self, forKey: .fb_consensus_enabled) ?? fb_consensus_enabled
        fb_consensus_tau_px = try c.decodeIfPresent(Float.self, forKey: .fb_consensus_tau_px) ?? fb_consensus_tau_px
        fb_conf_along_edges = try c.decodeIfPresent(Bool.self, forKey: .fb_conf_along_edges) ?? fb_conf_along_edges
        ref_demosaic_share_lo = try c.decodeIfPresent(Float.self, forKey: .ref_demosaic_share_lo) ?? ref_demosaic_share_lo
        ref_demosaic_share_hi = try c.decodeIfPresent(Float.self, forKey: .ref_demosaic_share_hi) ?? ref_demosaic_share_hi
        // Older presets carry the boolean. Only an explicit `true` is honoured,
        // and it maps to the codec that actually earns the name "lossless".
        //
        // Its `false` is NOT carried over, because false was merely the old
        // default ("uncompressed/fast (current behaviour)") rather than anything
        // anyone chose -- and promoting an old default into an explicit codec 0
        // is what silently held the 48MP output at 292MB after the default here
        // became lossless JPEG. False now falls through to the current default.
        if let legacy = try? decoder.container(keyedBy: LegacyKeys.self),
           let wasLossless = try legacy.decodeIfPresent(Bool.self, forKey: .dng_lossless_compress),
           wasLossless {
            dng_codec = 1                      // lossless JPEG
        }
        dng_codec = try c.decodeIfPresent(Int.self, forKey: .dng_codec) ?? dng_codec
        dng_store_unwhitened = try c.decodeIfPresent(Bool.self, forKey: .dng_store_unwhitened) ?? dng_store_unwhitened
        merge_arch = try c.decodeIfPresent(Int32.self, forKey: .merge_arch) ?? merge_arch
        jpeg_match_python14 = try c.decodeIfPresent(Bool.self, forKey: .jpeg_match_python14) ?? jpeg_match_python14
        isp_enabled = try c.decodeIfPresent(Bool.self, forKey: .isp_enabled) ?? isp_enabled
        isp_exposure_ev = try c.decodeIfPresent(Float.self, forKey: .isp_exposure_ev) ?? isp_exposure_ev
        isp_highlight_knee = try c.decodeIfPresent(Float.self, forKey: .isp_highlight_knee) ?? isp_highlight_knee
        isp_local_strength = try c.decodeIfPresent(Float.self, forKey: .isp_local_strength) ?? isp_local_strength
        isp_highlight = try c.decodeIfPresent(Float.self, forKey: .isp_highlight) ?? isp_highlight
        isp_shadow = try c.decodeIfPresent(Float.self, forKey: .isp_shadow) ?? isp_shadow
        isp_black_point = try c.decodeIfPresent(Float.self, forKey: .isp_black_point) ?? isp_black_point
        isp_warmth = try c.decodeIfPresent(Float.self, forKey: .isp_warmth) ?? isp_warmth
        isp_colour_strength = try c.decodeIfPresent(Float.self, forKey: .isp_colour_strength) ?? isp_colour_strength
        isp_contrast = try c.decodeIfPresent(Float.self, forKey: .isp_contrast) ?? isp_contrast
        isp_vibrance = try c.decodeIfPresent(Float.self, forKey: .isp_vibrance) ?? isp_vibrance
        isp_chroma_denoise = try c.decodeIfPresent(
            Float.self, forKey: .isp_chroma_denoise) ?? isp_chroma_denoise
        isp_chroma_radius = try c.decodeIfPresent(
            Float.self, forKey: .isp_chroma_radius) ?? isp_chroma_radius
        isp_saturation = try c.decodeIfPresent(Float.self, forKey: .isp_saturation) ?? isp_saturation
        isp_local_contrast = try c.decodeIfPresent(Float.self, forKey: .isp_local_contrast) ?? isp_local_contrast
        isp_skin_protect = try c.decodeIfPresent(Bool.self, forKey: .isp_skin_protect) ?? isp_skin_protect
        align_match_14 = try c.decodeIfPresent(Bool.self, forKey: .align_match_14) ?? align_match_14
        affine_flow_enabled = try c.decodeIfPresent(Bool.self, forKey: .affine_flow_enabled) ?? affine_flow_enabled
        global_homography_enabled = try c.decodeIfPresent(Bool.self, forKey: .global_homography_enabled) ?? global_homography_enabled
        isa_prealign_enabled = try c.decodeIfPresent(Bool.self, forKey: .isa_prealign_enabled) ?? isa_prealign_enabled
        isa_prealign_rot_range_deg = try c.decodeIfPresent(Float.self, forKey: .isa_prealign_rot_range_deg) ?? isa_prealign_rot_range_deg
        isa_prealign_refine_dim = try c.decodeIfPresent(Int.self, forKey: .isa_prealign_refine_dim) ?? isa_prealign_refine_dim
        flow_upsample_candidates = try c.decodeIfPresent(Bool.self, forKey: .flow_upsample_candidates) ?? flow_upsample_candidates
        bm_subpixel_enabled = try c.decodeIfPresent(Bool.self, forKey: .bm_subpixel_enabled) ?? bm_subpixel_enabled
        lk_every_level_enabled = try c.decodeIfPresent(Bool.self, forKey: .lk_every_level_enabled) ?? lk_every_level_enabled
        halftile_refine_enabled = try c.decodeIfPresent(Bool.self, forKey: .halftile_refine_enabled) ?? halftile_refine_enabled
        halftile_refine_target_ts = try c.decodeIfPresent(Int.self, forKey: .halftile_refine_target_ts) ?? halftile_refine_target_ts
        dense_flow_enabled = try c.decodeIfPresent(Bool.self, forKey: .dense_flow_enabled) ?? dense_flow_enabled
        feat_metric_refine_enabled = try c.decodeIfPresent(Bool.self, forKey: .feat_metric_refine_enabled) ?? feat_metric_refine_enabled
        decimate_dense_align_enabled = try c.decodeIfPresent(Bool.self, forKey: .decimate_dense_align_enabled) ?? decimate_dense_align_enabled
        real_rgb_guide = try c.decodeIfPresent(Bool.self, forKey: .real_rgb_guide) ?? real_rgb_guide
        guide_white_balance = try c.decodeIfPresent(Bool.self, forKey: .guide_white_balance) ?? guide_white_balance
        guide_color_matrix = try c.decodeIfPresent(Bool.self, forKey: .guide_color_matrix) ?? guide_color_matrix
        guide_curve = try c.decodeIfPresent(Int.self, forKey: .guide_curve) ?? guide_curve
        robustness_per_channel = try c.decodeIfPresent(Bool.self, forKey: .robustness_per_channel) ?? robustness_per_channel
        robustness_gcam_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_gcam_enabled) ?? robustness_gcam_enabled
        gcam_mult = try c.decodeIfPresent(Float.self, forKey: .gcam_mult) ?? gcam_mult
        gcam_thresh = try c.decodeIfPresent(Float.self, forKey: .gcam_thresh) ?? gcam_thresh
        gcam_boost = try c.decodeIfPresent(Float.self, forKey: .gcam_boost) ?? gcam_boost
        gcam_tex_gate = try c.decodeIfPresent(Float.self, forKey: .gcam_tex_gate) ?? gcam_tex_gate
        gcam_irr_gate = try c.decodeIfPresent(Float.self, forKey: .gcam_irr_gate) ?? gcam_irr_gate
        gcam_green_k = try c.decodeIfPresent(Float.self, forKey: .gcam_green_k) ?? gcam_green_k
        gcam_dilate_soft = try c.decodeIfPresent(Float.self, forKey: .gcam_dilate_soft) ?? gcam_dilate_soft
        gcam_filter_var_scale = try c.decodeIfPresent(Float.self, forKey: .gcam_filter_var_scale) ?? gcam_filter_var_scale
        gcam_sabre_green_factor = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_green_factor) ?? gcam_sabre_green_factor
        gcam_sabre_clip_point = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_clip_point) ?? gcam_sabre_clip_point
        gcam_sabre_k_rgb = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_k_rgb) ?? gcam_sabre_k_rgb
        gcam_sabre_k_green = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_k_green) ?? gcam_sabre_k_green
        gcam_sabre_rob_noise = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_rob_noise) ?? gcam_sabre_rob_noise
        gcam_sabre_mult_rgb = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_mult_rgb) ?? gcam_sabre_mult_rgb
        gcam_sabre_mult_green = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_mult_green) ?? gcam_sabre_mult_green
        gcam_sabre_boost = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_boost) ?? gcam_sabre_boost
        gcam_sabre_boost_var_mult = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_boost_var_mult) ?? gcam_sabre_boost_var_mult
        gcam_sabre_motion_thresh = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_motion_thresh) ?? gcam_sabre_motion_thresh
        gcam_sabre_dilate_deadzone = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_dilate_deadzone) ?? gcam_sabre_dilate_deadzone
        gcam_sabre_dilate_div = try c.decodeIfPresent(Float.self, forKey: .gcam_sabre_dilate_div) ?? gcam_sabre_dilate_div
        gcam_sabre_gpu = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_gpu) ?? gcam_sabre_gpu
        gcam_sabre_gpu_guide = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_gpu_guide) ?? gcam_sabre_gpu_guide
        gcam_sabre_raw_res = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_raw_res) ?? gcam_sabre_raw_res
        gcam_sabre_dilate_guide_equiv = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_dilate_guide_equiv) ?? gcam_sabre_dilate_guide_equiv
        gcam_save_reference = try c.decodeIfPresent(Bool.self, forKey: .gcam_save_reference) ?? gcam_save_reference
        gcam_burst_ois = try c.decodeIfPresent(Bool.self, forKey: .gcam_burst_ois) ?? gcam_burst_ois
        gcam_sabre_bilinear_upscale = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_bilinear_upscale) ?? gcam_sabre_bilinear_upscale
        gcam_sabre_min5x5 = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_min5x5) ?? gcam_sabre_min5x5
        gcam_sabre_merge_res = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_merge_res) ?? gcam_sabre_merge_res
        gcam_sabre_min_window = try c.decodeIfPresent(Int.self, forKey: .gcam_sabre_min_window) ?? gcam_sabre_min_window
        gcam_sabre_noise_model = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_noise_model) ?? gcam_sabre_noise_model
        gcam_sabre_dilate_2x = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_dilate_2x) ?? gcam_sabre_dilate_2x
        gcam_sabre_rejection_only = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_rejection_only) ?? gcam_sabre_rejection_only
        gcam_sabre_flow_bilinear = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_flow_bilinear) ?? gcam_sabre_flow_bilinear
        gcam_structure_match = try c.decodeIfPresent(Bool.self, forKey: .gcam_structure_match) ?? gcam_structure_match
        gcam_unblocker_enabled = try c.decodeIfPresent(Bool.self, forKey: .gcam_unblocker_enabled) ?? gcam_unblocker_enabled
        gcam_unblocker_scale = try c.decodeIfPresent(Float.self, forKey: .gcam_unblocker_scale) ?? gcam_unblocker_scale
        gcam_unblocker_offset = try c.decodeIfPresent(Float.self, forKey: .gcam_unblocker_offset) ?? gcam_unblocker_offset
        gcam_structure_tau_strength = try c.decodeIfPresent(Float.self, forKey: .gcam_structure_tau_strength) ?? gcam_structure_tau_strength
        gcam_structure_tau_angle = try c.decodeIfPresent(Float.self, forKey: .gcam_structure_tau_angle) ?? gcam_structure_tau_angle
        gcam_structure_noise_k = try c.decodeIfPresent(Float.self, forKey: .gcam_structure_noise_k) ?? gcam_structure_noise_k
        gcam_structure_min_window = try c.decodeIfPresent(Int.self, forKey: .gcam_structure_min_window) ?? gcam_structure_min_window
        gcam_sabre_kernel = try c.decodeIfPresent(Bool.self, forKey: .gcam_sabre_kernel) ?? gcam_sabre_kernel
        gcam_cov_scale = try c.decodeIfPresent(Float.self, forKey: .gcam_cov_scale) ?? gcam_cov_scale
        robustness_guide_res_bilinear = try c.decodeIfPresent(Bool.self, forKey: .robustness_guide_res_bilinear) ?? robustness_guide_res_bilinear
        merge_robustness_bilinear = try c.decodeIfPresent(Bool.self, forKey: .merge_robustness_bilinear) ?? merge_robustness_bilinear
        robustness_bicubic_guide = try c.decodeIfPresent(Bool.self, forKey: .robustness_bicubic_guide) ?? robustness_bicubic_guide
        robustness_perceptual_sqrt = try c.decodeIfPresent(Bool.self, forKey: .robustness_perceptual_sqrt) ?? robustness_perceptual_sqrt
        hf_artifact_removal_enabled = try c.decodeIfPresent(Bool.self, forKey: .hf_artifact_removal_enabled) ?? hf_artifact_removal_enabled
        hf_variance_loss_threshold = try c.decodeIfPresent(Float.self, forKey: .hf_variance_loss_threshold) ?? hf_variance_loss_threshold
        gyro_prealign_enabled = try c.decodeIfPresent(Bool.self, forKey: .gyro_prealign_enabled) ?? gyro_prealign_enabled
        flow_consensus_enabled = try c.decodeIfPresent(Bool.self, forKey: .flow_consensus_enabled) ?? flow_consensus_enabled
        flow_consensus_reject_px = try c.decodeIfPresent(Float.self, forKey: .flow_consensus_reject_px) ?? flow_consensus_reject_px
        flow_fb_consistency_enabled = try c.decodeIfPresent(Bool.self, forKey: .flow_fb_consistency_enabled) ?? flow_fb_consistency_enabled
        flow_fb_alpha = try c.decodeIfPresent(Float.self, forKey: .flow_fb_alpha) ?? flow_fb_alpha
        flow_fb_beta = try c.decodeIfPresent(Float.self, forKey: .flow_fb_beta) ?? flow_fb_beta
        motion_geom_reject_enabled = try c.decodeIfPresent(Bool.self, forKey: .motion_geom_reject_enabled) ?? motion_geom_reject_enabled
        motion_geom_reject_threshold = try c.decodeIfPresent(Float.self, forKey: .motion_geom_reject_threshold) ?? motion_geom_reject_threshold
        motion_geom_relative = try c.decodeIfPresent(Bool.self, forKey: .motion_geom_relative) ?? motion_geom_relative
        motion_geom_noise_floor_mult = try c.decodeIfPresent(Float.self, forKey: .motion_geom_noise_floor_mult) ?? motion_geom_noise_floor_mult
        motion_geom_reject_threshold_relative = try c.decodeIfPresent(Float.self, forKey: .motion_geom_reject_threshold_relative) ?? motion_geom_reject_threshold_relative
        edge_misalign_enabled = try c.decodeIfPresent(Bool.self, forKey: .edge_misalign_enabled) ?? edge_misalign_enabled
        edge_misalign_edge_snr = try c.decodeIfPresent(Float.self, forKey: .edge_misalign_edge_snr) ?? edge_misalign_edge_snr
        edge_misalign_radius = try c.decodeIfPresent(Int.self, forKey: .edge_misalign_radius) ?? edge_misalign_radius
        edge_misalign_shift_z = try c.decodeIfPresent(Float.self, forKey: .edge_misalign_shift_z) ?? edge_misalign_shift_z
        edge_misalign_ghost_z = try c.decodeIfPresent(Float.self, forKey: .edge_misalign_ghost_z) ?? edge_misalign_ghost_z
        edge_misalign_min_conf = try c.decodeIfPresent(Float.self, forKey: .edge_misalign_min_conf) ?? edge_misalign_min_conf
        align_ambiguous_fallback_enabled = try c.decodeIfPresent(Bool.self, forKey: .align_ambiguous_fallback_enabled) ?? align_ambiguous_fallback_enabled
        frame_discard_enabled = try c.decodeIfPresent(Bool.self, forKey: .frame_discard_enabled) ?? frame_discard_enabled
        frame_discard_min_fraction = try c.decodeIfPresent(Float.self, forKey: .frame_discard_min_fraction) ?? frame_discard_min_fraction
        debug_noise_model_disabled = try c.decodeIfPresent(Bool.self, forKey: .debug_noise_model_disabled) ?? debug_noise_model_disabled
        kernel_selection_linear = try c.decodeIfPresent(Bool.self, forKey: .kernel_selection_linear) ?? kernel_selection_linear
        robustness_raw_resolution_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_raw_resolution_enabled) ?? robustness_raw_resolution_enabled
        use_neural_robustness = try c.decodeIfPresent(Bool.self, forKey: .use_neural_robustness) ?? use_neural_robustness
        robustness_refine_nn_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_refine_nn_enabled) ?? robustness_refine_nn_enabled
        rob_mask_nn_enabled = try c.decodeIfPresent(Bool.self, forKey: .rob_mask_nn_enabled) ?? rob_mask_nn_enabled
        robust_nn_enabled = try c.decodeIfPresent(Bool.self, forKey: .robust_nn_enabled) ?? robust_nn_enabled
        exposure_match_enabled = try c.decodeIfPresent(Bool.self, forKey: .exposure_match_enabled) ?? exposure_match_enabled
        robust_nn_v15_enabled = try c.decodeIfPresent(Bool.self, forKey: .robust_nn_v15_enabled) ?? robust_nn_v15_enabled
        robust_nn_reject_below = try c.decodeIfPresent(Float.self, forKey: .robust_nn_reject_below) ?? robust_nn_reject_below
        robust_nn_accept_above = try c.decodeIfPresent(Float.self, forKey: .robust_nn_accept_above) ?? robust_nn_accept_above
        robustness_refine_max_reduction = try c.decodeIfPresent(Float.self, forKey: .robustness_refine_max_reduction) ?? robustness_refine_max_reduction
        robustness_refine_deadzone = try c.decodeIfPresent(Float.self, forKey: .robustness_refine_deadzone) ?? robustness_refine_deadzone
        hdr_black_percentile = try c.decodeIfPresent(Float.self, forKey: .hdr_black_percentile) ?? hdr_black_percentile
        hdr_vibrance = try c.decodeIfPresent(Float.self, forKey: .hdr_vibrance) ?? hdr_vibrance
    }
}

/// Owns the capture session, performs a Bayer RAW (DNG) burst, then runs
/// the multi-frame super-resolution pipeline on a background queue.
final class CameraModel: NSObject, ObservableObject {

    // Published UI state.
    @Published var isSessionRunning = false
    @Published var isBusy = false
    @Published var isCapturing = false
    @Published var isProcessing = false
    @Published var statusText = ""
    /// Sticky NoiseProfile OK/FALLBACK line (not overwritten by Frame N: analyze).
    @Published var noiseDiagText = ""
    @Published var progress: Float = 0
    @Published var lastThumbnail: UIImage?
    /// Frames captured so far / burst length (0...1), for the viewfinder capture ring.
    @Published var captureFraction: Double = 0
    /// Small preview of this burst's first frame (from the RAW capture's embedded
    /// preview), published when capture ends so the thumbnail can show the new shot
    /// while the merge runs. nil for ZSL bursts and imports.
    @Published var burstPreviewThumb: UIImage?
    @Published var permissionDenied = false
    @Published var cameraSelection: CameraSelection = .wide
    @Published var lensZoomMode: LensZoomMode = .wide1x
    @Published var outputResolutionMode: OutputResolutionMode = {
        if let raw = UserDefaults.standard.string(forKey: "OutputResolutionMode"),
           let mode = OutputResolutionMode(rawValue: raw) {
            return mode
        }
        return .super48mp
    }() {
        didSet { UserDefaults.standard.set(outputResolutionMode.rawValue, forKey: "OutputResolutionMode") }
    }
    @Published var exportFormat: ExportFormat = {
        if let raw = UserDefaults.standard.string(forKey: "ExportFormat"),
           let fmt = ExportFormat(rawValue: raw) {
            return fmt
        }
        return .dng
    }() {
        didSet { UserDefaults.standard.set(exportFormat.rawValue, forKey: "ExportFormat") }
    }
    /// Continuous RAW ring buffer: shutter grabs recent frames (no hold-still after tap).
    @Published var zslEnabled: Bool = UserDefaults.standard.bool(forKey: "ZSLEnabled") {
        didSet {
            UserDefaults.standard.set(zslEnabled, forKey: "ZSLEnabled")
            sessionQueue.async { self.applyZSLMode() }
        }
    }
    /// Play a short click when the shutter fires. Defaults on; the key is
    /// stored inverted so an untouched install gets sound without needing a
    /// migration (UserDefaults.bool returns false for a missing key).
    @Published var shutterSoundEnabled: Bool = (UserDefaults.standard.object(forKey: "ShutterSoundOn") as? Bool) ?? true {
        didSet { UserDefaults.standard.set(shutterSoundEnabled, forKey: "ShutterSoundOn") }
    }

    @Published var zslBufferReady = 0
    @Published var tuningParams: TuningParams = {
        // Bump when app defaults change so existing installs pick up the new preset once.
        // 14: 460-main-by-default preset (align_match_14 off, candidate flow
        // upscale, linear guide, geometry rejection off).
        let defaultsVersion = 14
        let verKey = "TuningParamsDefaultsVersion"
        if UserDefaults.standard.integer(forKey: verKey) < defaultsVersion {
            UserDefaults.standard.set(defaultsVersion, forKey: verKey)
            let params = TuningParams.appDefaults
            if let data = try? JSONEncoder().encode(params) {
                UserDefaults.standard.set(data, forKey: "TuningParams")
            }
            return params
        }
        if let data = UserDefaults.standard.data(forKey: "TuningParams"),
           var params = try? JSONDecoder().decode(TuningParams.self, from: data) {
            // Re-assert the output codec once, and ONLY the codec, so that
            // nothing else this install has tuned is disturbed.
            //
            // dng_codec replaced a dng_lossless_compress boolean whose default
            // was false, and defaultsVersion was not bumped at the time, so
            // every existing install kept decoding its old preset and landed on
            // codec 0 -- no compression -- while the new default said lossless
            // JPEG. The 48MP DNG stayed at 292MB and nothing said why. A preset
            // written by a build that already had the bug holds the 0 directly,
            // with no legacy key left to recognise it by, so this cannot be a
            // migration keyed off the old field; it just sets the default once.
            let codecRepairKey = "TuningParamsCodecRepaired"
            if !UserDefaults.standard.bool(forKey: codecRepairKey) {
                UserDefaults.standard.set(true, forKey: codecRepairKey)
                params.dng_codec = TuningParams.appDefaults.dng_codec
                if let repaired = try? JSONEncoder().encode(params) {
                    UserDefaults.standard.set(repaired, forKey: "TuningParams")
                }
            }
            return params
        }
        return TuningParams.appDefaults
    }() {
        didSet {
            if let data = try? JSONEncoder().encode(tuningParams) {
                UserDefaults.standard.set(data, forKey: "TuningParams")
            }
        }
    }
    @Published var availableCameras: [CameraSelection] = [.wide]
    @Published var telephotoLensLabel = "Tele"
    @Published var frameCount: Int = CameraModel.persistedFrameCount() {
        didSet {
            let clamped = min(Self.maxFrameCount, max(Self.minFrameCount, frameCount))
            if frameCount != clamped {
                frameCount = clamped
                return
            }
            UserDefaults.standard.set(clamped, forKey: Self.frameCountDefaultsKey)
            sessionQueue.async { self.activeFrameCount = clamped }
        }
    }

    // Shutter: Auto (A), or manual via log-scaled slider (0…1).
    //
    // Always starts on. Manual exposure is a deliberate per-shot override, and
    // restoring it from the previous launch meant the app could open metering a
    // scene with a shutter speed chosen for a different one, which reads as the
    // camera being broken rather than as a setting still being in effect. The
    // slider positions are still persisted, so turning manual back on restores
    // the last values.
    @Published var shutterIsAuto = true
    @Published var shutterSlider: Double = CameraModel.persistedShutterSlider()
    /// Manual ISO. Auto by default; when off, isoSlider maps linearly onto the
    /// active format's supported range, which varies per lens and per device.
    /// Manual ISO. Starts on auto every launch, for the same reason as the
    /// shutter above.
    @Published var isoIsAuto: Bool = true {
        didSet { applyShutter() }
    }
    @Published var isoSlider: Double = CameraModel.persistedIsoSlider() {
        didSet {
            UserDefaults.standard.set(isoSlider, forKey: "IsoSlider")
            if !isoIsAuto { applyShutter() }
        }
    }
    @Published var isoMin: Float = 30
    @Published var isoMax: Float = 3000

    private static func persistedIsoSlider() -> Double {
        guard UserDefaults.standard.object(forKey: "IsoSlider") != nil else { return 0.0 }
        return min(1.0, max(0.0, UserDefaults.standard.double(forKey: "IsoSlider")))
    }

    var isoLabel: String {
        if isoIsAuto { return "Auto" }
        return "\(Int(isoValue.rounded()))"
    }

    var isoValue: Float {
        isoMin + Float(min(1.0, max(0.0, isoSlider))) * (isoMax - isoMin)
    }

    @Published var exposureMinSec: Double = 1.0 / 8000.0
    @Published var exposureMaxSec: Double = 1.0 / 15.0

    /// How much faster than metering the burst is actually exposed.
    ///
    /// Handheld multi-frame merging is only as sharp as its sharpest frames: motion
    /// blur inside a single exposure cannot be recovered by aligning frames to each
    /// other, because every frame carries it. Shortening the exposure trades that
    /// blur for read noise, which is the one thing the merge does remove.
    ///
    /// Gain is deliberately NOT raised to match, so any value above 1.0 is a real
    /// exposure reduction: at 2.0 the frames came out about one stop darker, to be
    /// lifted later on merged data where the burst has already averaged the noise
    /// down. That is a real trade, not a free win -- it also means every frame, the
    /// merged DNG and everything derived from it sits a stop lower against the
    /// black level and the noise floor.
    ///
    /// 1.0 = shoot exactly what metering chose, which is what this is set to now.
    /// The guard below is `speedUp > 1.0`, so at 1.0 the custom-exposure branch is
    /// skipped entirely and the device simply locks the metered duration and ISO --
    /// no clamping against minExposureDuration, no divergence between what the
    /// meter reported and what was shot.
    static let burstShutterSpeedUp: Double = 1.0

    static let minFrameCount = 2
    /// Long bursts trade memory for noise reduction. The banded merge holds every
    /// analyzed frame at once -- roughly 98MB per comparison frame at 12MP once
    /// image, covariances and mask are counted -- so residency is linear in this
    /// number. 10 keeps the peak inside the jetsam budget with headroom to spare;
    /// 15 did not once the full-size accumulator was removed in favour of frame
    /// residency.
    static let maxFrameCount = 10
    private static let frameCountDefaultsKey = "FrameCount"
    private static let shutterSliderDefaultsKey = "ShutterSlider"

    private static func persistedFrameCount() -> Int {
        guard UserDefaults.standard.object(forKey: frameCountDefaultsKey) != nil else { return 4 }
        let saved = UserDefaults.standard.integer(forKey: frameCountDefaultsKey)
        return min(maxFrameCount, max(minFrameCount, saved))
    }

    private static func persistedShutterSlider() -> Double {
        guard UserDefaults.standard.object(forKey: shutterSliderDefaultsKey) != nil else { return 0.5 }
        let saved = UserDefaults.standard.double(forKey: shutterSliderDefaultsKey)
        return min(1.0, max(0.0, saved))
    }

    private static func fourCCString(_ code: OSType) -> String {
        let chars: [UInt8] = [
            UInt8((code >> 24) & 0xff),
            UInt8((code >> 16) & 0xff),
            UInt8((code >> 8) & 0xff),
            UInt8(code & 0xff)
        ]
        return String(bytes: chars.map { (32...126).contains($0) ? $0 : 46 },
                      encoding: .ascii) ?? ""
    }

    private static func collectInts(_ value: Any?, into out: inout [Int]) {
        if let n = value as? NSNumber {
            out.append(n.intValue)
        } else if let arr = value as? [Any] {
            for v in arr { collectInts(v, into: &out) }
        }
    }

    private static func dngMetadata(from metadata: [String: Any]) -> [String: Any]? {
        (metadata["{DNG}"] as? [String: Any])
            ?? (metadata[kCGImagePropertyDNGDictionary as String] as? [String: Any])
    }

    private static func hasEssentialDirectRawMetadata(_ metadata: [String: Any]) -> Bool {
        guard let dng = dngMetadata(from: metadata) else { return false }
        guard dng["AsShotNeutral"] != nil,
              dng["BlackLevel"] != nil,
              dng["WhiteLevel"] != nil,
              dng["NoiseProfile"] != nil else {
            return false
        }
        return dng["ColorMatrix1"] != nil || dng["ColorMatrix2"] != nil
    }

    private static func cfaPattern(for pixelFormat: OSType,
                                   metadata: [String: Any]) -> [NSNumber]? {
        let fourCC = fourCCString(pixelFormat).lowercased()
        if fourCC.hasPrefix("rgg") { return [0, 1, 1, 2].map { NSNumber(value: $0) } }
        if fourCC.hasPrefix("bgg") { return [2, 1, 1, 0].map { NSNumber(value: $0) } }
        if fourCC.hasPrefix("grb") { return [1, 0, 2, 1].map { NSNumber(value: $0) } }
        if fourCC.hasPrefix("gbr") { return [1, 2, 0, 1].map { NSNumber(value: $0) } }

        let dng = dngMetadata(from: metadata)
        var nums: [Int] = []
        collectInts(dng?["CFAPattern"], into: &nums)
        guard nums.count >= 4 else { return nil }
        let first = nums.prefix(4).map { min(2, max(0, $0)) }
        return first.map { NSNumber(value: $0) }
    }

    private func rawFrameDictionary(from photo: AVCapturePhoto, writingTo url: URL? = nil) -> [String: Any]? {
        guard photo.isRawPhoto, let pixelBuffer = photo.pixelBuffer else { return nil }
        let metadata = photo.metadata
        guard Self.hasEssentialDirectRawMetadata(metadata) else { return nil }
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        guard let cfa = Self.cfaPattern(for: format, metadata: metadata) else { return nil }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let planeCount = CVPixelBufferGetPlaneCount(pixelBuffer)
        let width: Int
        let height: Int
        let bytesPerRow: Int
        let baseAddress: UnsafeMutableRawPointer?
        if planeCount > 0 {
            width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
            bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            baseAddress = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0)
        } else {
            width = CVPixelBufferGetWidth(pixelBuffer)
            height = CVPixelBufferGetHeight(pixelBuffer)
            bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
            baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer)
        }
        guard let baseAddress,
              width > 0, height > 0,
              bytesPerRow >= width * MemoryLayout<UInt16>.stride else {
            return nil
        }

        let byteCount = bytesPerRow * height
        let data = Data(bytes: baseAddress, count: byteCount)
        var frame: [String: Any] = [
            "width": NSNumber(value: width),
            "height": NSNumber(value: height),
            "bytesPerRow": NSNumber(value: bytesPerRow),
            "pixelFormat": NSNumber(value: format),
            "cfa": cfa,
            "metadata": metadata as NSDictionary
        ]
        if let url {
            do {
                try data.write(to: url, options: [])
                frame["path"] = url.path
            } catch {
                return nil
            }
        } else {
            frame["data"] = data
        }
        return frame
    }

    override init() {
        super.init()
        NotificationCenter.default.addObserver(
            self, selector: #selector(subjectAreaDidChange),
            name: .AVCaptureDeviceSubjectAreaDidChange, object: nil)
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "camera.session", qos: .userInteractive)
    private let processingQueue = DispatchQueue(label: "handheldsr.processing", qos: .userInitiated)
    private let photoOutput = AVCapturePhotoOutput()
    private var device: AVCaptureDevice?
    private var videoInput: AVCaptureDeviceInput?
    private var activeCameraSelection: CameraSelection = .wide
    private var lastBackSelection: CameraSelection = .wide

    private var activeFrameCount = CameraModel.persistedFrameCount()
    /// Gyro-seeded pre-alignment (IMU). Runs while the session is live, buffering
    /// device attitude; frame capture times are recorded per burst frame in the
    /// delegate; processBurst turns them into the per-frame rigid seed. Gated by
    /// tuningParams.gyro_prealign_enabled. See GyroTracker (bottom of this file).
    private let gyroTracker = GyroTracker()
    private var frameCaptureTimes: [Double] = []
    /// Session-queue copy of cropZoom, so capture never reads published state
    /// from the wrong thread.
    private var activeCropZoom: CGFloat = 1
    private var currentBurstTotal = CameraModel.persistedFrameCount()
    private var capturesRequested = 0
    private var capturesProcessed = 0
    /// OIS During Burst: frames of this burst whose photo reported lens stabilization
    /// active, and the summary shown with the result ("OIS active on n/N frames").
    private var oisActiveFrames = 0
    /// First frame's embedded preview, held until the last frame arrives.
    private var pendingBurstPreview: UIImage?
    private static let thumbCIContext = CIContext()
    private var oisSummary = ""
    private var capturedRawFrames: [[String: Any]] = []
    private var capturedDNGs: [URL] = []
    private var burstDir: URL?
    /// Pre-created empty folder so mkdir is off the shutter critical path.
    private var readyBurstDir: URL?
    private var cachedRawPixelFormat: OSType?
    private var cachedMaxPhotoDimensions: CMVideoDimensions?
    private var isAppActive = true
    private var previewSuspended = false
    private var exposureSyncTimer: Timer?

    private enum CaptureKind { case none, burst, zsl }
    private enum BurstInputMode { case undecided, directRaw, dngFallback }
    private var captureKind: CaptureKind = .none
    private var burstInputMode: BurstInputMode = .undecided
    private var zslWanted = false
    private var zslCapturing = false
    /// True while a burst is capturing/processing — ZSL ring + system ZSL stay off.
    private var zslPausedForPipeline = false
    private var zslRawRing: [[String: Any]] = []
    private var zslRing: [URL] = []
    private var zslDir: URL?
    private var zslSeq = 0
    /// Session-queue flag: true while a shutter→process cycle owns the camera.
    private var pipelineBusy = false

    var shutterLabel: String {
        if shutterIsAuto { return "Auto" }
        let sec = durationFromSlider(shutterSlider)
        if sec >= 1.0 { return "\(Int(sec.rounded()))s" }
        let denom = max(1, Int((1.0 / sec).rounded()))
        return "1/\(denom)"
    }

    // MARK: - Setup

    func setAppActive(_ active: Bool) {
        sessionQueue.async {
            self.isAppActive = active
            guard !self.pipelineBusy else { return }
            if active && !self.previewSuspended {
                self.startPreviewIfNeeded()
                if self.zslWanted { self.scheduleNextZSL() }
            } else {
                DispatchQueue.main.async {
                    self.exposureSyncTimer?.invalidate()
                    self.exposureSyncTimer = nil
                }
                if self.session.isRunning {
                    self.session.stopRunning()
                    DispatchQueue.main.async { self.isSessionRunning = false }
                }
            }
        }
    }

    func setPreviewSuspended(_ suspended: Bool) {
        sessionQueue.async {
            self.previewSuspended = suspended
            guard !self.pipelineBusy else { return }
            if suspended {
                DispatchQueue.main.async {
                    self.exposureSyncTimer?.invalidate()
                    self.exposureSyncTimer = nil
                }
                if self.session.isRunning {
                    self.session.stopRunning()
                    DispatchQueue.main.async { self.isSessionRunning = false }
                }
            } else if self.isAppActive {
                self.startPreviewIfNeeded()
                if self.zslWanted { self.scheduleNextZSL() }
            }
        }
    }

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self = self else { return }
            if !granted {
                DispatchQueue.main.async { self.permissionDenied = true }
                return
            }
            self.sessionQueue.async {
                self.configureSession()
                self.discoverCamerasAfterSetup()
                self.purgeStaleCaptureFiles()
            }
        }
    }

    func stop() {
        DispatchQueue.main.async {
            self.exposureSyncTimer?.invalidate()
            self.exposureSyncTimer = nil
        }
        sessionQueue.async {
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    func toggleShutterAuto() {
        setShutterAuto(!shutterIsAuto)
    }

    func setShutterAuto(_ auto: Bool) {
        shutterIsAuto = auto
        persistShutterState()
        applyShutter()
        if auto {
            startAutoExposureSyncIfNeeded()
        } else {
            exposureSyncTimer?.invalidate()
            exposureSyncTimer = nil
        }
    }

    /// Apply the persisted shutter UI state when the camera screen appears.
    func ensureShutterAutoOnLaunch() {
        applyShutter()
        if shutterIsAuto { startAutoExposureSyncIfNeeded() }
    }

    /// Capture defaults forced once per app launch (like the shutter auto state
    /// above, these deliberately do not carry a prior session's choice): 48MP
    /// super-resolution output and 8-frame bursts.
    ///
    /// exportFormat is NOT reset here. It used to be, from before there was a
    /// control for it; now that the top strip has a DNG/JPG button, resetting it
    /// would silently undo what the user tapped last session.
    func ensureCaptureDefaultsOnLaunch() {
        outputResolutionMode = .super48mp
        frameCount = 8
    }

    func applyManualShutterFromSlider() {
        guard !isBusy else { return }
        if shutterIsAuto { shutterIsAuto = false }
        persistShutterState()
        applyShutter()
        exposureSyncTimer?.invalidate()
        exposureSyncTimer = nil
    }

    /// Drag handler for the shutter slider (exposure bar above the viewfinder).
    /// Flipping to manual FIRST is what fixes the "value won't change" bug: while
    /// shutterIsAuto the 0.2s auto-exposure poll overwrites shutterSlider ~5x/sec,
    /// so a drag that stayed in auto was reverted before it could take effect.
    func setShutterFromSlider(_ v: Double) {
        guard !isBusy else { return }
        shutterSlider = min(1.0, max(0.0, v))
        applyManualShutterFromSlider()   // flips to manual, applies, stops the poll
    }

    /// Drag handler for the ISO slider. isoIsAuto's and isoSlider's didSets apply
    /// the exposure, but only once ISO is manual — so switch first, then set.
    func setISOFromSlider(_ v: Double) {
        guard !isBusy else { return }
        if isoIsAuto { isoIsAuto = false }       // didSet -> applyShutter()
        isoSlider = min(1.0, max(0.0, v))        // didSet -> applyShutter() (now manual)
    }

    private func persistShutterState() {
        // Only the slider position: whether exposure is manual deliberately does
        // not survive a launch.
        UserDefaults.standard.set(min(1.0, max(0.0, shutterSlider)), forKey: Self.shutterSliderDefaultsKey)
    }

    private func applyShutterSoundSuppression(to settings: AVCapturePhotoSettings) {
        if #available(iOS 18.0, *) {
            if photoOutput.isShutterSoundSuppressionSupported {
                settings.isShutterSoundSuppressionEnabled = true
            }
        }
    }

    /// Keep the photo pipeline warm for immediate RAW bursts.
    private func applyFastCapturePipelineSettings() {
        photoOutput.maxPhotoQualityPrioritization = .speed
        if #available(iOS 17.0, *) {
            if photoOutput.isResponsiveCaptureSupported {
                photoOutput.isResponsiveCaptureEnabled = true
            }
            if photoOutput.isFastCapturePrioritizationSupported {
                photoOutput.isFastCapturePrioritizationEnabled = true
            }
        }
        applyZSLMode()
    }

    private func applyZSLMode() {
        // System ZSL cuts first-frame latency; our disk ring holds the multi-frame burst.
        // Never run the ring while a burst is in flight.
        if zslPausedForPipeline {
            zslWanted = zslEnabled
            if #available(iOS 17.0, *) {
                photoOutput.isZeroShutterLagEnabled = false
            }
            if !zslEnabled {
                clearZSLRing()
                DispatchQueue.main.async { self.zslBufferReady = 0 }
            }
            return
        }
        if #available(iOS 17.0, *) {
            photoOutput.isZeroShutterLagEnabled = zslEnabled
        }
        if zslEnabled {
            zslWanted = true
            ensureZSLDir()
            pumpZSL()
        } else {
            zslWanted = false
            clearZSLRing()
            DispatchQueue.main.async { self.zslBufferReady = 0 }
        }
    }

    /// Stop continuous ZSL capture (app ring + system flag) for the whole process window.
    private func pauseZSLForProcessing() {
        zslPausedForPipeline = true
        zslCapturing = false
        if captureKind == .zsl { captureKind = .none }
        if #available(iOS 17.0, *) {
            photoOutput.isZeroShutterLagEnabled = false
        }
    }

    /// Re-enable ZSL only after capture + merge (+ Photos save) fully finish.
    private func resumeZSLAfterProcessing() {
        zslPausedForPipeline = false
        pipelineBusy = false
        captureKind = .none
        guard zslEnabled else {
            zslWanted = false
            return
        }
        zslWanted = true
        if #available(iOS 17.0, *) {
            photoOutput.isZeroShutterLagEnabled = true
        }
        ensureZSLDir()
        scheduleNextZSL()
    }

    private func ensureZSLDir() {
        if let dir = zslDir, FileManager.default.fileExists(atPath: dir.path) { return }
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("zsl_\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        zslDir = dir
    }

    private func clearZSLRing() {
        let urls = zslRing
        let rawPaths = zslRawRing.compactMap { $0["path"] as? String }
        zslRawRing.removeAll(keepingCapacity: true)
        zslRing.removeAll(keepingCapacity: true)
        zslCapturing = false
        captureKind = .none
        let dir = zslDir
        zslDir = nil
        processingQueue.async {
            for u in urls { try? FileManager.default.removeItem(at: u) }
            for p in rawPaths { try? FileManager.default.removeItem(atPath: p) }
            if let dir { try? FileManager.default.removeItem(at: dir) }
        }
    }

    /// Keep at most `activeFrameCount` Apple RAW DNGs on disk; oldest dropped.
    private func pumpZSL() {
        guard zslWanted, isAppActive, !previewSuspended,
              !pipelineBusy, !zslPausedForPipeline, !zslCapturing else { return }
        guard cachedRawPixelFormat != nil
                || photoOutput.availableRawPhotoPixelFormatTypes.first != nil else { return }
        ensureZSLDir()
        guard zslDir != nil else { return }
        zslCapturing = true
        captureKind = .zsl
        if !captureNextRaw(isZSL: true) {
            // captureNextRaw cleared flags; retry ASAP.
            scheduleNextZSL()
        }
    }

    private func scheduleNextZSL() {
        guard zslWanted, !pipelineBusy, !zslPausedForPipeline else { return }
        // No artificial pacing — fire as soon as the session queue can run.
        sessionQueue.async { [weak self] in
            guard let self, self.zslWanted, !self.pipelineBusy, !self.zslPausedForPipeline else { return }
            self.pumpZSL()
        }
    }

    private func ensureReadyBurstDir() {
        if let dir = readyBurstDir,
           FileManager.default.fileExists(atPath: dir.path) {
            return
        }
        readyBurstDir = nil
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("burst_\(UUID().uuidString)", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            readyBurstDir = dir
        } catch {
            readyBurstDir = nil
        }
    }

    func setCamera(_ selection: CameraSelection) {
        guard !isBusy, availableCameras.contains(selection) else { return }
        sessionQueue.async {
            guard selection != self.activeCameraSelection else { return }
            if selection != .front { self.lastBackSelection = selection }
            self.activeCameraSelection = selection
            DispatchQueue.main.async {
                self.cameraSelection = selection
                self.syncLensModeForCameraSelection(selection)
            }
            self.switchCameraDevice(to: selection)
        }
    }

    func setLensZoom(_ mode: LensZoomMode) {
        guard !isBusy else { return }
        let target = lensCameraSelection(for: mode)
        guard availableCameras.contains(target) else { return }
        lensZoomMode = mode
        setZoom(virtualZoom(mode), animated: true)
    }

    func toggleFrontCamera() {
        guard !isBusy else { return }
        sessionQueue.async {
            if self.activeCameraSelection == .front {
                self.setCameraOnSessionQueue(self.lastBackSelection)
            } else {
                self.lastBackSelection = self.activeCameraSelection
                self.setCameraOnSessionQueue(.front)
            }
        }
    }

    private func setCameraOnSessionQueue(_ selection: CameraSelection) {
        guard availableCameras.contains(selection) else { return }
        guard selection != activeCameraSelection else { return }
        if selection != .front { lastBackSelection = selection }
        activeCameraSelection = selection
        DispatchQueue.main.async {
            self.cameraSelection = selection
            self.syncLensModeForCameraSelection(selection)
        }
        switchCameraDevice(to: selection)
    }

    private func syncLensModeForCameraSelection(_ selection: CameraSelection) {
        if selection == .front {
            zoomFactor = 1
        } else if lensFor(zoomFactor) != selection {
            // A switch this did not drive -- the front-camera toggle, or
            // discovery picking a different default -- so adopt the new lens's
            // own framing instead of keeping a zoom it cannot serve.
            zoomFactor = nativeZoom(selection)
        }
        syncLensModeForZoom()
        publishCropZoom()
        settlePreviewZoom(for: selection)
    }

    /// Reconcile the preview scale with the lens that just went live.
    ///
    /// Runs on the main thread from syncLensModeForCameraSelection, i.e. after
    /// the session has actually swapped inputs.
    private func settlePreviewZoom(for selection: CameraSelection) {
        if selection == .front {
            virtualZoomBeforeSwitch = nil
            previewZoom = 1
            return
        }
        let native = nativeZoom(selection)
        let target = max(1, zoomFactor / native)

        guard let before = virtualZoomBeforeSwitch else {
            // Zoom-in ramp already reached this framing, or a switch we did not
            // initiate: adopt the scale without animating.
            previewZoom = target
            return
        }
        virtualZoomBeforeSwitch = nil
        // Start where the old lens left off so the framing is continuous across
        // the swap, then animate outward. Clamped at 1 because the sensor cannot
        // supply a wider field than the lens itself sees.
        previewZoom = max(1, before / native)
        // Commit the snap before the animated change, or SwiftUI coalesces both
        // into one update and the animation has nothing to travel.
        DispatchQueue.main.async {
            withAnimation(.easeInOut(duration: Self.lensZoomDuration)) {
                self.previewZoom = target
            }
        }
    }

    /// Apply a deferred lens switch immediately.
    ///
    /// Both this and setCamera's work land on sessionQueue, and captureBurst
    /// enqueues its own block afterwards, so the device is swapped before any
    /// frame is requested.
    private func flushPendingLensSwitch() {
        guard let pending = pendingLensSwitch else { return }
        pendingLensSwitch = nil
        setCamera(pending.selection)
    }

    private func discoverCamerasAfterSetup() {
        var found: [CameraSelection] = []
        if device(for: .wide) != nil { found.append(.wide) }
        if device(for: .ultraWide) != nil { found.append(.ultraWide) }
        if device(for: .telephoto) != nil { found.append(.telephoto) }
        if device(for: .front) != nil { found.append(.front) }
        if found.isEmpty { found = [.wide] }
        let teleLabel = inferredTelephotoLensLabel()
        let teleZoom = measuredZoomRelativeToWide(.telephoto) ?? 2
        let uwZoom = measuredZoomRelativeToWide(.ultraWide) ?? 0.5
        DispatchQueue.main.async {
            self.availableCameras = found
            self.telephotoLensLabel = teleLabel
            self.telephotoNativeZoom = teleZoom
            self.ultraWideNativeZoom = uwZoom
            if !found.contains(self.cameraSelection) {
                self.cameraSelection = found.first ?? .wide
                self.syncLensModeForCameraSelection(self.cameraSelection)
            }
        }
    }

    private func configureSession() {
        session.beginConfiguration()
        session.automaticallyConfiguresApplicationAudioSession = false
        // .photo is required for Bayer RAW capture on iOS.
        session.sessionPreset = .photo

        if let input = videoInput {
            session.removeInput(input)
            videoInput = nil
        }

        let selection = activeCameraSelection

        guard let dev = device(for: selection),
              let input = try? AVCaptureDeviceInput(device: dev),
              session.canAddInput(input) else {
            session.commitConfiguration()
            DispatchQueue.main.async { self.statusText = "No camera available" }
            return
        }
        session.addInput(input)
        videoInput = input
        device = dev

        if !session.outputs.contains(photoOutput) {
            guard session.canAddOutput(photoOutput) else {
                session.commitConfiguration()
                return
            }
            session.addOutput(photoOutput)
        }
        applyFastCapturePipelineSettings()
        configureRawCaptureLimits()
        refreshExposureRange()
        applyDefaultDeviceModes()

        session.commitConfiguration()
        startPreviewIfNeeded()
        ensureReadyBurstDir()
        DispatchQueue.main.async {
            self.isSessionRunning = self.session.isRunning
            self.applyShutter()
            if self.shutterIsAuto {
                self.startAutoExposureSyncIfNeeded()
            } else {
                self.exposureSyncTimer?.invalidate()
                self.exposureSyncTimer = nil
            }
            if self.cachedRawPixelFormat == nil {
                self.statusText = "RAW capture not supported on this camera"
            }
        }
    }

    private func switchCameraDevice(to selection: CameraSelection) {
        session.beginConfiguration()

        if let input = videoInput {
            session.removeInput(input)
            videoInput = nil
        }

        guard let dev = device(for: selection),
              let input = try? AVCaptureDeviceInput(device: dev),
              session.canAddInput(input) else {
            session.commitConfiguration()
            DispatchQueue.main.async { self.statusText = "Camera unavailable" }
            return
        }
        session.addInput(input)
        videoInput = input
        device = dev

        applyFastCapturePipelineSettings()
        configureRawCaptureLimits()
        refreshExposureRange()
        applyDefaultDeviceModes()

        session.commitConfiguration()
        ensureReadyBurstDir()
        DispatchQueue.main.async {
            self.applyShutter()
            if self.shutterIsAuto {
                self.startAutoExposureSyncIfNeeded()
            } else {
                self.exposureSyncTimer?.invalidate()
                self.exposureSyncTimer = nil
            }
            if self.cachedRawPixelFormat == nil {
                self.statusText = "RAW not supported on \(selection.label)"
            } else {
                self.statusText = ""
            }
        }
    }

    private func refreshExposureRange() {
        guard let d = device else { return }
        let minS = max(CMTimeGetSeconds(d.activeFormat.minExposureDuration), 1e-6)
        let maxS = max(CMTimeGetSeconds(d.activeFormat.maxExposureDuration), minS * 1.01)
        DispatchQueue.main.async {
            self.exposureMinSec = minS
            self.exposureMaxSec = maxS
            self.isoMin = d.activeFormat.minISO
            self.isoMax = d.activeFormat.maxISO
        }
    }

    private func durationFromSlider(_ t: Double, minSec: Double? = nil, maxSec: Double? = nil) -> Double {
        let clamped = min(1.0, max(0.0, t))
        let logMin = log(minSec ?? exposureMinSec)
        let logMax = log(maxSec ?? exposureMaxSec)
        return exp(logMin + clamped * (logMax - logMin))
    }

    private func sliderFromDuration(_ sec: Double) -> Double {
        let clamped = min(exposureMaxSec, max(exposureMinSec, sec))
        let logMin = log(exposureMinSec)
        let logMax = log(exposureMaxSec)
        guard logMax > logMin else { return 0.5 }
        return min(1.0, max(0.0, (log(clamped) - logMin) / (logMax - logMin)))
    }

    private func applyShutter() {
        let isAuto = shutterIsAuto
        let slider = shutterSlider
        let minSec = exposureMinSec
        let maxSec = exposureMaxSec
        sessionQueue.async {
            self.applyShutterOnSessionQueue(isAuto: isAuto, slider: slider, minSec: minSec, maxSec: maxSec)
        }
    }

    private func applyShutterOnSessionQueue(isAuto: Bool, slider: Double, minSec: Double, maxSec: Double) {
        guard let d = device, (try? d.lockForConfiguration()) != nil else { return }
        if isAuto && isoIsAuto {
            if d.isExposureModeSupported(.continuousAutoExposure) {
                d.exposureMode = .continuousAutoExposure
            }
        } else if d.isExposureModeSupported(.custom) {
            let minD = d.activeFormat.minExposureDuration
            let maxD = d.activeFormat.maxExposureDuration
            var t = isAuto
                ? d.exposureDuration
                : CMTimeMakeWithSeconds(durationFromSlider(slider, minSec: minSec, maxSec: maxSec),
                                        preferredTimescale: 1_000_000_000)
            if CMTimeCompare(t, minD) < 0 { t = minD }
            if CMTimeCompare(t, maxD) > 0 { t = maxD }
            // Manual ISO when the user has taken it off auto; otherwise hold
            // whatever the metering had settled on, as before.
            let wanted = isoIsAuto ? d.iso : isoValue
            let iso = min(max(d.activeFormat.minISO, wanted), d.activeFormat.maxISO)
            d.setExposureModeCustom(duration: t, iso: iso, completionHandler: nil)
        } else {
            DispatchQueue.main.async {
                self.statusText = "Manual shutter not supported on this camera"
            }
        }
        d.unlockForConfiguration()
    }

    private func device(for selection: CameraSelection) -> AVCaptureDevice? {
        switch selection {
        case .wide:
            return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        case .ultraWide:
            return AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back)
        case .telephoto:
            return AVCaptureDevice.default(.builtInTelephotoCamera, for: .video, position: .back)
        case .front:
            return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
        }
    }

    /// Framing of `selection` in 1x-wide units, from the field of view the
    /// device reports. nil when either lens is missing or the numbers are not
    /// usable, in which case the caller keeps its default.
    private func measuredZoomRelativeToWide(_ selection: CameraSelection) -> CGFloat? {
        guard let wide = device(for: .wide),
              let other = device(for: selection) else { return nil }
        let wideFOV = Double(wide.activeFormat.videoFieldOfView) * .pi / 180.0
        let otherFOV = Double(other.activeFormat.videoFieldOfView) * .pi / 180.0
        guard wideFOV > 0, otherFOV > 0 else { return nil }
        let zoom = tan(wideFOV * 0.5) / tan(otherFOV * 0.5)
        guard zoom.isFinite, zoom > 0.05, zoom < 100 else { return nil }
        return CGFloat(zoom)
    }

    private func inferredTelephotoLensLabel() -> String {
        guard let wide = device(for: .wide),
              let tele = device(for: .telephoto) else { return "Tele" }
        let wideFOV = Double(wide.activeFormat.videoFieldOfView) * .pi / 180.0
        let teleFOV = Double(tele.activeFormat.videoFieldOfView) * .pi / 180.0
        guard wideFOV > 0, teleFOV > 0, teleFOV < wideFOV else { return "Tele" }
        let zoom = tan(wideFOV * 0.5) / tan(teleFOV * 0.5)
        guard zoom.isFinite, zoom >= 2.0 else { return "Tele" }
        return "\(Int(zoom.rounded()))×"
    }

    private func applyDefaultDeviceModes() {
        guard let d = device, (try? d.lockForConfiguration()) != nil else { return }
        if d.isFocusModeSupported(.continuousAutoFocus) { d.focusMode = .continuousAutoFocus }
        if d.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
            d.whiteBalanceMode = .continuousAutoWhiteBalance
        }
        // Persisted Auto path: continuous AE only when the UI state says Auto.
        if shutterIsAuto, d.isExposureModeSupported(.continuousAutoExposure) {
            d.exposureMode = .continuousAutoExposure
        }
        d.isSubjectAreaChangeMonitoringEnabled = false
        d.unlockForConfiguration()
        applyShutter()
    }

    private func startAutoExposureSyncIfNeeded() {
        exposureSyncTimer?.invalidate()
        guard shutterIsAuto else { return }
        guard isAppActive, !previewSuspended else { return }
        exposureSyncTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            self?.pollAutoExposureForSlider()
        }
    }

    private func pollAutoExposureForSlider() {
        guard shutterIsAuto, !isBusy else { return }
        sessionQueue.async {
            guard let d = self.device else { return }
            let sec = CMTimeGetSeconds(d.exposureDuration)
            guard sec.isFinite, sec > 0 else { return }
            DispatchQueue.main.async {
                self.shutterSlider = self.sliderFromDuration(sec)
            }
        }
    }

    private func startPreviewIfNeeded() {
        guard isAppActive, !previewSuspended, !session.isRunning else { return }
        session.startRunning()
        gyroTracker.start()   // buffer device attitude while the session is live (cheap)
        DispatchQueue.main.async {
            self.isSessionRunning = self.session.isRunning
            self.startAutoExposureSyncIfNeeded()
        }
    }

    // MARK: - Focus / exposure controls

    func focus(at devicePoint: CGPoint) {
        guard !isBusy else { return }
        // A point outside the sensor rectangle is silently ignored by
        // AVFoundation, so clamp rather than letting an edge tap do nothing.
        let p = CGPoint(x: min(1, max(0, devicePoint.x)),
                        y: min(1, max(0, devicePoint.y)))

        // A tap says "work the exposure out for me, here", so it also takes the
        // sliders back to Auto. Setting isoIsAuto runs its didSet, which
        // re-applies the exposure mode; the block below then points it at the
        // tap.
        if !shutterIsAuto || !isoIsAuto {
            shutterIsAuto = true
            isoIsAuto = true
            persistShutterState()
        }

        sessionQueue.async {
            guard let d = self.device, (try? d.lockForConfiguration()) != nil else { return }

            if d.isFocusPointOfInterestSupported {
                d.focusPointOfInterest = p
                // One-shot at the tap, with subject-area monitoring below to
                // hand focus back to continuous once the scene moves on.
                if d.isFocusModeSupported(.autoFocus) {
                    d.focusMode = .autoFocus
                } else if d.isFocusModeSupported(.continuousAutoFocus) {
                    d.focusMode = .continuousAutoFocus
                }
            }

            if d.isExposurePointOfInterestSupported {
                d.exposurePointOfInterest = p
            }
            // .continuousAutoExposure, NOT .autoExpose. autoExpose is one-shot:
            // it meters once and leaves the device in .locked, so a single tap
            // froze exposure for the rest of the session -- the camera stopped
            // responding to light entirely. The point of interest persists under
            // continuous metering anyway, and the metering stays weighted to it,
            // so nothing is lost by not locking.
            if d.isExposureModeSupported(.continuousAutoExposure) {
                d.exposureMode = .continuousAutoExposure
            }

            d.isSubjectAreaChangeMonitoringEnabled = true
            d.unlockForConfiguration()
        }

        // Back on Auto, so the shutter readout has to start tracking again.
        startAutoExposureSyncIfNeeded()
    }

    /// The scene changed enough that the tapped subject is probably gone.
    ///
    /// Without this observer, isSubjectAreaChangeMonitoringEnabled does nothing
    /// at all -- it only asks AVFoundation to post the notification. Focus would
    /// stay fixed wherever it was last tapped.
    @objc private func subjectAreaDidChange(_ note: Notification) {
        guard !isBusy else { return }
        guard let changed = note.object as? AVCaptureDevice else { return }
        sessionQueue.async {
            guard let d = self.device, d === changed,
                  (try? d.lockForConfiguration()) != nil else { return }
            let centre = CGPoint(x: 0.5, y: 0.5)
            if d.isFocusPointOfInterestSupported { d.focusPointOfInterest = centre }
            if d.isFocusModeSupported(.continuousAutoFocus) { d.focusMode = .continuousAutoFocus }
            if d.isExposurePointOfInterestSupported { d.exposurePointOfInterest = centre }
            // Only reclaim exposure if the user has not since gone manual.
            if self.shutterIsAuto, self.isoIsAuto,
               d.isExposureModeSupported(.continuousAutoExposure) {
                d.exposureMode = .continuousAutoExposure
            }
            d.isSubjectAreaChangeMonitoringEnabled = false
            d.unlockForConfiguration()
        }
    }

    // MARK: - Preview zoom

    /// Scale applied to the preview layer, in units of the active device's own
    /// framing. 1 means "show what this lens sees".
    ///
    /// 2x is produced by centre-cropping the RAW during processing, not by the
    /// device, so without this the preview showed the full wide frame while the
    /// output was a 2x crop -- the framing on screen was not the framing saved.
    /// Deliberately not videoZoomFactor: that would risk the device cropping the
    /// RAW too and compounding with the crop the pipeline already applies.
    ///
    /// Animated changes go through withAnimation in the mutating methods; plain
    /// assignments snap. The view attaches no .animation modifier, so which
    /// transitions animate is decided here rather than by SwiftUI heuristics.
    @Published private(set) var previewZoom: CGFloat = 1

    /// Framing shown just before a pending device switch, for the zoom-out case
    /// where the new lens must start at the old framing and animate outward.
    private var virtualZoomBeforeSwitch: CGFloat?
    /// Lens whose switch is deferred until the zoom-in ramp finishes. The UI
    /// already shows this mode as selected, so a shutter press inside the ramp
    /// has to apply it first or the burst comes off the previous lens.
    private var pendingLensSwitch: (mode: LensZoomMode, selection: CameraSelection)?

    static let lensZoomDuration: Double = 0.28

    // MARK: - Continuous zoom

    /// Magnification in 1x-wide-lens units. The single source of truth for both
    /// the preview scale and the crop the pipeline applies, so the framing on
    /// screen is the framing that gets saved at every magnification, not just at
    /// the 1x and 2x stops.
    @Published private(set) var zoomFactor: CGFloat = 1
    /// The zoom slider is transient: a pinch summons it and it fades again.
    @Published private(set) var zoomUIVisible = false
    private var zoomHideWork: DispatchWorkItem?

    /// Cropping harder than this off the active lens leaves too little sensor
    /// for the merge to work with -- at 6x a 12 MP frame is a 0.34 MP crop, and
    /// even doubled that is under 1.4 MP out.
    static let maxCropZoom: CGFloat = 6

    var minZoom: CGFloat {
        availableCameras.contains(.ultraWide) ? ultraWideNativeZoom : 1
    }

    var maxZoom: CGFloat {
        let widest: CGFloat = availableCameras.contains(.telephoto) ? telephotoNativeZoom : 1
        return widest * Self.maxCropZoom
    }

    /// Whether the zoom is sitting on one of the lens buttons, within a
    /// tolerance, so the chip can highlight without needing an exact float.
    func isAtZoom(_ z: CGFloat) -> Bool { abs(zoomFactor - z) < 0.02 }

    /// Longest lens whose own field of view still contains this magnification.
    ///
    /// Always the largest that fits, so the crop is inward from a lens that
    /// really sees the framing rather than an upscale of a narrower one.
    private func lensFor(_ z: CGFloat) -> CameraSelection {
        if availableCameras.contains(.telephoto), z >= telephotoNativeZoom - 1e-4 {
            return .telephoto
        }
        if availableCameras.contains(.wide), z >= 1 - 1e-4 { return .wide }
        if availableCameras.contains(.ultraWide) { return .ultraWide }
        return .wide
    }

    /// Crop the pipeline must apply on the active lens to realise `zoomFactor`.
    /// 1 at each lens's native framing, rising to maxCropZoom before the next
    /// lens takes over.
    var cropZoom: CGFloat {
        guard cameraSelection != .front else { return 1 }
        return max(1, zoomFactor / nativeZoom(cameraSelection))
    }

    func setZoom(_ requested: CGFloat, animated: Bool = false) {
        guard !isBusy else { return }
        let z = min(maxZoom, max(minZoom, requested))
        let from = zoomFactor
        guard abs(z - from) > 1e-5 || lensFor(z) != cameraSelection else { return }
        let target = lensFor(z)
        zoomFactor = z
        syncLensModeForZoom()
        publishCropZoom()

        if target == cameraSelection {
            pendingLensSwitch = nil
            let scale = max(1, z / nativeZoom(target))
            if animated {
                withAnimation(.easeInOut(duration: Self.lensZoomDuration)) { previewZoom = scale }
            } else {
                previewZoom = scale
            }
            return
        }

        if !animated {
            // Pinching across a lens boundary. Keep tracking the fingers on the
            // lens that is still live -- previewZoom is in units of the current
            // lens, so the framing stays continuous -- and let settlePreviewZoom
            // re-base it when the new one arrives.
            previewZoom = max(1, z / nativeZoom(cameraSelection))
            pendingLensSwitch = nil
            virtualZoomBeforeSwitch = nil
            setCamera(target)
            return
        }

        if z > from {
            // Zooming in past this lens: ramp the current feed up to the new
            // framing first, then swap the device underneath at matching scale.
            withAnimation(.easeInOut(duration: Self.lensZoomDuration)) {
                previewZoom = max(1, z / nativeZoom(cameraSelection))
            }
            pendingLensSwitch = (lensZoomMode, target)
            DispatchQueue.main.asyncAfter(deadline: .now() + Self.lensZoomDuration) {
                guard let pending = self.pendingLensSwitch, pending.selection == target else { return }
                self.pendingLensSwitch = nil
                self.setCamera(target)
            }
        } else {
            virtualZoomBeforeSwitch = from
            pendingLensSwitch = nil
            setCamera(target)
        }
    }

    /// Reveal the zoom slider and restart its fade-out.
    func showZoomUI() {
        zoomHideWork?.cancel()
        if !zoomUIVisible {
            withAnimation(.easeOut(duration: 0.18)) { zoomUIVisible = true }
        }
        let work = DispatchWorkItem { [weak self] in
            withAnimation(.easeInOut(duration: 0.35)) { self?.zoomUIVisible = false }
        }
        zoomHideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.2, execute: work)
    }

    private func syncLensModeForZoom() {
        if abs(zoomFactor - ultraWideNativeZoom) < 0.02 { lensZoomMode = .ultraWide }
        else if abs(zoomFactor - 1) < 0.02 { lensZoomMode = .wide1x }
        else if abs(zoomFactor - 2) < 0.02 { lensZoomMode = .wide2x }
        else if abs(zoomFactor - telephotoNativeZoom) < 0.02 { lensZoomMode = .telephoto }
    }

    /// Hand the crop to the session queue, which is where capture reads it.
    /// Reading the published value from that queue instead would be a race.
    private func publishCropZoom() {
        let c = cropZoom
        sessionQueue.async { self.activeCropZoom = c }
    }

    /// Native framing of each lens in 1x-wide units, measured from field of view
    /// at discovery. Defaults are the common iPhone values, replaced with real
    /// numbers once the devices are known.
    @Published private(set) var ultraWideNativeZoom: CGFloat = 0.5
    @Published private(set) var telephotoNativeZoom: CGFloat = 2

    private func nativeZoom(_ selection: CameraSelection) -> CGFloat {
        switch selection {
        case .ultraWide: return ultraWideNativeZoom
        case .telephoto: return telephotoNativeZoom
        case .wide, .front: return 1
        }
    }

    private func virtualZoom(_ mode: LensZoomMode) -> CGFloat {
        switch mode {
        case .ultraWide: return ultraWideNativeZoom
        case .wide1x: return 1
        case .wide2x: return 2
        case .telephoto: return telephotoNativeZoom
        }
    }

    private func lensCameraSelection(for mode: LensZoomMode) -> CameraSelection {
        switch mode {
        case .ultraWide: return .ultraWide
        case .wide1x, .wide2x: return .wide
        case .telephoto: return .telephoto
        }
    }

    // MARK: - Capture burst

    func captureBurst() {
        guard !isBusy else { return }
        flushPendingLensSwitch()
        playShutterSound()

        let total = frameCount
        let lens = zoomFactor < 1 ? String(format: "%.1fx", Double(zoomFactor))
                                  : String(format: "%gx", Double((zoomFactor * 10).rounded() / 10))
        isBusy = true
        isCapturing = true
        isProcessing = false
        progress = 0
        captureFraction = 0
        burstPreviewThumb = nil

        sessionQueue.async(qos: .userInteractive) {
            self.pipelineBusy = true
            self.pauseZSLForProcessing()
            if self.cachedRawPixelFormat == nil {
                self.cachedRawPixelFormat = self.photoOutput.availableRawPhotoPixelFormatTypes.first
            }
            guard self.cachedRawPixelFormat != nil else {
                self.resumeZSLAfterProcessing()
                DispatchQueue.main.async {
                    self.isBusy = false
                    self.isCapturing = false
                    self.statusText = "RAW capture not supported on this camera"
                }
                return
            }

            // ZSL path: process ring DNGs in place (no copyItem — that was the slow path).
            let zslRawReady = self.zslRawRing.count >= self.activeFrameCount
            let zslDNGReady = self.zslRing.count >= self.activeFrameCount
            if self.zslEnabled && (zslRawReady || zslDNGReady) {
                self.zslCapturing = false
                self.captureKind = .none
                let n = self.activeFrameCount
                let takeRaw = zslRawReady ? Array(self.zslRawRing.suffix(n)) : []
                let takeDNG = zslRawReady ? [] : Array(self.zslRing.suffix(n))
                if zslRawReady {
                    self.zslRawRing.removeLast(n)
                } else {
                    self.zslRing.removeLast(n)
                }
                let readyLeft = max(self.zslRawRing.count, self.zslRing.count)
                // Output-only folder (inputs stay in the ZSL ring dir until processBurst cleans up).
                self.ensureReadyBurstDir()
                guard let dir = self.readyBurstDir else {
                    // Put frames back so the buffer is not lost on folder failure.
                    if zslRawReady {
                        self.zslRawRing.append(contentsOf: takeRaw)
                    } else {
                        self.zslRing.append(contentsOf: takeDNG)
                    }
                    self.resumeZSLAfterProcessing()
                    DispatchQueue.main.async {
                        self.isBusy = false
                        self.isCapturing = false
                        self.zslBufferReady = max(self.zslRawRing.count, self.zslRing.count)
                        self.statusText = "Could not create capture folder"
                    }
                    return
                }
                self.burstDir = dir
                self.readyBurstDir = nil
                self.capturedRawFrames = takeRaw
                self.capturedDNGs = takeDNG
                DispatchQueue.main.async {
                    self.zslBufferReady = readyLeft
                    self.statusText = "ZSL \(n) frames · \(lens)"
                    self.progress = 0.12
                    self.isCapturing = false
                    self.isProcessing = true
                }
                self.processingQueue.async { self.processBurst() }
                self.ensureReadyBurstDir()
                return
            }

            DispatchQueue.main.async {
                self.statusText = "Capturing \(total) frames · \(lens)"
            }

            self.ensureReadyBurstDir()
            guard let dir = self.readyBurstDir else {
                self.resumeZSLAfterProcessing()
                DispatchQueue.main.async {
                    self.isBusy = false
                    self.isCapturing = false
                    self.statusText = "Could not create capture folder"
                }
                return
            }
            self.burstDir = dir
            self.readyBurstDir = nil
            self.capturedRawFrames.removeAll(keepingCapacity: true)
            self.capturedDNGs.removeAll(keepingCapacity: true)
            self.frameCaptureTimes.removeAll(keepingCapacity: true)
            self.burstInputMode = .undecided
            self.currentBurstTotal = self.activeFrameCount
            self.capturesRequested = 0
            self.capturesProcessed = 0
            self.oisActiveFrames = 0
            self.pendingBurstPreview = nil
            self.captureKind = .burst
            self.zslCapturing = false

            self.lockForBurst {
                self.captureNextRaw(isZSL: false)
                self.ensureReadyBurstDir()
            }
        }
    }

    private func abortBurst(_ message: String) {
        sessionQueue.async {
            let dir = self.burstDir
            self.burstDir = nil
            self.capturesRequested = self.currentBurstTotal
            self.capturesProcessed = self.currentBurstTotal
            self.capturedRawFrames.removeAll(keepingCapacity: true)
            self.capturedDNGs.removeAll(keepingCapacity: true)
            self.frameCaptureTimes.removeAll(keepingCapacity: true)
            self.burstInputMode = .undecided
            self.captureKind = .none
            self.removeBurstDir(dir)
            self.ensureReadyBurstDir()
            self.resumeZSLAfterProcessing()
            if let d = self.device, (try? d.lockForConfiguration()) != nil {
                if d.isFocusModeSupported(.continuousAutoFocus) { d.focusMode = .continuousAutoFocus }
                if d.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                    d.whiteBalanceMode = .continuousAutoWhiteBalance
                }
                self.applyShutterOnSessionQueue(
                    isAuto: self.shutterIsAuto,
                    slider: self.shutterSlider,
                    minSec: self.exposureMinSec,
                    maxSec: self.exposureMaxSec
                )
                d.unlockForConfiguration()
            }
            if self.isAppActive && !self.previewSuspended {
                self.startPreviewIfNeeded()
            }
            DispatchQueue.main.async {
                self.isBusy = false
                self.isCapturing = false
                self.isProcessing = false
                self.progress = 0
                self.statusText = message
            }
        }
    }

    /// Locks focus, white balance and exposure for the burst, then calls `start`.
    ///
    /// `start` is a completion rather than something the caller runs next: when the
    /// exposure is being changed, the sensor is not at the new duration until
    /// setExposureModeCustom's handler fires. Capturing before that would put the
    /// first frames at the metered exposure and the rest at the shortened one, and
    /// a photometric step partway through a burst is precisely what the robustness
    /// mask is built to reject -- the affected frames score as motion and are
    /// dropped, which can leave the merge with nothing.
    private func lockForBurst(then start: @escaping () -> Void) {
        guard let d = device, (try? d.lockForConfiguration()) != nil else {
            // A burst that cannot lock still runs, unlocked, as it always did.
            start()
            return
        }
        if d.isFocusModeSupported(.locked) { d.focusMode = .locked }
        if d.isWhiteBalanceModeSupported(.locked) { d.whiteBalanceMode = .locked }

        // Only when metering chose the exposure. A manual shutter is the user's own
        // number and applyShutterOnSessionQueue has already put the device in custom
        // mode with it; overriding that here would fight them.
        let speedUp = Self.burstShutterSpeedUp
        guard shutterIsAuto, speedUp > 1.0, d.isExposureModeSupported(.custom) else {
            if shutterIsAuto, d.isExposureModeSupported(.locked) { d.exposureMode = .locked }
            d.unlockForConfiguration()
            start()
            return
        }

        let metered = d.exposureDuration
        let meteredISO = d.iso
        var wanted = CMTimeMultiplyByFloat64(metered, multiplier: 1.0 / speedUp)
        let minD = d.activeFormat.minExposureDuration
        let maxD = d.activeFormat.maxExposureDuration
        if CMTimeCompare(wanted, minD) < 0 { wanted = minD }
        if CMTimeCompare(wanted, maxD) > 0 { wanted = maxD }

        // Gain stays exactly where metering put it. The shorter exposure is
        // therefore a real reduction in light, not a shutter/ISO trade: the frames
        // -- and the merged DNG -- come out about one stop darker at a 2x factor.
        // For a raw workflow that is the better half of the trade, because the
        // exposure is lifted later on merged data where the burst has already
        // averaged the noise down, instead of being paid for per frame in gain.
        let iso = min(max(d.activeFormat.minISO, meteredISO), d.activeFormat.maxISO)

        // One-shot, so neither route below can start the burst twice. Both run on
        // sessionQueue, which serialises the check.
        var started = false
        let begin: () -> Void = {
            if started { return }
            started = true
            start()
        }

        d.setExposureModeCustom(duration: wanted, iso: iso) { [weak self] _ in
            guard let self = self else { return }
            self.sessionQueue.async { begin() }
        }
        // Fallback for a completion handler that never arrives, which would
        // otherwise hang the shutter for good.
        //
        // The timeout has to sit well clear of how long the change actually takes,
        // and an earlier version of this used 0.5s and did not. In low light the
        // preview runs at a few frames per second, so applying a new duration can
        // take several hundred milliseconds; the fallback then fired DURING the
        // transition and started the burst mid-ramp, giving frame 0 one exposure
        // and the rest another. The robustness mask read that step as motion,
        // rejected every comparison frame, and the burst failed outright with
        // nothing merged.
        //
        // Two seconds cannot land inside the transition. That matters more than the
        // delay, because the two ways this can end are both safe: if the change
        // never applied the device is still at the metered duration for every
        // frame, and if it applied but the callback was lost the device is at the
        // requested one for every frame. Either way the burst is photometrically
        // consistent, which is the property the merge needs. Only the middle of the
        // ramp is dangerous, and this is far past it.
        sessionQueue.asyncAfter(deadline: .now() + 2.0) { begin() }

        d.unlockForConfiguration()
    }

    private func unlockAfterBurst() {
        sessionQueue.async {
            // Leave speed/responsive pipeline warm for the next shutter.
            guard let d = self.device, (try? d.lockForConfiguration()) != nil else { return }
            if d.isFocusModeSupported(.continuousAutoFocus) { d.focusMode = .continuousAutoFocus }
            if d.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                d.whiteBalanceMode = .continuousAutoWhiteBalance
            }
            self.applyShutterOnSessionQueue(
                isAuto: self.shutterIsAuto,
                slider: self.shutterSlider,
                minSec: self.exposureMinSec,
                maxSec: self.exposureMaxSec
            )
            d.unlockForConfiguration()
        }
    }

    @discardableResult
    private func captureNextRaw(isZSL: Bool = false) -> Bool {
        if !isZSL, capturesRequested >= currentBurstTotal { return false }
        guard let rawFormat = cachedRawPixelFormat
                ?? photoOutput.availableRawPhotoPixelFormatTypes.first else {
            if isZSL {
                zslCapturing = false
                captureKind = .none
            } else {
                abortBurst("RAW capture unavailable")
            }
            return false
        }
        cachedRawPixelFormat = rawFormat
        // OIS During Burst (GCam mode). iOS only lets an app turn lens stabilization
        // on explicitly for a BRACKETED capture, so the frames are taken as RAW brackets
        // of up to maxBracketedCapturePhotoCount, each element at exactly the current
        // exposure and ISO (the burst's locked values), with isLensStabilizationEnabled.
        // Every photo still arrives through didFinishProcessingPhoto and the next
        // bracket starts from didFinishCaptureFor, as for single frames.
        if tuningParams.gcam_burst_ois && tuningParams.robustness_gcam_enabled &&
            photoOutput.isLensStabilizationDuringBracketedCaptureSupported {
            let maxN = max(1, photoOutput.maxBracketedCapturePhotoCount)
            let n = isZSL ? 1 : max(1, min(maxN, currentBurstTotal - capturesRequested))
            let items: [AVCaptureBracketedStillImageSettings] = (0..<n).map { _ in
                AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                    exposureDuration: AVCaptureDevice.currentExposureDuration,
                    iso: AVCaptureDevice.currentISO)
            }
            let bracket = AVCapturePhotoBracketSettings(rawPixelFormatType: rawFormat,
                                                        processedFormat: nil,
                                                        bracketedSettings: items)
            bracket.isLensStabilizationEnabled = true
            bracket.flashMode = .off
            bracket.photoQualityPrioritization = .speed
            bracket.isAutoStillImageStabilizationEnabled = false
            applyRawCaptureLimits(to: bracket)
            applyShutterSoundSuppression(to: bracket)
            if !isZSL { capturesRequested += n }
            photoOutput.capturePhoto(with: bracket, delegate: self)
            return true
        }
        let firstOfBurst = !isZSL && capturesRequested == 0
        if !isZSL { capturesRequested += 1 }
        let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFormat)
        settings.flashMode = .off
        settings.photoQualityPrioritization = .speed
        // RAW must stay unprocessed — forcing SIS on Bayer RAW aborts capturePhoto.
        settings.isAutoStillImageStabilizationEnabled = false
        // A small processed preview alongside the first RAW frame, for the thumbnail
        // shown while the merge runs (the RAW itself is untouched).
        if firstOfBurst, let fmt = settings.availablePreviewPhotoPixelFormatTypes.first {
            settings.previewPhotoFormat = [kCVPixelBufferPixelFormatTypeKey as String: fmt,
                                           kCVPixelBufferWidthKey as String: 320,
                                           kCVPixelBufferHeightKey as String: 320]
        }
        applyRawCaptureLimits(to: settings)
        applyShutterSoundSuppression(to: settings)
        photoOutput.capturePhoto(with: settings, delegate: self)
        return true
    }

    private func configureRawCaptureLimits() {
        cachedRawPixelFormat = photoOutput.availableRawPhotoPixelFormatTypes.first
        if #available(iOS 16.0, *) {
            photoOutput.isHighResolutionCaptureEnabled = false
            cachedMaxPhotoDimensions = preferredRawDimensions()
            if let dims = cachedMaxPhotoDimensions {
                photoOutput.maxPhotoDimensions = dims
                // Compile the MPSGraph FFT plan now, seconds before any shutter
                // press. It takes ~1100ms at 12MP and is otherwise paid by the
                // reference frame of the first burst after launch. Off the
                // session queue so it never delays configuration.
                // userInitiated, not utility: the profile showed ref:grey(gpu)
                // at 343ms against 79ms for comparison frames, meaning the
                // shutter was still waiting on this compile. Utility can be
                // scheduled onto efficiency cores and preempted, which is
                // exactly wrong for something the first capture blocks on.
                DispatchQueue.global(qos: .userInitiated).async {
                    // 62 compute pipeline states, built behind a once_flag whose
                    // first caller used to be the shutter itself.
                    SRBridge.prewarmGPU()
                    SRBridge.prewarmFFTWidth(Int(dims.width), height: Int(dims.height))
                }
            }
        } else {
            cachedMaxPhotoDimensions = nil
        }
    }

    private func applyRawCaptureLimits(to settings: AVCapturePhotoSettings) {
        if #available(iOS 16.0, *) {
            settings.isHighResolutionPhotoEnabled = false
            if let dims = cachedMaxPhotoDimensions ?? preferredRawDimensions() {
                settings.maxPhotoDimensions = dims
            }
        }
    }

    @available(iOS 16.0, *)
    private func preferredRawDimensions() -> CMVideoDimensions? {
        let preferred = CMVideoDimensions(width: 4032, height: 3024)
        let supported = device?.activeFormat.supportedMaxPhotoDimensions ?? []
        if supported.isEmpty { return nil }
        for d in supported where d.width == preferred.width && d.height == preferred.height {
            return preferred
        }
        let maxPixels: Int64 = 15_000_000
        var best: CMVideoDimensions?
        var bestPixels: Int64 = 0
        for d in supported {
            let px = Int64(d.width) * Int64(d.height)
            if px <= maxPixels && px >= bestPixels {
                best = d
                bestPixels = px
            }
        }
        return best
    }

    // MARK: - Processing

    /// Remove leftover burst folders (~500 MB each) from tmp after crashes or older builds.
    /// Call on sessionQueue. Preserves the pre-created ready folder and any in-flight burst.
    private func purgeStaleCaptureFiles() {
        let keep = Set([readyBurstDir?.path, burstDir?.path].compactMap { $0 })
        let fm = FileManager.default
        let roots = [fm.temporaryDirectory]
            + (fm.urls(for: .cachesDirectory, in: .userDomainMask).first.map { [$0] } ?? [])
        for root in roots {
            guard let entries = try? fm.contentsOfDirectory(
                at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
            for url in entries {
                let name = url.lastPathComponent
                guard name.hasPrefix("burst_") || name.hasSuffix("_cache") else { continue }
                if keep.contains(url.path) { continue }
                try? fm.removeItem(at: url)
            }
        }
        ensureReadyBurstDir()
    }

    private func removeBurstDir(_ dir: URL?) {
        guard let dir else { return }
        let path = dir.path
        processingQueue.async {
            try? FileManager.default.removeItem(atPath: path)
        }
    }

    /// DNGs chosen through the import picker, processed instead of a capture.
    /// Capped at maxFrameCount; the pipeline holds every frame through the merge.
    @Published var importedDNGs: [URL] = []

    /// Process a set of DNGs the user picked. Always at 2x, since importing is
    /// a deliberate act and the extra resolution is the reason to do it.
    /// Returns true when processing actually started (so the caller can count it
    /// against the free daily limit); false when it no-ops (busy, or < 2 DNGs).
    @discardableResult
    func processImportedDNGs(_ urls: [URL]) -> Bool {
        guard !isBusy else { return false }
        let dngs = urls.filter { $0.pathExtension.lowercased() == "dng" }
        guard dngs.count >= 2 else {
            finish(success: false, message: "Pick at least 2 DNG files")
            return false
        }
        importedDNGs = Array(dngs.prefix(Self.maxFrameCount))
        // Honour the user's 12MP/48MP selection (the resolution control) for
        // imports too, instead of forcing 48MP and silently overwriting it.
        isBusy = true
        isCapturing = false
        isProcessing = true
        progress = 0
        statusText = "Processing \(importedDNGs.count) imported DNGs"
        processingQueue.async { [weak self] in self?.processBurst() }
        return true
    }

    private func processBurst() {
        let rawFrames = capturedRawFrames
        var paths = capturedDNGs.map { $0.path }
        var usingDocDNGs = false

        // DNGs the user picked explicitly. This used to scan Documents and
        // silently take over whenever it found two or more, which meant a
        // stray file changed what the shutter did.
        if importedDNGs.count >= 2 {
            paths = importedDNGs.map { $0.path }.sorted()
            usingDocDNGs = true
        }

        let burstDir = self.burstDir
        guard rawFrames.count >= 2 || paths.count >= 2 else {
            removeBurstDir(burstDir)
            self.burstDir = nil
            finish(success: false, message: "Not enough frames captured")
            return
        }
        // Documents debug DNGs: no centre-crop, to match the full-frame Python run.
        let cropZoomForCapture: Float = usingDocDNGs ? 1 : Float(max(1, activeCropZoom))
        // The output-resolution choice only means anything when nothing is
        // cropped away; any zoom is realised as crop-then-2x, which is what the
        // 2x lens button always did and is now what every magnification does.
        // Imports honour the 12MP / 48MP choice too (they used to be forced to 48MP).
        let useSelectedOutputScale = cropZoomForCapture <= 1.0001
        let algorithmScale: Float = useSelectedOutputScale
            ? outputResolutionMode.algorithmScale
            : 2.0
        let outputName = algorithmScale <= 1.01 ? "handheld_sr_x1.dng" : "handheld_sr_x2.dng"
        let outURL = (burstDir ?? FileManager.default.temporaryDirectory)
            .appendingPathComponent(outputName)

        DispatchQueue.main.async {
            self.isCapturing = false
            self.isProcessing = true
            self.statusText = "Processing…"
            self.noiseDiagText = ""
            self.progress = 0.15
        }

        let tuningDict: [String: NSNumber] = [
            "r_t": NSNumber(value: tuningParams.r_t),
            "r_s1": NSNumber(value: tuningParams.r_s1),
            "r_s2": NSNumber(value: tuningParams.r_s2),
            "r_Mt": NSNumber(value: tuningParams.r_Mt),
            "alignment_grey_fft": NSNumber(value: tuningParams.alignment_grey_fft),
            "hf_min_texture_snr": NSNumber(value: tuningParams.hf_min_texture_snr),
            "flow_regularize_aperture_ratio": NSNumber(value: tuningParams.flow_regularize_aperture_ratio),
            "flow_reject_1d_ambiguity_ratio": NSNumber(value: tuningParams.flow_reject_1d_ambiguity_ratio),
            "k_detail": NSNumber(value: tuningParams.k_detail),
            "k_denoise": NSNumber(value: tuningParams.k_denoise),
            "k_stretch": NSNumber(value: tuningParams.k_stretch),
            "k_shrink": NSNumber(value: tuningParams.k_shrink),
            "kernel_tensor16": NSNumber(value: tuningParams.kernel_tensor16),
            "wronski_raw_res_min": NSNumber(value: tuningParams.wronski_raw_res_min),
            "wronski_motion_boost": NSNumber(value: tuningParams.wronski_motion_boost),
            "wronski_alg6_moving_stats": NSNumber(value: tuningParams.wronski_alg6_moving_stats),
            "srsr_enabled": NSNumber(value: tuningParams.srsr_enabled),
            "srsr_denoise": NSNumber(value: tuningParams.srsr_denoise),
            "srsr_unblocker": NSNumber(value: tuningParams.srsr_unblocker),
            "srsr_align_overlap16": NSNumber(value: tuningParams.srsr_align_overlap16),
            "rawlens_mfsr_enabled": NSNumber(value: tuningParams.rawlens_mfsr_enabled),
            "rawlens_lkr_enabled": NSNumber(value: tuningParams.rawlens_lkr_enabled),
            "wronskietal_enabled": NSNumber(value: tuningParams.wronskietal_enabled),
            "gcam63_sabre_enabled": NSNumber(value: tuningParams.gcam63_sabre_enabled),
            "gcam63_sabre_save_mask": NSNumber(value: tuningParams.gcam63_sabre_save_mask),
            "gcam63_robustness": NSNumber(value: tuningParams.gcam63_robustness),
            "gcam63_rob_mult_rgb": Self.gcam63Tuned(tuningParams.gcam63_rob_mult_rgb, 0.15),
            "gcam63_rob_mult_green": Self.gcam63Tuned(tuningParams.gcam63_rob_mult_green, 1.5),
            "gcam63_rob_green_ratio": Self.gcam63Tuned(tuningParams.gcam63_rob_green_ratio, 3.0),
            "gcam63_rob_boost": Self.gcam63Tuned(tuningParams.gcam63_rob_boost, 6.0),
            "gcam63_rob_boost_var": Self.gcam63Tuned(tuningParams.gcam63_rob_boost_var, 25.0),
            "gcam63_rob_motion_factor": Self.gcam63Tuned(tuningParams.gcam63_rob_motion_factor, 0.0001),
            "gcam63_rob_unb_factor": Self.gcam63Tuned(tuningParams.gcam63_rob_unb_factor, 0.0001),
            "gcam63_rob_unb_scale": Self.gcam63Tuned(tuningParams.gcam63_rob_unb_scale, 0.2),
            "gcam63_rob_unb_offset": Self.gcam63Tuned(tuningParams.gcam63_rob_unb_offset, 0.45),
            "gcam63_rob_dilate_div": Self.gcam63Tuned(tuningParams.gcam63_rob_dilate_div, 3.0),
            "gcam63_rob_noise_mult": Self.gcam63Tuned(tuningParams.gcam63_rob_noise_mult, 1.0),
            "gcam63_rob_wscale_mult": Self.gcam63Tuned(tuningParams.gcam63_rob_wscale_mult, 1.0),
            // Robustness stress test (Google's alignment corruption, exact): p / sigma passed 1:1
            "gcam63_stress": NSNumber(value: tuningParams.gcam63_sabre_enabled && tuningParams.gcam63_stress),
            "gcam63_stress_p": NSNumber(value: tuningParams.gcam63_stress_p),
            "gcam63_stress_sigma": NSNumber(value: tuningParams.gcam63_stress_sigma),
            // JPEG output: the SABRE engine runs the GCam 6.3 finishing port and writes <stem>.gcam63.jpg
            "gcam63_sabre_jpeg": NSNumber(value: tuningParams.gcam63_sabre_enabled && exportFormat == .jpg),
            "wronskietal_unblocker": NSNumber(value: tuningParams.wronskietal_unblocker),
            "wronskietal_edge_shift": NSNumber(value: tuningParams.wronskietal_edge_shift),
            "wronskietal_gcam63_align": NSNumber(value: tuningParams.wronskietal_gcam63_align),
            "wronskietal_sabre_mult_rgb": NSNumber(value: tuningParams.wronskietal_sabre_mult_rgb),
            "wronskietal_sabre_mult_green": NSNumber(value: tuningParams.wronskietal_sabre_mult_green),
            "wronskietal_sabre_green_only_ratio": NSNumber(value: tuningParams.wronskietal_sabre_green_only_ratio),
            "wronskietal_sabre_boost": NSNumber(value: tuningParams.wronskietal_sabre_boost),
            "wronskietal_sabre_boost_var_ratio": NSNumber(value: tuningParams.wronskietal_sabre_boost_var_ratio),
            "wronskietal_sabre_motion_factor": NSNumber(value: tuningParams.wronskietal_sabre_motion_factor),
            "wronskietal_sabre_unblocker_factor": NSNumber(value: tuningParams.wronskietal_sabre_unblocker_factor),
            "wronskietal_sabre_unblocker_scale": NSNumber(value: tuningParams.wronskietal_sabre_unblocker_scale),
            "wronskietal_sabre_unblocker_offset": NSNumber(value: tuningParams.wronskietal_sabre_unblocker_offset),
            "wronskietal_sabre_dilate_divisor": NSNumber(value: tuningParams.wronskietal_sabre_dilate_divisor),
            "rawlens_mfsr_fuze_merge": NSNumber(value: tuningParams.rawlens_mfsr_fuze_merge),
            "rawlens_mfsr_k_detail": NSNumber(value: tuningParams.rawlens_mfsr_k_detail),
            "rawlens_mfsr_k_denoise": NSNumber(value: tuningParams.rawlens_mfsr_k_denoise),
            "rawlens_mfsr_tile_size": NSNumber(value: tuningParams.rawlens_mfsr_tile_size),
            "rawlens_mfsr_sigma_floor": NSNumber(value: tuningParams.rawlens_mfsr_sigma_floor),
            "rawlens_mfsr_colour_diff": NSNumber(value: tuningParams.rawlens_mfsr_colour_diff),
            "frame_drop_enabled": NSNumber(value: tuningParams.frame_drop_enabled),
            "frame_drop_radius": NSNumber(value: tuningParams.frame_drop_radius),
            "frame_drop_tile_score": NSNumber(value: tuningParams.frame_drop_tile_score),
            "frame_drop_max_bad_pct": NSNumber(value: tuningParams.frame_drop_max_bad_pct),
            "frame_drop_min_frames": NSNumber(value: tuningParams.frame_drop_min_frames),
            "snr_auto_tune": NSNumber(value: tuningParams.snr_auto_tune),
            "alignment_tile_size": NSNumber(value: tuningParams.alignment_tile_size),
            "coarsest_search_radius_delta": NSNumber(value: tuningParams.coarsest_search_radius_delta),
            "coarsest_search_radius_fixed4": NSNumber(value: tuningParams.coarsest_search_radius_fixed4),
            "global_prealignment_enabled": NSNumber(value: tuningParams.global_prealignment_enabled),
            "global_prealignment_choose_reference": NSNumber(value: tuningParams.global_prealignment_choose_reference),
            "global_prealignment_rotation_range_deg": NSNumber(value: tuningParams.global_prealignment_rotation_range_deg),
            "global_prealignment_rotation_step_deg": NSNumber(value: tuningParams.global_prealignment_rotation_step_deg),
            "global_prealignment_max_shift": NSNumber(value: tuningParams.global_prealignment_max_shift),
            "robustness_enabled": NSNumber(value: tuningParams.robustness_enabled),
            "robustness_save_mask": NSNumber(value: tuningParams.robustness_save_mask),
            "structure_map_save": NSNumber(value: tuningParams.structure_map_save),
            "cref_enabled": NSNumber(value: tuningParams.cref_enabled),
            "ref_demosaic_fallback": NSNumber(value: tuningParams.ref_demosaic_fallback),
            "hfnn_enabled": NSNumber(value: tuningParams.hfnn_enabled),
            "fusion_nn_enabled": NSNumber(value: tuningParams.fusion_nn_enabled),
            "hfnn_gate": NSNumber(value: tuningParams.hfnn_gate),
            "hfnn_strictness": NSNumber(value: tuningParams.hfnn_strictness),
            "mann_enabled": NSNumber(value: tuningParams.mann_enabled),
            "mann_gate": NSNumber(value: tuningParams.mann_gate),
            "mann_strictness": NSNumber(value: tuningParams.mann_strictness),
            "fb_conf_enabled": NSNumber(value: tuningParams.fb_conf_enabled),
            "fb_conf_full": NSNumber(value: tuningParams.fb_conf_full),
            "fb_conf_tau_px": NSNumber(value: tuningParams.fb_conf_tau_px),
            "fb_conf_subdiv": NSNumber(value: tuningParams.fb_conf_subdiv),
            "fb_consensus_enabled": NSNumber(value: tuningParams.fb_consensus_enabled),
            "fb_consensus_tau_px": NSNumber(value: tuningParams.fb_consensus_tau_px),
            "fb_conf_along_edges": NSNumber(value: tuningParams.fb_conf_along_edges),
            "ref_demosaic_share_lo": NSNumber(value: tuningParams.ref_demosaic_share_lo),
            "ref_demosaic_share_hi": NSNumber(value: tuningParams.ref_demosaic_share_hi),
            "dng_codec": NSNumber(value: tuningParams.dng_codec),
            "dng_store_unwhitened": NSNumber(value: tuningParams.dng_store_unwhitened),
            "merge_arch": NSNumber(value: tuningParams.merge_arch),
            "jpeg_match_python14": NSNumber(value: tuningParams.jpeg_match_python14),
            "isp_enabled": NSNumber(value: tuningParams.isp_enabled),
            "isp_exposure_ev": NSNumber(value: tuningParams.isp_exposure_ev),
            "isp_highlight_knee": NSNumber(value: tuningParams.isp_highlight_knee),
            "isp_local_strength": NSNumber(value: tuningParams.isp_local_strength),
            "isp_highlight": NSNumber(value: tuningParams.isp_highlight),
            "isp_shadow": NSNumber(value: tuningParams.isp_shadow),
            "isp_black_point": NSNumber(value: tuningParams.isp_black_point),
            "isp_warmth": NSNumber(value: tuningParams.isp_warmth),
            "isp_colour_strength": NSNumber(value: tuningParams.isp_colour_strength),
            "isp_contrast": NSNumber(value: tuningParams.isp_contrast),
            "isp_vibrance": NSNumber(value: tuningParams.isp_vibrance),
            "isp_chroma_denoise": NSNumber(value: tuningParams.isp_chroma_denoise),
            "isp_chroma_radius": NSNumber(value: tuningParams.isp_chroma_radius),
            "isp_saturation": NSNumber(value: tuningParams.isp_saturation),
            "isp_local_contrast": NSNumber(value: tuningParams.isp_local_contrast),
            "isp_skin_protect": NSNumber(value: tuningParams.isp_skin_protect),
            "align_match_14": NSNumber(value: tuningParams.align_match_14),
            "affine_flow_enabled": NSNumber(value: tuningParams.affine_flow_enabled),
            "global_homography_enabled": NSNumber(value: tuningParams.global_homography_enabled),
            "isa_prealign_enabled": NSNumber(value: tuningParams.isa_prealign_enabled),
            "isa_prealign_rot_range_deg": NSNumber(value: tuningParams.isa_prealign_rot_range_deg),
            "isa_prealign_refine_dim": NSNumber(value: tuningParams.isa_prealign_refine_dim),
            "flow_upsample_candidates": NSNumber(value: tuningParams.flow_upsample_candidates),
            "bm_subpixel_enabled": NSNumber(value: tuningParams.bm_subpixel_enabled),
            "lk_every_level_enabled": NSNumber(value: tuningParams.lk_every_level_enabled),
            "halftile_refine_enabled": NSNumber(value: tuningParams.halftile_refine_enabled),
            "halftile_refine_target_ts": NSNumber(value: tuningParams.halftile_refine_target_ts),
            "dense_flow_enabled": NSNumber(value: tuningParams.dense_flow_enabled),
            "feat_metric_refine_enabled": NSNumber(value: tuningParams.feat_metric_refine_enabled),
            "decimate_dense_align_enabled": NSNumber(value: tuningParams.decimate_dense_align_enabled),
            "real_rgb_guide": NSNumber(value: tuningParams.real_rgb_guide),
            "guide_white_balance": NSNumber(value: tuningParams.guide_white_balance),
            "guide_color_matrix": NSNumber(value: tuningParams.guide_color_matrix),
            "guide_curve": NSNumber(value: tuningParams.guide_curve),
            "robustness_per_channel": NSNumber(value: tuningParams.robustness_per_channel),
            "robustness_gcam_enabled": NSNumber(value: tuningParams.robustness_gcam_enabled),
            "gcam_mult": NSNumber(value: tuningParams.gcam_mult),
            "gcam_thresh": NSNumber(value: tuningParams.gcam_thresh),
            "gcam_boost": NSNumber(value: tuningParams.gcam_boost),
            "gcam_tex_gate": NSNumber(value: tuningParams.gcam_tex_gate),
            "gcam_irr_gate": NSNumber(value: tuningParams.gcam_irr_gate),
            "gcam_green_k": NSNumber(value: tuningParams.gcam_green_k),
            "gcam_dilate_soft": NSNumber(value: tuningParams.gcam_dilate_soft),
            "gcam_filter_var_scale": NSNumber(value: tuningParams.gcam_filter_var_scale),
            "gcam_sabre_green_factor": NSNumber(value: tuningParams.gcam_sabre_green_factor),
            "gcam_sabre_clip_point": NSNumber(value: tuningParams.gcam_sabre_clip_point),
            "gcam_sabre_k_rgb": NSNumber(value: tuningParams.gcam_sabre_k_rgb),
            "gcam_sabre_k_green": NSNumber(value: tuningParams.gcam_sabre_k_green),
            "gcam_sabre_rob_noise": NSNumber(value: tuningParams.gcam_sabre_rob_noise),
            "gcam_sabre_mult_rgb": NSNumber(value: tuningParams.gcam_sabre_mult_rgb),
            "gcam_sabre_mult_green": NSNumber(value: tuningParams.gcam_sabre_mult_green),
            "gcam_sabre_boost": NSNumber(value: tuningParams.gcam_sabre_boost),
            "gcam_sabre_boost_var_mult": NSNumber(value: tuningParams.gcam_sabre_boost_var_mult),
            "gcam_sabre_motion_thresh": NSNumber(value: tuningParams.gcam_sabre_motion_thresh),
            "gcam_sabre_dilate_deadzone": NSNumber(value: tuningParams.gcam_sabre_dilate_deadzone),
            "gcam_sabre_dilate_div": NSNumber(value: tuningParams.gcam_sabre_dilate_div),
            "gcam_sabre_gpu": NSNumber(value: tuningParams.gcam_sabre_gpu),
            "gcam_sabre_gpu_guide": NSNumber(value: tuningParams.gcam_sabre_gpu_guide),
            "gcam_sabre_raw_res": NSNumber(value: tuningParams.gcam_sabre_raw_res),
            "gcam_sabre_dilate_guide_equiv": NSNumber(value: tuningParams.gcam_sabre_dilate_guide_equiv),
            "gcam_save_reference": NSNumber(value: tuningParams.gcam_save_reference),
            "gcam_sabre_bilinear_upscale": NSNumber(value: tuningParams.gcam_sabre_bilinear_upscale),
            "gcam_sabre_min5x5": NSNumber(value: tuningParams.gcam_sabre_min5x5),
            "gcam_sabre_merge_res": NSNumber(value: tuningParams.gcam_sabre_merge_res),
            "gcam_sabre_min_window": NSNumber(value: tuningParams.gcam_sabre_min_window),
            "gcam_sabre_noise_model": NSNumber(value: tuningParams.gcam_sabre_noise_model),
            "gcam_sabre_dilate_2x": NSNumber(value: tuningParams.gcam_sabre_dilate_2x),
            "gcam_sabre_rejection_only": NSNumber(value: tuningParams.gcam_sabre_rejection_only),
            "gcam_sabre_flow_bilinear": NSNumber(value: tuningParams.gcam_sabre_flow_bilinear),
            "gcam_structure_match": NSNumber(value: tuningParams.gcam_structure_match),
            "gcam_unblocker_enabled": NSNumber(value: tuningParams.gcam_unblocker_enabled),
            "gcam_unblocker_scale": NSNumber(value: tuningParams.gcam_unblocker_scale),
            "gcam_unblocker_offset": NSNumber(value: tuningParams.gcam_unblocker_offset),
            "gcam_structure_tau_strength": NSNumber(value: tuningParams.gcam_structure_tau_strength),
            "gcam_structure_tau_angle": NSNumber(value: tuningParams.gcam_structure_tau_angle),
            "gcam_structure_noise_k": NSNumber(value: tuningParams.gcam_structure_noise_k),
            "gcam_structure_min_window": NSNumber(value: tuningParams.gcam_structure_min_window),
            "gcam_sabre_kernel": NSNumber(value: tuningParams.gcam_sabre_kernel),
            "gcam_cov_scale": NSNumber(value: tuningParams.gcam_cov_scale),
            "robustness_guide_res_bilinear": NSNumber(value: tuningParams.robustness_guide_res_bilinear),
            "merge_robustness_bilinear": NSNumber(value: tuningParams.merge_robustness_bilinear),
            "robustness_bicubic_guide": NSNumber(value: tuningParams.robustness_bicubic_guide),
            "robustness_perceptual_sqrt": NSNumber(value: tuningParams.robustness_perceptual_sqrt),
            "hf_artifact_removal_enabled": NSNumber(value: tuningParams.hf_artifact_removal_enabled),
            "hf_variance_loss_threshold": NSNumber(value: tuningParams.hf_variance_loss_threshold),
            "gyro_prealign_enabled": NSNumber(value: tuningParams.gyro_prealign_enabled),
            "flow_consensus_enabled": NSNumber(value: tuningParams.flow_consensus_enabled),
            "flow_consensus_reject_px": NSNumber(value: tuningParams.flow_consensus_reject_px),
            "flow_fb_consistency_enabled": NSNumber(value: tuningParams.flow_fb_consistency_enabled),
            "flow_fb_alpha": NSNumber(value: tuningParams.flow_fb_alpha),
            "flow_fb_beta": NSNumber(value: tuningParams.flow_fb_beta),
            "motion_geom_reject_enabled": NSNumber(value: tuningParams.motion_geom_reject_enabled),
            "motion_geom_reject_threshold": NSNumber(value: tuningParams.motion_geom_reject_threshold),
            "motion_geom_relative": NSNumber(value: tuningParams.motion_geom_relative),
            "motion_geom_noise_floor_mult": NSNumber(value: tuningParams.motion_geom_noise_floor_mult),
            "motion_geom_reject_threshold_relative": NSNumber(value: tuningParams.motion_geom_reject_threshold_relative),
            "edge_misalign_enabled": NSNumber(value: tuningParams.edge_misalign_enabled),
            "edge_misalign_edge_snr": NSNumber(value: tuningParams.edge_misalign_edge_snr),
            "edge_misalign_radius": NSNumber(value: tuningParams.edge_misalign_radius),
            "edge_misalign_shift_z": NSNumber(value: tuningParams.edge_misalign_shift_z),
            "edge_misalign_ghost_z": NSNumber(value: tuningParams.edge_misalign_ghost_z),
            "edge_misalign_min_conf": NSNumber(value: tuningParams.edge_misalign_min_conf),
            "align_ambiguous_fallback_enabled": NSNumber(value: tuningParams.align_ambiguous_fallback_enabled),
            "frame_discard_enabled": NSNumber(value: tuningParams.frame_discard_enabled),
            "frame_discard_min_fraction": NSNumber(value: tuningParams.frame_discard_min_fraction),
            "debug_noise_model_disabled": NSNumber(value: tuningParams.debug_noise_model_disabled),
            "kernel_selection_linear": NSNumber(value: tuningParams.kernel_selection_linear),
            "robustness_raw_resolution_enabled": NSNumber(value: tuningParams.robustness_raw_resolution_enabled),
            "use_neural_robustness": NSNumber(value: tuningParams.use_neural_robustness),
            "robustness_refine_nn_enabled": NSNumber(value: tuningParams.robustness_refine_nn_enabled),
            "rob_mask_nn_enabled": NSNumber(value: tuningParams.rob_mask_nn_enabled),
            "robust_nn_enabled": NSNumber(value: tuningParams.robust_nn_enabled),
            "exposure_match_enabled": NSNumber(value: tuningParams.exposure_match_enabled),
            "robust_nn_v15_enabled": NSNumber(value: tuningParams.robust_nn_v15_enabled),
            "robust_nn_reject_below": NSNumber(value: tuningParams.robust_nn_reject_below),
            "robust_nn_accept_above": NSNumber(value: tuningParams.robust_nn_accept_above),
            "robustness_refine_max_reduction": NSNumber(value: tuningParams.robustness_refine_max_reduction),
            "robustness_refine_deadzone": NSNumber(value: tuningParams.robustness_refine_deadzone),
            "hdr_black_percentile": NSNumber(value: tuningParams.hdr_black_percentile),
            "hdr_vibrance": NSNumber(value: tuningParams.hdr_vibrance),
        ]

        var preview: UIImage?
        let inputURLs = capturedDNGs
        let rawInputPaths = rawFrames.compactMap { $0["path"] as? String }
        lastPipelineError = ""
        let progressBlock: (String, Float) -> Void = { [weak self] stage, frac in
            DispatchQueue.main.async {
                // Never backwards within one run: merge fallback paths re-report from an
                // earlier stage, which used to rewind the progress animation.
                guard let self = self else { return }
                self.progress = max(self.progress, 0.15 + frac * 0.85)
                // The per-frame "Frame N: analyze" and "Noise ..." (alpha/beta/SNR)
                // stage strings are no longer surfaced in the UI; only the progress
                // bar advances and the sticky "Processing…" line stays. Errors are
                // still captured so finish() can report them.
                if stage.hasPrefix("Error") { self.lastPipelineError = stage }
            }
        }
        // Gyro-seeded pre-alignment: turn the buffered device attitude + per-frame
        // capture times into the per-frame rigid seed and hand it to the bridge for
        // the next process call. Only when the toggle is on AND we recorded a time
        // for every frame of THIS burst (so ZSL/imported bursts, which have no live
        // gyro window, fall back to the image estimate). refIndex 0 assumes the
        // core uses the first frame as the reference -- needs on-device check.
        let gyroFrameCount = (!usingDocDNGs && rawFrames.count >= 2) ? rawFrames.count : paths.count
        if tuningParams.gyro_prealign_enabled, frameCaptureTimes.count == gyroFrameCount {
            var focalPx = 0.0
            if let d = device {
                let dims = CMVideoFormatDescriptionGetDimensions(d.activeFormat.formatDescription)
                let longSide = Double(max(dims.width, dims.height))
                let fov = Double(d.activeFormat.videoFieldOfView) * .pi / 180.0
                if fov > 0 { focalPx = (longSide * 0.5) / tan(fov * 0.5) }
            }
            let seed = (focalPx > 0)
                ? gyroTracker.seed(frameTimes: frameCaptureTimes, refIndex: 0, focalPx: focalPx)
                : []
            SRBridge.setGyroSeed(seed)
        } else {
            SRBridge.setGyroSeed([])   // clear any stale seed from a prior burst
        }

        let ok: Bool
        if !usingDocDNGs && rawFrames.count >= 2 {
            ok = SRBridge.processRawFrames(
                rawFrames,
                toPath: outURL.path,
                scale: algorithmScale,
                cropZoom: cropZoomForCapture,
                tuningParams: tuningDict,
                progress: progressBlock,
                previewImage: &preview
            )
        } else {
            ok = SRBridge.processDNGs(
                paths,
                toPath: outURL.path,
                scale: algorithmScale,
                cropZoom: cropZoomForCapture,
                tuningParams: tuningDict,
                progress: progressBlock,
                previewImage: &preview
            )
        }

        capturedRawFrames.removeAll()
        capturedDNGs.removeAll()
        // Free ZSL ring inputs (and non-ZSL frame_*.dng) as soon as LibRaw is done.
        // Non-ZSL files also live under burstDir; removeBurstDir later is then cheaper.
        for u in inputURLs {
            try? FileManager.default.removeItem(at: u)
        }
        for p in rawInputPaths {
            try? FileManager.default.removeItem(atPath: p)
        }

        if ok {
            // Suffixes must match write_robustness_mask_pgm in pipeline.cpp.
            var maskSuffixes: [String] = []
            if tuningParams.robustness_save_mask {
                maskSuffixes.append("_robustness.pgm")
            }
            let base = outURL.deletingPathExtension().path
            // GCam 6.3 SABRE (exact): GCam-style mask PNGs <stem>_gcam63emu_*.png (core/gcam63/sabre/sabre63_app.h)
            if tuningParams.gcam63_sabre_enabled && tuningParams.gcam63_sabre_save_mask {
                let dir = outURL.deletingLastPathComponent()
                let prefix = outURL.deletingPathExtension().lastPathComponent + "_gcam63emu_"
                let names = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
                for n in names.sorted() where n.hasPrefix(prefix) && n.hasSuffix(".png") {
                    maskSuffixes.append(String(n.dropFirst(outURL.deletingPathExtension().lastPathComponent.count)))
                }
            }
            var robURLs = maskSuffixes
                .map { URL(fileURLWithPath: base + $0) }
                .filter { FileManager.default.fileExists(atPath: $0.path) }
            // Structure maps: one per frame, reference included
            // (<stem>_structure_fNN[_ref].ppm, written by core/structure_map.cpp).
            if tuningParams.structure_map_save {
                let dir = outURL.deletingLastPathComponent()
                let prefix = outURL.deletingPathExtension().lastPathComponent + "_structure_f"
                let names = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
                robURLs += names
                    .filter { $0.hasPrefix(prefix) && $0.hasSuffix(".ppm") }
                    .sorted()
                    .map { dir.appendingPathComponent($0) }
            }
            // GCam: the reference frame alone through the same merge (<stem>_reference.dng), its own Photos asset.
            var extraDNGs: [URL] = []
            // GCam 6.3 SABRE stress test: the engine wrote <stem>_stress_robustON.dng (the main asset) and
            // <stem>_stress_robustOFF.dng (an extra asset) instead of <stem>.dng
            var mainURL = outURL
            if tuningParams.gcam63_sabre_enabled && tuningParams.gcam63_stress {
                let onURL = URL(fileURLWithPath: base + "_stress_robustON.dng")
                let offURL = URL(fileURLWithPath: base + "_stress_robustOFF.dng")
                if FileManager.default.fileExists(atPath: onURL.path) { mainURL = onURL }
                if FileManager.default.fileExists(atPath: offURL.path) { extraDNGs.append(offURL) }
            }
            if tuningParams.gcam_save_reference && tuningParams.robustness_gcam_enabled {
                let refURL = URL(fileURLWithPath: base + "_reference.dng")
                if FileManager.default.fileExists(atPath: refURL.path) { extraDNGs.append(refURL) }
            }
            saveToPhotos(url: mainURL, robustnessMasks: robURLs, extraDNGs: extraDNGs, preview: preview,
                         burstDir: burstDir)
        } else {
            removeBurstDir(burstDir)
            self.burstDir = nil
            finish(success: false,
                   message: lastPipelineError.isEmpty ? "Processing failed" : lastPipelineError)
        }
    }

    /// Load 8-bit binary PGM (P5 grayscale) or PPM (P6 colour) written by the
    /// C++ robustness / flow export.
    private static func uiImageFromPGM(url: URL) -> UIImage? {
        guard let data = try? Data(contentsOf: url), data.count > 16 else { return nil }
        var i = 0
        func nextToken() -> String? {
            while i < data.count {
                let b = data[i]
                if b == 0x23 { // '#' comment
                    while i < data.count && data[i] != 0x0a { i += 1 }
                    continue
                }
                if b == 0x20 || b == 0x09 || b == 0x0a || b == 0x0d {
                    i += 1
                    continue
                }
                break
            }
            let start = i
            while i < data.count {
                let b = data[i]
                if b == 0x20 || b == 0x09 || b == 0x0a || b == 0x0d { break }
                i += 1
            }
            guard i > start else { return nil }
            return String(bytes: data[start..<i], encoding: .ascii)
        }
        guard let magic = nextToken(), magic == "P5" || magic == "P6",
              let ws = nextToken(), let hs = nextToken(), let ms = nextToken(),
              let w = Int(ws), let h = Int(hs), let maxv = Int(ms), maxv == 255,
              w > 0, h > 0 else { return nil }
        let color = (magic == "P6")
        // Single whitespace after maxval, then raw bytes
        while i < data.count && (data[i] == 0x20 || data[i] == 0x09 || data[i] == 0x0d) { i += 1 }
        if i < data.count && data[i] == 0x0a { i += 1 }
        let need = w * h * (color ? 3 : 1)
        guard i + need <= data.count else { return nil }
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        for p in 0..<(w * h) {
            if color {
                rgba[p * 4 + 0] = data[i + p * 3 + 0]
                rgba[p * 4 + 1] = data[i + p * 3 + 1]
                rgba[p * 4 + 2] = data[i + p * 3 + 2]
            } else {
                let g = data[i + p]
                rgba[p * 4 + 0] = g
                rgba[p * 4 + 1] = g
                rgba[p * 4 + 2] = g
            }
            rgba[p * 4 + 3] = 255
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: w * 4, space: cs,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
              let cg = ctx.makeImage() else { return nil }
        return UIImage(cgImage: cg)
    }

    /// HDR finish from the SR DNG (core/finish_hdr): shadows lifted, highlights
    /// compressed, sensor-clipped highlights rendered neutral instead of pink,
    /// black level measured from the image, no sharpening. Uses our own Deflate
    /// LinearRaw decoder (ImageIO cannot read these DNGs).
    private static func renderExportJPEG(fromDNG dngURL: URL) -> URL? {
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("handheld_sr_\(UUID().uuidString).jpg")
        let ok = SRBridge.exportHDRJPEG(fromLinearDNG: dngURL.path, toPath: outURL.path)
        if ok { return outURL }
        try? FileManager.default.removeItem(at: outURL)
        return nil
    }

    /// A robustness-tuning value for the bridge: -1 (= GCam's own value, bit-exact) when it equals its default.
    private static func gcam63Tuned(_ v: Float, _ gcamDefault: Float) -> NSNumber {
        return NSNumber(value: v == gcamDefault ? Float(-1) : v)
    }

    /// GCam 6.3 SABRE JPEG output: <stem>.gcam63.jpg written by the engine through the GCam 6.3 finishing port
    /// (core/gcam63/finish). FALLBACK (when the finishing failed): the app's own JPEG export of
    /// <stem>.gcam63_legacy.dng (the merge in the app's DNG layout).
    private static func gcam63SabreJPEG(forDNG dngURL: URL) -> URL? {
        let stem = dngURL.deletingPathExtension().path
        let fm = FileManager.default
        let finished = URL(fileURLWithPath: stem + ".gcam63.jpg")
        if fm.fileExists(atPath: finished.path) {
            let outURL = fm.temporaryDirectory.appendingPathComponent("handheld_sr_\(UUID().uuidString).jpg")
            if (try? fm.moveItem(at: finished, to: outURL)) != nil { return outURL }
        }
        let legacy = URL(fileURLWithPath: stem + ".gcam63_legacy.dng")
        if fm.fileExists(atPath: legacy.path) {
            let jpg = renderExportJPEG(fromDNG: legacy)
            try? fm.removeItem(at: legacy)
            return jpg
        }
        return nil
    }

    /// Downscaled thumbnail of an on-disk image, decoded straight to `maxSide`
    /// via ImageIO so a 48MP JPEG is not fully decoded just to show a thumbnail.
    private static func thumbnailImage(fromFile url: URL, maxSide: Int) -> UIImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxSide
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        return UIImage(cgImage: cg)
    }

    private func saveToPhotos(url: URL, robustnessMasks: [URL], extraDNGs: [URL] = [], preview: UIImage?,
                              burstDir: URL?) {
        let format = exportFormat
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    self.lastThumbnail = preview
                    self.finish(success: false,
                                message: "Grant Photos access to save captures")
                }
                self.removeBurstDir(burstDir)
                self.burstDir = nil
                return
            }

            var saveURL = url
            var tempJPEG: URL?
            // The tone-mapped image shown in-app. Rendered from the SAME ISP
            // path Apple Photos (the embedded preview) and the exported JPEG
            // use, so the in-app preview, the Photos preview and the JPEG all
            // match -- and a shutter capture and a storage-import look identical,
            // because both render the finished merged DNG the same way (the old
            // in-app `preview` was a flatter, non-tone-mapped pipeline render).
            var ispThumb: UIImage? = preview
            let gcam63Sabre = self.tuningParams.gcam63_sabre_enabled
            if format == .dng && gcam63Sabre {
                // GCam 6.3 SABRE: Adobe-layout DNG (IFD0 = RGB preview, SubIFD = LinearRaw) -- already has a preview,
                // and the embedder expects the app's own layout
                ispThumb = preview
            } else if format == .dng {
                // DNG-only asset: embed tone-mapped JPEG SubIFD so Photos can
                // thumbnail (ImageIO cannot decode Deflate LinearRaw IFD0), and
                // reuse that exact render as the in-app thumbnail.
                ispThumb = SRBridge.embedJPEGPreview(inDNG: url.path, maxSide: 4096) ?? preview
            } else if format == .jpg {
                // GCam 6.3 SABRE: its own finished JPEG; if the engine did not run for this shot (no library,
                // unsupported input, ...), the DNG on disk came from the other engines -> the app's own export.
                var exported: URL? = nil
                if gcam63Sabre { exported = Self.gcam63SabreJPEG(forDNG: url) }
                if exported == nil { exported = Self.renderExportJPEG(fromDNG: url) }
                if let jpg = exported {
                    saveURL = jpg
                    tempJPEG = jpg
                    // Decoded back from the JPEG that was actually written, so
                    // the thumbnail cannot drift from the saved file.
                    ispThumb = Self.thumbnailImage(fromFile: jpg, maxSide: 1600) ?? preview
                } else {
                    DispatchQueue.main.async {
                        self.lastThumbnail = preview
                        self.finish(success: false, message: "JPG export failed")
                    }
                    self.removeBurstDir(burstDir)
                    self.burstDir = nil
                    return
                }
            }

            // Each mask becomes its own JPEG, named after the source PGM so the
            // three are distinguishable once they land in Photos.
            var maskJPEGs: [URL] = []
            for rob in robustnessMasks {
                if rob.pathExtension.lowercased() == "png" {   // GCam 6.3 SABRE masks: the PNG itself
                    let tmp = FileManager.default.temporaryDirectory
                        .appendingPathComponent("\(rob.deletingPathExtension().lastPathComponent)_\(UUID().uuidString).png")
                    if (try? FileManager.default.copyItem(at: rob, to: tmp)) != nil { maskJPEGs.append(tmp) }
                    continue
                }
                guard FileManager.default.fileExists(atPath: rob.path),
                      let img = Self.uiImageFromPGM(url: rob),
                      let jpeg = img.jpegData(compressionQuality: 0.92) else { continue }
                let stem = rob.deletingPathExtension().lastPathComponent
                let tmp = FileManager.default.temporaryDirectory
                    .appendingPathComponent("\(stem)_\(UUID().uuidString).jpg")
                try? jpeg.write(to: tmp, options: .atomic)
                maskJPEGs.append(tmp)
            }
            let savedMask = !maskJPEGs.isEmpty
            // Extra DNGs (the reference through the merge) get the output's own export: an embedded preview so
            // Photos can show the DNG, or the same JPEG render when exporting JPG.
            var extraFiles: [(url: URL, isDNG: Bool)] = []
            for dng in extraDNGs where FileManager.default.fileExists(atPath: dng.path) {
                if format == .dng && gcam63Sabre {
                    // GCam 6.3 SABRE (stress test robustness-OFF output): Adobe layout, already has its preview
                    extraFiles.append((dng, true))
                } else if format == .dng {
                    _ = SRBridge.embedJPEGPreview(inDNG: dng.path, maxSide: 4096)
                    extraFiles.append((dng, true))
                } else if gcam63Sabre {
                    if let jpg = Self.gcam63SabreJPEG(forDNG: dng) { extraFiles.append((jpg, false)) }
                } else if let jpg = Self.renderExportJPEG(fromDNG: dng) {
                    extraFiles.append((jpg, false))
                }
            }
            let label = format == .jpg ? "JPG" : "DNG"
            // GCam 6.3 SABRE on but the Google library not imported: the other engines ran
            let sabreWhy = SRBridge.gcam63LastFailure()
            var sabreNote = ""
            if gcam63Sabre && !SRBridge.gcam63LibraryStatus().contains("md5 OK") {
                sabreNote = " (Import the Google Camera 6.3 library in Settings to use GCam 6.3 SABRE)"
            } else if gcam63Sabre && !sabreWhy.isEmpty {
                sabreNote = " (GCam 6.3 SABRE did not run: " + sabreWhy + "; saved with the other engines)"
            }
            PHPhotoLibrary.shared().performChanges({
                let req = PHAssetCreationRequest.forAsset()
                let opts = PHAssetResourceCreationOptions()
                // Move rather than copy. These sources are our own temporary
                // files -- the burst directory is deleted immediately after --
                // so copying meant writing the whole export a second time,
                // which at ~290MB for a DNG is most of the wait at the end.
                opts.shouldMoveFile = true
                if format == .dng {
                    opts.uniformTypeIdentifier = "com.adobe.raw-image"
                }
                req.addResource(with: .photo, fileURL: saveURL, options: opts)
                for maskJPEG in maskJPEGs {
                    // Its own options, one fresh request per mask. Reusing
                    // `opts` tagged the JPEG with uniformTypeIdentifier
                    // "com.adobe.raw-image" whenever the export format was DNG,
                    // so Photos was told a JPEG was a RAW file and rejected the
                    // resource -- which is why the mask never appeared even with
                    // the toggle on. Only the DNG export path was affected.
                    //
                    // A fresh PHAssetCreationRequest per mask matters too: a
                    // second addResource(with: .photo,...) on the same request
                    // is a second rendition of one asset, not a new asset.
                    let mopts = PHAssetResourceCreationOptions()
                    mopts.shouldMoveFile = false
                    let mreq = PHAssetCreationRequest.forAsset()
                    mreq.addResource(with: .photo, fileURL: maskJPEG, options: mopts)
                }
                for extra in extraFiles {
                    // Its own asset and options, as for the masks; a DNG keeps the RAW type identifier.
                    let eopts = PHAssetResourceCreationOptions()
                    eopts.shouldMoveFile = true
                    if extra.isDNG { eopts.uniformTypeIdentifier = "com.adobe.raw-image" }
                    let ereq = PHAssetCreationRequest.forAsset()
                    ereq.addResource(with: .photo, fileURL: extra.url, options: eopts)
                }
            }, completionHandler: { success, _ in
                for maskJPEG in maskJPEGs { try? FileManager.default.removeItem(at: maskJPEG) }
                for extra in extraFiles where !extra.isDNG { try? FileManager.default.removeItem(at: extra.url) }
                if let tempJPEG { try? FileManager.default.removeItem(at: tempJPEG) }
                DispatchQueue.main.async {
                    self.lastThumbnail = ispThumb
                    self.finish(success: success,
                                message: success
                                    ? (savedMask
                                       ? "Saved \(label) + \(maskJPEGs.count) robustness mask\(maskJPEGs.count == 1 ? "" : "s") to Photos"
                                       : "Saved super-res \(label) to Photos" + sabreNote)
                                    : "Could not save to Photos")
                }
                self.removeBurstDir(burstDir)
                self.burstDir = nil
            })
        }
    }

    /// The GCam shutter sound (Resources/gcam_shutter.wav, 0.14 s), registered once as
    /// a system sound so it starts with no player latency. Like every system sound it
    /// follows the ringer volume and the silent switch. Falls back to the system
    /// shutter (1108) if the file is missing.
    private static let gcamShutterSoundID: SystemSoundID? = {
        guard let url = Bundle.main.url(forResource: "gcam_shutter", withExtension: "wav") else { return nil }
        var sid: SystemSoundID = 0
        return AudioServicesCreateSystemSoundID(url as CFURL, &sid) == kAudioServicesNoError ? sid : nil
    }()

    private func playShutterSound() {
        guard shutterSoundEnabled else { return }
        AudioServicesPlaySystemSound(Self.gcamShutterSoundID ?? 1108)
    }

    /// Last "Error…" line the C++ pipeline reported, kept because finish()
    /// overwrites statusText with its own summary.
    private var lastPipelineError = ""

    private func finish(success: Bool, message: String) {
        // The picker opened a security scope on each imported file; release it
        // now that the pipeline is done reading them.
        for url in importedDNGs { url.stopAccessingSecurityScopedResource() }
        importedDNGs = []
        DispatchQueue.main.async {
            self.isBusy = false
            self.isCapturing = false
            self.isProcessing = false
            self.progress = success ? 1 : 0
            // On failure show the detailed pipeline error in the status line
            // (the separate noise/diagnostic line was removed from the UI).
            let base = (!success && !self.lastPipelineError.isEmpty)
                ? self.lastPipelineError : message
            self.statusText = self.oisSummary.isEmpty ? base : base + " · " + self.oisSummary
            self.oisSummary = ""
        }
        sessionQueue.async {
            self.resumeZSLAfterProcessing()
        }
    }
}

// MARK: - AVCapturePhotoCaptureDelegate

extension CameraModel: AVCapturePhotoCaptureDelegate {
    private func appendDNGPhoto(_ photo: AVCapturePhoto, to dir: URL) -> Bool {
        guard let data = photo.fileDataRepresentation() else {
            abortBurst("Could not read RAW data")
            return false
        }
        let idx = capturedDNGs.count
        let url = dir.appendingPathComponent("frame_\(idx).dng")
        do {
            try data.write(to: url)
            capturedDNGs.append(url)
            return true
        } catch {
            abortBurst("Write error: \(error.localizedDescription)")
            return false
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput,
                     didFinishProcessingPhoto photo: AVCapturePhoto,
                     error: Error?) {
        if captureKind == .zsl {
            handleZSLPhoto(photo, error: error)
            return
        }

        if let error = error {
            abortBurst("Capture error: \(error.localizedDescription)")
            return
        }

        var storedFrame = false
        if photo.isRawPhoto, let dir = burstDir {
            autoreleasepool {
                switch burstInputMode {
                case .undecided:
                    let rawURL = dir.appendingPathComponent("frame_\(capturedRawFrames.count).raw16")
                    if let rawFrame = rawFrameDictionary(from: photo, writingTo: rawURL) {
                        burstInputMode = .directRaw
                        capturedRawFrames.append(rawFrame)
                        storedFrame = true
                    } else {
                        try? FileManager.default.removeItem(at: rawURL)
                        burstInputMode = .dngFallback
                        storedFrame = appendDNGPhoto(photo, to: dir)
                    }
                case .directRaw:
                    let rawURL = dir.appendingPathComponent("frame_\(capturedRawFrames.count).raw16")
                    guard let rawFrame = rawFrameDictionary(from: photo, writingTo: rawURL) else {
                        try? FileManager.default.removeItem(at: rawURL)
                        abortBurst("RAW pixel buffer unavailable")
                        return
                    }
                    capturedRawFrames.append(rawFrame)
                    storedFrame = true
                case .dngFallback:
                    storedFrame = appendDNGPhoto(photo, to: dir)
                }
            }
            if !storedFrame { return }
        }

        // Record this frame's capture time (gyro pre-align). photo.timestamp is a
        // CMTime in the capture session clock; CMTimeGetSeconds is comparable to
        // CMDeviceMotion.timestamp (both host/boot seconds) -- an assumption that
        // needs on-device verification. One entry per stored frame, capture order.
        if tuningParams.gyro_prealign_enabled {
            frameCaptureTimes.append(CMTimeGetSeconds(photo.timestamp))
        }

        if pendingBurstPreview == nil, let pb = photo.previewPixelBuffer {
            let ci = CIImage(cvPixelBuffer: pb)
            if let cg = Self.thumbCIContext.createCGImage(ci, from: ci.extent) {
                pendingBurstPreview = UIImage(cgImage: cg, scale: 1,
                                              orientation: cameraSelection == .front ? .leftMirrored : .right)
            }
        }
        capturesProcessed += 1
        if photo.lensStabilizationStatus == .active { oisActiveFrames += 1 }
        let frac = Double(capturesProcessed) / Double(max(1, currentBurstTotal))
        let previewNow = capturesProcessed == currentBurstTotal ? pendingBurstPreview : nil
        DispatchQueue.main.async {
            self.progress = Float(self.capturesProcessed) / Float(self.currentBurstTotal) * 0.15
            self.captureFraction = frac
            if let p = previewNow { self.burstPreviewThumb = p }
        }

        if capturesProcessed == currentBurstTotal {
            if tuningParams.gcam_burst_ois && tuningParams.robustness_gcam_enabled {
                let summary = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
                    ? "OIS active on \(oisActiveFrames)/\(currentBurstTotal) frames"
                    : "OIS during burst not supported on this camera"
                DispatchQueue.main.async { self.oisSummary = summary }
            }
            unlockAfterBurst()
            captureKind = .none
            processingQueue.async { self.processBurst() }
        }
    }

    private func handleZSLPhoto(_ photo: AVCapturePhoto, error: Error?) {
        // Next capture is started from didFinishCaptureFor (sensor free) so we
        // do not wait on DNG encode/write before grabbing the following frame.
        if error != nil || !photo.isRawPhoto { return }
        let rawURL = zslDir?.appendingPathComponent("zsl_raw_\(UUID().uuidString).raw16")
        if let rawURL,
           let rawFrame = autoreleasepool(invoking: { rawFrameDictionary(from: photo, writingTo: rawURL) }) {
            sessionQueue.async {
                guard !self.pipelineBusy, !self.zslPausedForPipeline else {
                    if let path = rawFrame["path"] as? String {
                        try? FileManager.default.removeItem(atPath: path)
                    }
                    return
                }
                self.zslRawRing.append(rawFrame)
                let cap = max(self.activeFrameCount, 2)
                while self.zslRawRing.count > cap {
                    let old = self.zslRawRing.removeFirst()
                    if let path = old["path"] as? String {
                        try? FileManager.default.removeItem(atPath: path)
                    }
                }
                let n = max(self.zslRawRing.count, self.zslRing.count)
                DispatchQueue.main.async { self.zslBufferReady = n }
            }
            return
        }
        if let rawURL {
            try? FileManager.default.removeItem(at: rawURL)
        }

        // Fallback: pull DNG bytes off the photo callback queue, then mutate the ring.
        let data: Data? = autoreleasepool { photo.fileDataRepresentation() }
        guard let data else { return }
        sessionQueue.async {
            guard !self.pipelineBusy, !self.zslPausedForPipeline, let dir = self.zslDir else { return }
            self.zslSeq += 1
            let url = dir.appendingPathComponent("zsl_\(self.zslSeq).dng")
            do {
                try data.write(to: url)
                self.zslRing.append(url)
                let cap = max(self.activeFrameCount, 2)
                while self.zslRing.count > cap {
                    let old = self.zslRing.removeFirst()
                    try? FileManager.default.removeItem(at: old)
                }
                let n = max(self.zslRawRing.count, self.zslRing.count)
                DispatchQueue.main.async { self.zslBufferReady = n }
            } catch {
                try? FileManager.default.removeItem(at: url)
            }
        }
    }
    
    func photoOutput(_ output: AVCapturePhotoOutput,
                     didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
                     error: Error?) {
        sessionQueue.async {
            if self.captureKind == .burst {
                if error == nil, self.capturesRequested < self.currentBurstTotal {
                    _ = self.captureNextRaw(isZSL: false)
                }
                return
            }
            // ZSL: re-arm immediately when the camera is free (before DNG write finishes).
            guard self.captureKind == .zsl || self.zslCapturing else { return }
            self.zslCapturing = false
            if self.captureKind == .zsl { self.captureKind = .none }
            guard self.zslWanted, !self.pipelineBusy, !self.zslPausedForPipeline else { return }
            if error != nil {
                self.scheduleNextZSL()
            } else {
                self.pumpZSL()
            }
        }
    }
}

// MARK: - Gyro-seeded pre-alignment (IMU sensor fusion)
//
// Buffers device attitude (CMDeviceMotion) while the capture session is live and,
// per burst, turns it into the per-frame image-plane rigid seed Config::gyro_seed
// consumes. FIRST PASS: the three constants below (axis->image signs) plus the
// focal-length derivation and the motion/photo timestamp relationship all need
// ON-DEVICE CALIBRATION -- flip a sign if a lens/orientation pushes frames the
// wrong way. Gated by tuningParams.gyro_prealign_enabled, so it is inert unless
// explicitly enabled, and it only ever SEEDS the pre-align (the rigid LK refine
// still validates against the image), so a miscalibration degrades gracefully.
final class GyroTracker {
    private let motion = CMMotionManager()
    private var samples: [(t: Double, q: CMQuaternion)] = []
    private let lock = NSLock()
    private let maxSamples = 2000   // ~10s at 200Hz; bounded ring

    // CALIBRATION CONSTANTS (verify on device):
    private let signRot: Double = 1.0   // roll (optical axis) -> image rotation
    private let signDx:  Double = 1.0   // yaw  -> horizontal image shift
    private let signDy:  Double = 1.0   // pitch -> vertical image shift

    func start() {
        guard motion.isDeviceMotionAvailable, !motion.isDeviceMotionActive else { return }
        lock.lock(); samples.removeAll(keepingCapacity: true); lock.unlock()
        motion.deviceMotionUpdateInterval = 1.0 / 200.0
        let q = OperationQueue()
        q.qualityOfService = .userInitiated
        motion.startDeviceMotionUpdates(to: q) { [weak self] dm, _ in
            guard let self = self, let dm = dm else { return }
            let att = dm.attitude.quaternion
            self.lock.lock()
            self.samples.append((dm.timestamp, att))
            if self.samples.count > self.maxSamples {
                self.samples.removeFirst(self.samples.count - self.maxSamples)
            }
            self.lock.unlock()
        }
    }

    func stop() { motion.stopDeviceMotionUpdates() }

    private func attitude(at t: Double) -> CMQuaternion? {
        lock.lock(); defer { lock.unlock() }
        guard !samples.isEmpty else { return nil }
        var best = samples[0]; var bestd = abs(samples[0].t - t)
        for s in samples {
            let d = abs(s.t - t)
            if d < bestd { bestd = d; best = s }
        }
        return bestd <= 0.05 ? best.q : nil   // require a sample within 50ms
    }

    /// Per-frame {dx, dy, rot, valid} in reference-grey pixels/radians. Empty if
    /// attitudes are missing (core then falls back to the image FFT scan).
    func seed(frameTimes: [Double], refIndex: Int, focalPx: Double) -> [NSNumber] {
        guard refIndex >= 0, refIndex < frameTimes.count,
              let qRef = attitude(at: frameTimes[refIndex]) else { return [] }
        var out: [NSNumber] = []
        out.reserveCapacity(frameTimes.count * 4)
        let invalid4: [NSNumber] = [NSNumber(value: 0.0), NSNumber(value: 0.0),
                                    NSNumber(value: 0.0), NSNumber(value: 0.0)]
        for (i, t) in frameTimes.enumerated() {
            if i == refIndex {
                out.append(contentsOf: invalid4)   // reference frame: no seed
                continue
            }
            guard let q = attitude(at: t) else {
                out.append(contentsOf: invalid4)   // no attitude -> invalid, core falls back
                continue
            }
            let (roll, pitch, yaw) = Self.relativeRPY(from: qRef, to: q)
            out.append(NSNumber(value: signDx * focalPx * yaw))   // dx
            out.append(NSNumber(value: signDy * focalPx * pitch)) // dy
            out.append(NSNumber(value: signRot * roll))           // rot (rad)
            out.append(NSNumber(value: 1.0))                      // valid
        }
        return out
    }

    /// Relative roll/pitch/yaw (rad, small-angle) from attitude a to attitude b.
    private static func relativeRPY(from a: CMQuaternion, to b: CMQuaternion)
        -> (roll: Double, pitch: Double, yaw: Double) {
        // q_rel = b * conj(a)
        let ax = -a.x, ay = -a.y, az = -a.z, aw = a.w
        let rw = b.w*aw - b.x*ax - b.y*ay - b.z*az
        let rx = b.w*ax + b.x*aw + b.y*az - b.z*ay
        let ry = b.w*ay - b.x*az + b.y*aw + b.z*ax
        let rz = b.w*az + b.x*ay - b.y*ax + b.z*aw
        // For a near-identity unit quaternion, axis*angle ~= 2*(rx,ry,rz).
        let s = (rw >= 0 ? 2.0 : -2.0)
        return (roll: s * rz, pitch: s * rx, yaw: s * ry)
    }
}
