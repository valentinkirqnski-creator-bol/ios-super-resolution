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

/// Which finishing makes the JPG: FuzeFrame's own (built in, RCam-like look, no library), RCam 8.4's or RCam 8.4's
/// Low Light finishing (both need the imported library; FuzeFrame's runs without it and the save message says why),
/// or the standard renderer. Raw values are stored in UserDefaults "JPEGFinishing": never rename them.
enum JPEGFinishing: String, CaseIterable, Identifiable, Codable {
    case fuzeframe
    case rcam84 = "gcam84"
    case rcam84night = "gcam84night"
    case standard

    var id: String { rawValue }

    var label: String {
        switch self {
        case .fuzeframe: return "FuzeFrame"
        case .rcam84: return "GCam 8.4"
        case .rcam84night: return "GCam 8.4 Night Sight"
        case .standard: return "Standard"
        }
    }

    /// Needs the user-imported Google Camera 8.4 library.
    var needsRcam84Library: Bool { self == .rcam84 || self == .rcam84night }
}

/// Settings > Low Light > Finishing: which RCam finishing makes the Low Light / Astrophotography JPEG (the merge is
/// RCam 8.4's either way). v71 (default): RCam 7.1.015's own finishing (core/rcam71_jpeg.h), used when its library is
/// imported, else v84 runs. Read by the bridge (SRBridge LowLightFinish71Lib, key "lowlight_finishing").
enum LowLightFinishing: String, CaseIterable, Identifiable {
    case v71
    case v84

    var id: String { rawValue }

    var label: String {
        switch self {
        case .v71: return "GCam 7.1"
        case .v84: return "GCam 8.4"
        }
    }
}

/// Settings > Low Light > Low Light Pipeline (key "lowlight_pipeline"): which Google Camera's Low Light runs, for
/// Low Light and Astrophotography. v71: RCam 7.1.015's whole shot (planner, frame selection, AWB, hot pixels, MFM
/// merge on Metal / Wiener merge for < 6 frames, finishing; core/lowlight71_app.h), needs the imported 7.1 library.
/// v84: RCam 8.4's (as before; "Low Light Finishing" picks its finishing). Default (key absent): v71 when the 7.1
/// library is imported, else v84. If v71 cannot run (no library, or its chain fails) the bridge runs v84 and logs why.
enum LowLightPipeline: String, CaseIterable, Identifiable {
    case v71
    case v84

    var id: String { rawValue }

    var label: String {
        switch self {
        case .v71: return "GCam 7.1"
        case .v84: return "GCam 8.4"
        }
    }

    /// The default: RCam 7.1 when its library is imported, else RCam 8.4.
    static var automatic: LowLightPipeline { SRBridge.rcam71LibraryInstalled() ? .v71 : .v84 }

    /// The setting: the stored choice, else the default (only a non-default choice is stored).
    static var current: LowLightPipeline {
        if let raw = UserDefaults.standard.string(forKey: "lowlight_pipeline"), let p = LowLightPipeline(rawValue: raw) {
            return p
        }
        return automatic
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
    /// Per-frame tile-grid offset for the FFT alignment, as RCam 8.4 (core/grid_offset.h). Sent as
    /// "align_grid_offset_enabled". On by default.
    var align_grid_offset_enabled: Bool = true
    var hf_min_texture_snr: Float = 4.0
    var flow_regularize_aperture_ratio: Float = 0.15
    var flow_reject_1d_ambiguity_ratio: Float = 1.10
    var k_detail: Float = 0.17
    var k_denoise: Float = 1.0
    var k_stretch: Float = 3.0
    var k_shrink: Float = 1.0
    /// Merge-kernel structure tensor from 16 Bayer-green gradients (RCam's tensor) instead of 4.
    var kernel_tensor16: Bool = true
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
    /// Consensus refiner NN (core/cref.h): refines the Wronski / RCam mask using the other frames.
    var cref_enabled: Bool = false
    /// Demosaiced-reference fallback (core/ref_demosaic.h): where every comparison frame
    /// is rejected, blend the reference toward its own edge-directed demosaic.
    /// HF-artifact NN (core/hfnn.h): replaces HF artifact rejection (exclusive); no second alignment.
    var hfnn_enabled: Bool = false
    var hfnn_gate: Float = 0.35
    var hfnn_strictness: Float = 0
    /// Misalignment-artifact NN (core/mann.h): irregular-flow tiles only; replaces HF rejection,
    /// the HF NN and the MFM Unblocker (exclusive); no second alignment.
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
    /// How the demosaiced reference is upscaled where those rules apply: steered (steering-kernel regression along the
    /// merge's edge directions; "ref_demosaic_steered") or the clamped bicubic. Size h of the steered kernel in raw px.
    var ref_demosaic_steered: Bool = true
    var ref_demosaic_steer_h: Float = 0.75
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
    /// RCam-form robustness (reverse-engineered behaviour, original math): contrast-
    /// normalized + aliasing-tolerant + Wiener weight with a flow-irregularity
    /// strictness boost. Measured to catch ~58% of visible ghosts at ~0% aliasing
    /// over-rejection (vs ~1% baseline); ceiling 58% (subtle sub-pixel band needs
    /// flow/consensus). Runs on the CPU raw-res path; UNVERIFIED on device. Off by default.
    var robustness_rcam_enabled: Bool = false
    /// RCam-form robustness constants (all A/B-tunable on device; Pixel's own
    /// values are sensor-calibrated and don't transfer, so these are starting
    /// points). mult = overall strictness; thresh = dead-zone width (distance <
    /// thresh -> R=1); boost = extra strictness in irregular+textured tiles;
    /// tex_gate = boost only where sqrt ref std > this * noise std; irr_gate =
    /// boost only where per-tile flow irregularity exceeds this (raw px);
    /// green_k = green-difference aliasing tolerance (0 = off); dilate_soft =
    /// soft 5x5 dilation (1 = hard Eq.9 min, <1 softens the rejection spread).
    var rcam_mult: Float = 1.0
    var rcam_thresh: Float = 0.5
    var rcam_boost: Float = 8.0
    var rcam_tex_gate: Float = 1.5
    var rcam_irr_gate: Float = 0.5
    var rcam_green_k: Float = 0.0
    var rcam_dilate_soft: Float = 1.0
    // RCam MFM exact path (MFM_robustness_exact_instructions.md). Active
    // whenever robustness_rcam_enabled is on: it replaces the older rcam knobs
    // above (which go inert). Defaults are RCam's measured constants.
    var rcam_mfm_green_factor: Float = 3.0
    var rcam_mfm_clip_point: Float = 1.0
    var rcam_mfm_k_rgb: Float = 0.0898866
    var rcam_mfm_k_green: Float = 0.211665
    /// Robustness-operator noise scale (§3.6). 0 = match the measured device
    /// (noise-blind, most aggressive); 1 = the paper's full noise subtraction.
    var rcam_mfm_rob_noise: Float = 0.0
    var rcam_mfm_mult_rgb: Float = 0.07
    var rcam_mfm_mult_green: Float = 0.35
    var rcam_mfm_boost: Float = 6.0
    var rcam_mfm_boost_var_mult: Float = 25.0
    var rcam_mfm_motion_thresh: Float = 1.9236641e-4
    var rcam_mfm_dilate_deadzone: Float = 0.2
    var rcam_mfm_dilate_div: Float = 2.0
    /// Run the §5 operator on the Metal GPU kernel (rob_rcam_mfm) instead of the
    /// CPU reference. Guides are still built on the host and §7 dilation runs on the
    /// CPU; only the per-pixel loop moves to the GPU. Falls back to CPU if the kernel
    /// is unavailable. Off by default — the kernel is unverified until a device build.
    var rcam_mfm_gpu: Bool = true
    var rcam_mfm_gpu_guide: Bool = true
    // DEFAULT ON: rcam stats are upsampled+warped to input-frame res; R + §7 run there.
    var rcam_mfm_raw_res: Bool = true
    var rcam_save_reference: Bool = false
    /// RCam 6.3 robustness: RCam's unblocker (on = RCam 6.3 exactly). A new key, so no value saved by an older build applies.
    var rcam63_unblocker: Bool = true
    /// RCam 6.3 robustness values (Settings > GCam SABRE Robustness > Robustness Values; core Config::rcam63_rob_*). The
    /// defaults are RCam 6.3.017's own constants, so untouched they keep every mask RCam's to the bit. New keys.
    var rcam63_rob_cdm_rgb: Float = 0.15
    var rcam63_rob_cdm_green: Float = 1.5
    var rcam63_rob_noise_scale: Float = 1.0
    var rcam63_rob_boost: Float = 6.0
    var rcam63_rob_boost_var: Float = 25.0
    var rcam63_rob_motion_thresh: Float = 1.0
    var rcam63_rob_unb_thresh: Float = 1.0
    var rcam63_rob_unb_scale: Float = 0.2
    var rcam63_rob_unb_offset: Float = 0.45
    var rcam63_rob_dilate_div: Float = 3.0
    /// RCam robustness on the exact GPU model (Google's run bit for bit, slow) instead of the fast native kernels (core key
    /// "rcam63_rob_exact" -> Config::rcam63_rob_exact). Off by default.
    var rcam63_rob_exact: Bool = false
    /// Debug: RCam robustness passes on the CPU instead of Metal (key "rcam63_rob_cpu"), and per-burst debug data written to
    /// Documents/RCamRobustnessDebug (key "rob63s_debug_dump"). Both off by default.
    var rcam63_rob_cpu: Bool = false
    var rob63s_debug_dump: Bool = false
    /// RCam 6.3 Alignment (exact): RCam 6.3.017 MFM's own aligner feeds the RCam robustness and the merge (core key
    /// "rcam63_align"; only with RCam MFM Robustness). A new key, so no value saved by an older build applies.
    var rcam63_align: Bool = false
    /// RawLens MFSR Merge (core key "rawlens_mfsr" -> Config::rawlens_mfsr_enabled): the whole burst through RawLens's own
    /// MFSR (core/rawlens_pipeline.h) instead of this app's merge. A new key, so no value saved by an older build applies.
    var rawlens_mfsr: Bool = false
    /// Least-Squares SR Merge (core keys "lsq_merge" / "lsq_merge_cycles" -> Config::lsq_merge_enabled / lsq_merge_cycles):
    /// refines the kernel merge toward the weighted least-squares fit of every frame's raw samples (core/merge.cpp
    /// lsq_refine). New keys, so no value saved by an older build applies.
    var lsq_merge: Bool = false
    var lsq_merge_iterations: Int = 2
    /// RCam mode: request optical image stabilization (OIS) for every burst frame.
    var rcam_burst_ois: Bool = false
    var rcam_mfm_bilinear_upscale: Bool = false
    var rcam_mfm_min5x5: Bool = false
    /// Size n of the rcam hard ComputeLocalMin window (n x n). 5 = paper's 5x5.
    var rcam_mfm_min_window: Int = 5
    /// Compute R + the 5x5 at the merge-output (48MP) grid. Mutually exclusive with raw-res.
    var rcam_mfm_merge_res: Bool = false
    /// Build the Monte-Carlo noise model from the DNG NoiseProfile and apply it
    /// (guide green-only gate + operator noise subtraction, §3-§6). Off = device
    /// noise-blind (the reconstructed affine stand-in). Requires the RCam toggle.
    var rcam_mfm_noise_model: Bool = false
    /// §7: dilate AND 2× downsample the mask like RCam (coarser/blockier), then
    /// upsample back for our merge. true = byte-for-byte RCam. false = keep the mask
    /// at full guide resolution (finer, sharper boundaries).
    // DEFAULT OFF: the real DilateMask shader is a same-res 5x5 dilate (no 2x downsample).
    var rcam_mfm_dilate_2x: Bool = false
    /// RCam REJECTION_ONLY: on EVERY path, sample ref+comp with the sharper biquadratic
    /// (SampleBiquadraticAbsolute) + the biquadratic kFilterVarianceScale pair instead of
    /// the cubic B-spline (SampleBicubicAbsolute) + bicubic pair. Off = the exact
    /// non-REJECTION_ONLY (#else) match.
    var rcam_mfm_rejection_only: Bool = false
    /// Bilinear motion field: per-tile flow interpolated between tile centres, fetched
    /// by both the merge and the rcam robustness mask. Off by default (both nearest).
    var rcam_mfm_flow_bilinear: Bool = false
    /// RCam add-on: multiply the mask by a reference-vs-comparison structure-tensor match.
    var rcam_structure_match: Bool = false
    /// RCam robustness: demosaic the reference exactly where no other frame merged (hard rule). "ref_demosaic_hard".
    var ref_demosaic_hard: Bool = false
    /// RCam robustness: drop comparison frames blurrier than the reference. "blur_drop_enabled".
    var blur_drop_enabled: Bool = false
    /// MFM Unblocker (RCam path; exclusive with HF artifact rejection). Defaults 8.0 / 0.15 make it act
    /// (RCam's build constants 0.2 / 0.45 are inert: m never exceeds 0.265).
    var rcam_unblocker_enabled: Bool = false
    var rcam_unblocker_scale: Float = 8.0
    var rcam_unblocker_offset: Float = 0.15
    var rcam_structure_tau_strength: Float = 0.7
    var rcam_structure_tau_angle: Float = 0.35
    var rcam_structure_noise_k: Float = 1.0
    var rcam_structure_min_window: Int = 3
    /// RCam ComputeGuideImage o_gauss_cov: build the MERGE kernel from the RCam structure
    /// tensor (ConstructGaussianCovariance) instead of estimate_kernels. Opt-in, merge-
    /// critical; the six covariance constants default to the realshot2 2x-SRZ capture
    /// (per-shot in RCam, so re-tune for a different zoom/ISO).
    var rcam_mfm_kernel: Bool = false
    /// Offset-unit / size calibration for the RCam kernel (P = ln2 * scale * rr).
    var rcam_cov_scale: Float = 1.0
    /// kFilterVarianceScale (Config::rcam_filter_var_scale). 1.0 = off; RCam's
    /// literal RGB value is 0.090. Defaulted off because our variances are already
    /// measured on the filtered guide (see the Config comment).
    var rcam_filter_var_scale: Float = 1.0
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
    /// Sample the half-res guide stats with a cubic B-spline (MFM SampleBicubic)
    /// instead of our Dodgson quadratic when warping them for the robustness
    /// comparison. Smoother/blurrier sub-pixel sampling; applied to ref and comp
    /// alike. The paper uses Dodgson, so this is a MFM divergence; off by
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

    /// Options that are no longer in Settings: pinned to their defaults whenever the saved preset is loaded, so a
    /// value an older build saved cannot stay active with no way to see or change it. The RCam operator and its
    /// guide always run on the GPU.
    mutating func pinRemovedSettings() {
        let d = TuningParams.appDefaults
        coarsest_search_radius_fixed4 = d.coarsest_search_radius_fixed4
        coarsest_search_radius_delta = d.coarsest_search_radius_delta
        frame_drop_enabled = d.frame_drop_enabled
        structure_map_save = d.structure_map_save
        kernel_tensor16 = d.kernel_tensor16
        flow_upsample_candidates = d.flow_upsample_candidates
        bm_subpixel_enabled = d.bm_subpixel_enabled
        lk_every_level_enabled = d.lk_every_level_enabled
        align_ambiguous_fallback_enabled = d.align_ambiguous_fallback_enabled
        frame_discard_enabled = d.frame_discard_enabled
        frame_discard_min_fraction = d.frame_discard_min_fraction
        halftile_refine_enabled = d.halftile_refine_enabled
        halftile_refine_target_ts = d.halftile_refine_target_ts
        dense_flow_enabled = d.dense_flow_enabled
        feat_metric_refine_enabled = d.feat_metric_refine_enabled
        decimate_dense_align_enabled = d.decimate_dense_align_enabled
        affine_flow_enabled = d.affine_flow_enabled
        rcam_structure_match = d.rcam_structure_match
        rcam_mfm_flow_bilinear = d.rcam_mfm_flow_bilinear
        rcam_mfm_bilinear_upscale = d.rcam_mfm_bilinear_upscale
        rcam_mfm_merge_res = d.rcam_mfm_merge_res
        rcam_mfm_kernel = d.rcam_mfm_kernel
        rcam_cov_scale = d.rcam_cov_scale
        robustness_guide_res_bilinear = d.robustness_guide_res_bilinear
        merge_robustness_bilinear = d.merge_robustness_bilinear
        robustness_bicubic_guide = d.robustness_bicubic_guide
        isa_prealign_enabled = d.isa_prealign_enabled
        gyro_prealign_enabled = d.gyro_prealign_enabled
        flow_fb_consistency_enabled = d.flow_fb_consistency_enabled
        flow_consensus_enabled = d.flow_consensus_enabled
        robustness_per_channel = d.robustness_per_channel
        robustness_perceptual_sqrt = d.robustness_perceptual_sqrt
        debug_noise_model_disabled = d.debug_noise_model_disabled
        rob_mask_nn_enabled = d.rob_mask_nn_enabled
        exposure_match_enabled = d.exposure_match_enabled
        robust_nn_enabled = d.robust_nn_enabled
        robust_nn_v15_enabled = d.robust_nn_v15_enabled
        fb_conf_enabled = d.fb_conf_enabled
        fb_consensus_enabled = d.fb_consensus_enabled
        hfnn_enabled = d.hfnn_enabled
        mann_enabled = d.mann_enabled
        motion_geom_reject_enabled = d.motion_geom_reject_enabled
        edge_misalign_enabled = d.edge_misalign_enabled
        // The older RCam operator's knobs: "RCam MFM Robustness" is now RCam 6.3.017 MFM's exact robustness
        // (core/rob63s), which none of them tune.
        rcam_unblocker_enabled = d.rcam_unblocker_enabled
        rcam_unblocker_scale = d.rcam_unblocker_scale
        rcam_unblocker_offset = d.rcam_unblocker_offset
        rcam_mfm_noise_model = d.rcam_mfm_noise_model
        rcam_mfm_rob_noise = d.rcam_mfm_rob_noise
        rcam_mfm_boost = d.rcam_mfm_boost
        rcam_mfm_motion_thresh = d.rcam_mfm_motion_thresh
        rcam_mfm_boost_var_mult = d.rcam_mfm_boost_var_mult
        rcam_mfm_green_factor = d.rcam_mfm_green_factor
        rcam_mfm_mult_rgb = d.rcam_mfm_mult_rgb
        rcam_mfm_mult_green = d.rcam_mfm_mult_green
        rcam_mfm_k_rgb = d.rcam_mfm_k_rgb
        rcam_mfm_k_green = d.rcam_mfm_k_green
        rcam_mfm_rejection_only = d.rcam_mfm_rejection_only
        rcam_mfm_dilate_deadzone = d.rcam_mfm_dilate_deadzone
        rcam_mfm_dilate_2x = d.rcam_mfm_dilate_2x
        rcam_mfm_min5x5 = d.rcam_mfm_min5x5
        rcam_mfm_min_window = d.rcam_mfm_min_window
        rcam_mfm_raw_res = d.rcam_mfm_raw_res
        rcam_mfm_gpu = true
        rcam_mfm_gpu_guide = true
    }

    enum CodingKeys: String, CodingKey {
        case r_t, r_s1, r_s2, r_Mt
        case alignment_grey_fft, align_grid_offset_enabled
        case hf_min_texture_snr
        case flow_regularize_aperture_ratio
        case flow_reject_1d_ambiguity_ratio
        case k_detail, k_denoise, k_stretch, k_shrink, kernel_tensor16
        case frame_drop_enabled, frame_drop_radius, frame_drop_tile_score, frame_drop_max_bad_pct, frame_drop_min_frames
        case snr_auto_tune, alignment_tile_size, coarsest_search_radius_delta, coarsest_search_radius_fixed4
        case global_prealignment_enabled, global_prealignment_choose_reference
        case global_prealignment_rotation_range_deg, global_prealignment_rotation_step_deg
        case global_prealignment_max_shift
        case robustness_enabled, robustness_save_mask, structure_map_save, cref_enabled
        case ref_demosaic_fallback, ref_demosaic_share_lo, ref_demosaic_share_hi
        case ref_demosaic_steered, ref_demosaic_steer_h
        case hfnn_enabled, hfnn_gate, hfnn_strictness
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
        case robustness_per_channel, robustness_rcam_enabled = "robustness_gcam_enabled"
        case rcam_mult = "gcam_mult", rcam_thresh = "gcam_thresh", rcam_boost = "gcam_boost", rcam_tex_gate = "gcam_tex_gate", rcam_irr_gate = "gcam_irr_gate", rcam_green_k = "gcam_green_k", rcam_dilate_soft = "gcam_dilate_soft", rcam_filter_var_scale = "gcam_filter_var_scale"
        case rcam_mfm_green_factor = "gcam_sabre_green_factor", rcam_mfm_clip_point = "gcam_sabre_clip_point", rcam_mfm_k_rgb = "gcam_sabre_k_rgb", rcam_mfm_k_green = "gcam_sabre_k_green", rcam_mfm_rob_noise = "gcam_sabre_rob_noise"
        case rcam_mfm_mult_rgb = "gcam_sabre_mult_rgb", rcam_mfm_mult_green = "gcam_sabre_mult_green", rcam_mfm_boost = "gcam_sabre_boost", rcam_mfm_boost_var_mult = "gcam_sabre_boost_var_mult", rcam_mfm_motion_thresh = "gcam_sabre_motion_thresh"
        case rcam_mfm_gpu_guide = "gcam_sabre_gpu_guide_v2"
        case rcam_mfm_dilate_deadzone = "gcam_sabre_dilate_deadzone", rcam_mfm_dilate_div = "gcam_sabre_dilate_div", rcam_mfm_gpu = "gcam_sabre_gpu_v2", rcam_mfm_noise_model = "gcam_sabre_noise_model", rcam_mfm_dilate_2x = "gcam_sabre_dilate_2x", rcam_mfm_raw_res = "gcam_sabre_raw_res", rcam_save_reference = "gcam_save_reference", rcam63_unblocker = "gcam63_unblocker", rcam63_rob_cdm_rgb = "gcam63_rob_cdm_rgb", rcam63_rob_cdm_green = "gcam63_rob_cdm_green", rcam63_rob_noise_scale = "gcam63_rob_noise_scale", rcam63_rob_boost = "gcam63_rob_boost", rcam63_rob_boost_var = "gcam63_rob_boost_var", rcam63_rob_motion_thresh = "gcam63_rob_motion_thresh", rcam63_rob_unb_thresh = "gcam63_rob_unb_thresh", rcam63_rob_unb_scale = "gcam63_rob_unb_scale", rcam63_rob_unb_offset = "gcam63_rob_unb_offset", rcam63_rob_dilate_div = "gcam63_rob_dilate_div", rcam63_rob_exact = "gcam63_rob_exact", rcam63_rob_cpu = "gcam63_rob_cpu", rob63s_debug_dump, rcam63_align = "gcam63_align", rawlens_mfsr, lsq_merge, lsq_merge_iterations, rcam_burst_ois = "gcam_burst_ois", rcam_mfm_bilinear_upscale = "gcam_sabre_bilinear_upscale", rcam_mfm_min5x5 = "gcam_sabre_min5x5", rcam_mfm_merge_res = "gcam_sabre_merge_res", rcam_mfm_min_window = "gcam_sabre_min_window", rcam_mfm_rejection_only = "gcam_sabre_rejection_only", rcam_mfm_flow_bilinear = "gcam_sabre_flow_bilinear", rcam_mfm_kernel = "gcam_sabre_kernel", rcam_cov_scale = "gcam_cov_scale",
             rcam_unblocker_enabled = "gcam_unblocker_enabled", rcam_unblocker_scale = "gcam_unblocker_scale", rcam_unblocker_offset = "gcam_unblocker_offset",
             rcam_structure_match = "gcam_structure_match", rcam_structure_tau_strength = "gcam_structure_tau_strength", rcam_structure_tau_angle = "gcam_structure_tau_angle", rcam_structure_noise_k = "gcam_structure_noise_k", rcam_structure_min_window = "gcam_structure_min_window"
        case ref_demosaic_hard, blur_drop_enabled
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
        align_grid_offset_enabled = try c.decodeIfPresent(Bool.self, forKey: .align_grid_offset_enabled) ?? align_grid_offset_enabled
        hf_min_texture_snr = try c.decodeIfPresent(Float.self, forKey: .hf_min_texture_snr) ?? hf_min_texture_snr
        flow_regularize_aperture_ratio = try c.decodeIfPresent(Float.self, forKey: .flow_regularize_aperture_ratio) ?? flow_regularize_aperture_ratio
        flow_reject_1d_ambiguity_ratio = try c.decodeIfPresent(Float.self, forKey: .flow_reject_1d_ambiguity_ratio) ?? flow_reject_1d_ambiguity_ratio
        k_detail = try c.decodeIfPresent(Float.self, forKey: .k_detail) ?? k_detail
        k_denoise = try c.decodeIfPresent(Float.self, forKey: .k_denoise) ?? k_denoise
        k_stretch = try c.decodeIfPresent(Float.self, forKey: .k_stretch) ?? k_stretch
        k_shrink = try c.decodeIfPresent(Float.self, forKey: .k_shrink) ?? k_shrink
        kernel_tensor16 = try c.decodeIfPresent(Bool.self, forKey: .kernel_tensor16) ?? kernel_tensor16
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
        ref_demosaic_steered = try c.decodeIfPresent(Bool.self, forKey: .ref_demosaic_steered) ?? ref_demosaic_steered
        ref_demosaic_steer_h = try c.decodeIfPresent(Float.self, forKey: .ref_demosaic_steer_h) ?? ref_demosaic_steer_h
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
        robustness_rcam_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_rcam_enabled) ?? robustness_rcam_enabled
        rcam_mult = try c.decodeIfPresent(Float.self, forKey: .rcam_mult) ?? rcam_mult
        rcam_thresh = try c.decodeIfPresent(Float.self, forKey: .rcam_thresh) ?? rcam_thresh
        rcam_boost = try c.decodeIfPresent(Float.self, forKey: .rcam_boost) ?? rcam_boost
        rcam_tex_gate = try c.decodeIfPresent(Float.self, forKey: .rcam_tex_gate) ?? rcam_tex_gate
        rcam_irr_gate = try c.decodeIfPresent(Float.self, forKey: .rcam_irr_gate) ?? rcam_irr_gate
        rcam_green_k = try c.decodeIfPresent(Float.self, forKey: .rcam_green_k) ?? rcam_green_k
        rcam_dilate_soft = try c.decodeIfPresent(Float.self, forKey: .rcam_dilate_soft) ?? rcam_dilate_soft
        rcam_filter_var_scale = try c.decodeIfPresent(Float.self, forKey: .rcam_filter_var_scale) ?? rcam_filter_var_scale
        rcam_mfm_green_factor = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_green_factor) ?? rcam_mfm_green_factor
        rcam_mfm_clip_point = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_clip_point) ?? rcam_mfm_clip_point
        rcam_mfm_k_rgb = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_k_rgb) ?? rcam_mfm_k_rgb
        rcam_mfm_k_green = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_k_green) ?? rcam_mfm_k_green
        rcam_mfm_rob_noise = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_rob_noise) ?? rcam_mfm_rob_noise
        rcam_mfm_mult_rgb = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_mult_rgb) ?? rcam_mfm_mult_rgb
        rcam_mfm_mult_green = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_mult_green) ?? rcam_mfm_mult_green
        rcam_mfm_boost = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_boost) ?? rcam_mfm_boost
        rcam_mfm_boost_var_mult = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_boost_var_mult) ?? rcam_mfm_boost_var_mult
        rcam_mfm_motion_thresh = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_motion_thresh) ?? rcam_mfm_motion_thresh
        rcam_mfm_dilate_deadzone = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_dilate_deadzone) ?? rcam_mfm_dilate_deadzone
        rcam_mfm_dilate_div = try c.decodeIfPresent(Float.self, forKey: .rcam_mfm_dilate_div) ?? rcam_mfm_dilate_div
        rcam_mfm_gpu = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_gpu) ?? rcam_mfm_gpu
        rcam_mfm_gpu_guide = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_gpu_guide) ?? rcam_mfm_gpu_guide
        rcam_mfm_raw_res = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_raw_res) ?? rcam_mfm_raw_res
        rcam_save_reference = try c.decodeIfPresent(Bool.self, forKey: .rcam_save_reference) ?? rcam_save_reference
        rcam63_unblocker = try c.decodeIfPresent(Bool.self, forKey: .rcam63_unblocker) ?? rcam63_unblocker
        rcam63_rob_cdm_rgb = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_cdm_rgb) ?? rcam63_rob_cdm_rgb
        rcam63_rob_cdm_green = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_cdm_green) ?? rcam63_rob_cdm_green
        rcam63_rob_noise_scale = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_noise_scale) ?? rcam63_rob_noise_scale
        rcam63_rob_boost = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_boost) ?? rcam63_rob_boost
        rcam63_rob_boost_var = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_boost_var) ?? rcam63_rob_boost_var
        rcam63_rob_motion_thresh = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_motion_thresh) ?? rcam63_rob_motion_thresh
        rcam63_rob_unb_thresh = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_unb_thresh) ?? rcam63_rob_unb_thresh
        rcam63_rob_unb_scale = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_unb_scale) ?? rcam63_rob_unb_scale
        rcam63_rob_unb_offset = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_unb_offset) ?? rcam63_rob_unb_offset
        rcam63_rob_dilate_div = try c.decodeIfPresent(Float.self, forKey: .rcam63_rob_dilate_div) ?? rcam63_rob_dilate_div
        rcam63_rob_exact = try c.decodeIfPresent(Bool.self, forKey: .rcam63_rob_exact) ?? rcam63_rob_exact
        rcam63_rob_cpu = try c.decodeIfPresent(Bool.self, forKey: .rcam63_rob_cpu) ?? rcam63_rob_cpu
        rob63s_debug_dump = try c.decodeIfPresent(Bool.self, forKey: .rob63s_debug_dump) ?? rob63s_debug_dump
        rcam63_align = try c.decodeIfPresent(Bool.self, forKey: .rcam63_align) ?? rcam63_align
        rawlens_mfsr = try c.decodeIfPresent(Bool.self, forKey: .rawlens_mfsr) ?? rawlens_mfsr
        lsq_merge = try c.decodeIfPresent(Bool.self, forKey: .lsq_merge) ?? lsq_merge
        lsq_merge_iterations = try c.decodeIfPresent(Int.self, forKey: .lsq_merge_iterations) ?? lsq_merge_iterations
        rcam_burst_ois = try c.decodeIfPresent(Bool.self, forKey: .rcam_burst_ois) ?? rcam_burst_ois
        rcam_mfm_bilinear_upscale = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_bilinear_upscale) ?? rcam_mfm_bilinear_upscale
        rcam_mfm_min5x5 = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_min5x5) ?? rcam_mfm_min5x5
        rcam_mfm_merge_res = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_merge_res) ?? rcam_mfm_merge_res
        rcam_mfm_min_window = try c.decodeIfPresent(Int.self, forKey: .rcam_mfm_min_window) ?? rcam_mfm_min_window
        rcam_mfm_noise_model = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_noise_model) ?? rcam_mfm_noise_model
        rcam_mfm_dilate_2x = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_dilate_2x) ?? rcam_mfm_dilate_2x
        rcam_mfm_rejection_only = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_rejection_only) ?? rcam_mfm_rejection_only
        rcam_mfm_flow_bilinear = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_flow_bilinear) ?? rcam_mfm_flow_bilinear
        rcam_structure_match = try c.decodeIfPresent(Bool.self, forKey: .rcam_structure_match) ?? rcam_structure_match
        ref_demosaic_hard = try c.decodeIfPresent(Bool.self, forKey: .ref_demosaic_hard) ?? ref_demosaic_hard
        blur_drop_enabled = try c.decodeIfPresent(Bool.self, forKey: .blur_drop_enabled) ?? blur_drop_enabled
        rcam_unblocker_enabled = try c.decodeIfPresent(Bool.self, forKey: .rcam_unblocker_enabled) ?? rcam_unblocker_enabled
        rcam_unblocker_scale = try c.decodeIfPresent(Float.self, forKey: .rcam_unblocker_scale) ?? rcam_unblocker_scale
        rcam_unblocker_offset = try c.decodeIfPresent(Float.self, forKey: .rcam_unblocker_offset) ?? rcam_unblocker_offset
        rcam_structure_tau_strength = try c.decodeIfPresent(Float.self, forKey: .rcam_structure_tau_strength) ?? rcam_structure_tau_strength
        rcam_structure_tau_angle = try c.decodeIfPresent(Float.self, forKey: .rcam_structure_tau_angle) ?? rcam_structure_tau_angle
        rcam_structure_noise_k = try c.decodeIfPresent(Float.self, forKey: .rcam_structure_noise_k) ?? rcam_structure_noise_k
        rcam_structure_min_window = try c.decodeIfPresent(Int.self, forKey: .rcam_structure_min_window) ?? rcam_structure_min_window
        rcam_mfm_kernel = try c.decodeIfPresent(Bool.self, forKey: .rcam_mfm_kernel) ?? rcam_mfm_kernel
        rcam_cov_scale = try c.decodeIfPresent(Float.self, forKey: .rcam_cov_scale) ?? rcam_cov_scale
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
    @Published var statusText = "" {
        // Every status line (pipeline stages included) goes to the crash log's activity trail.
        didSet { CrashLog.breadcrumb(statusText) }
    }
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
    @Published var jpegFinishing: JPEGFinishing = {
        if let raw = UserDefaults.standard.string(forKey: "JPEGFinishing"),
           let f = JPEGFinishing(rawValue: raw) {
            return f
        }
        return .fuzeframe
    }() {
        didSet { UserDefaults.standard.set(jpegFinishing.rawValue, forKey: "JPEGFinishing") }
    }
    /// Low Light mode (Settings > Low Light, key "lowlight_mode", default off): the shutter runs Google Camera
    /// 8.4.167's whole Low Light shot (core/lowlight84_app.h): RCam's planner on a metering RAW frame, a bracketed
    /// RAW capture with lens stabilisation at the planned exposures, RCam's frame selection / AWB / hot pixels / MFM
    /// merge and the Low Light finishing. Needs the imported RCam 8.4 library.
    @Published var lowLightMode: Bool = UserDefaults.standard.bool(forKey: "nightsight_mode") {
        didSet {
            UserDefaults.standard.set(lowLightMode, forKey: "nightsight_mode")
            if !lowLightMode && astroMode { astroMode = false }   // Astrophotography is a Low Light sub-mode
            sessionQueue.async { self.updateAstroTicker() }
        }
    }
    /// Astrophotography ALLOWED (Settings > Low Light > Astrophotography, key "astro_mode", default off; RCam's
    /// pref_camera_astro). A Low Light sub-mode (turning it on turns Low Light on). As in RCam 8.4.167 a shot is an
    /// astro shot only when RCam's Java side has set its tripod flag (steady for >= 2 s and dark: AstroJava, fed per
    /// viewfinder frame); otherwise the shutter takes a handheld Low Light shot.
    @Published var astroMode: Bool = UserDefaults.standard.bool(forKey: "astro_mode") {
        didSet {
            UserDefaults.standard.set(astroMode, forKey: "astro_mode")
            if astroMode && !lowLightMode { lowLightMode = true }
            sessionQueue.async { self.updateAstroTicker() }
        }
    }
    /// Astrophotography at the camera's highest ISO (Settings > Night Sight > "Astro: Shoot at Max ISO", key
    /// "astro_max_iso", default off; NOT RCam): every astro frame keeps the planned exposure time and frame count but is
    /// captured at activeFormat.maxISO instead of the planned ISO (brighter frames, lower read noise, earlier clipping).
    @Published var astroMaxISO: Bool = UserDefaults.standard.bool(forKey: "astro_max_iso") {
        didSet { UserDefaults.standard.set(astroMaxISO, forKey: "astro_max_iso") }
    }
    /// Alignment tile size of the Night Sight / Astrophotography merge (Settings > Night Sight > "Alignment Tile", key
    /// "lowlight_align_tile", default 64; NOT RCam): 0 = GCam's SNR curve (16 above SNR 2.7, 64 from 0.5 to 2.7,
    /// 32 below), else 16 / 32 / 64. Read by the bridge (SRBridge LowLightAlignTile).
    @Published var lowLightAlignTile: Int = {
        let v = UserDefaults.standard.object(forKey: "lowlight_align_tile") as? Int ?? 64
        return [0, 16, 32, 64].contains(v) ? v : 64
    }() {
        didSet { UserDefaults.standard.set(lowLightAlignTile, forKey: "lowlight_align_tile") }
    }
    /// Merge sharpness of Night Sight / Astrophotography (Settings > Night Sight > "Merge Sharpness", key
    /// "lowlight_merge_snr_scale", default 1 = GCam; NOT RCam): GCam picks its merge kernels from the base frame's SNR;
    /// the bridge multiplies that SNR by this (2 / 4: the kernels GCam uses for cleaner frames, less smoothing).
    static let mergeSharpnessChoices: [Double] = [1, 2, 4]
    @Published var lowLightMergeSNRScale: Double = {
        let v = UserDefaults.standard.object(forKey: "lowlight_merge_snr_scale") as? Double ?? 1
        return CameraModel.mergeSharpnessChoices.contains(v) ? v : 1
    }() {
        didSet { UserDefaults.standard.set(lowLightMergeSNRScale, forKey: "lowlight_merge_snr_scale") }
    }
    /// Night Sight at 48MP with the GCam 7.1 pipeline (Settings > Night Sight > "48MP: Smooth Edges", key
    /// "lowlight_48mp_smooth_edges", default off = GCam's merge kernels; NOT RCam): the bridge widens the 2x-grid
    /// merge kernels (green x2, red / blue x3) so edges do not stair-step.
    @Published var lowLight48SmoothEdges: Bool = UserDefaults.standard.bool(forKey: "lowlight_48mp_smooth_edges") {
        didSet { UserDefaults.standard.set(lowLight48SmoothEdges, forKey: "lowlight_48mp_smooth_edges") }
    }
    /// Night Sight / Astrophotography with the GCam 7.1 pipeline, SABRE merge (Settings > Night Sight > "Save Robustness
    /// Mask", key "lowlight_save_mask", default off; NOT RCam): the merge's robustness mask (mean kept weight of the
    /// comparison frames, white = kept) is saved to Photos with the shot (<stem>_robustness.pgm -> JPEG).
    @Published var lowLightSaveMask: Bool = UserDefaults.standard.bool(forKey: "lowlight_save_mask") {
        didSet { UserDefaults.standard.set(lowLightSaveMask, forKey: "lowlight_save_mask") }
    }
    /// Same pipeline (Settings > Night Sight > "Save Raw Before Resolve", key "lowlight_save_unresolved", default off;
    /// NOT RCam): the merge before GCam's resolve step is saved as a second DNG (<stem>_unresolved.dng; JPG export:
    /// rendered to JPEG), its own Photos asset.
    @Published var lowLightSaveUnresolved: Bool = UserDefaults.standard.bool(forKey: "lowlight_save_unresolved") {
        didSet { UserDefaults.standard.set(lowLightSaveUnresolved, forKey: "lowlight_save_unresolved") }
    }

    /// The Night Sight debug files the bridge wrote next to `out` (GCam 7.1 SABRE merge only; missing files are
    /// skipped): the robustness mask (Save Robustness Mask) and the merge before its resolve (Save Raw Before Resolve).
    private func lowLightDebugOutputs(_ out: URL) -> (masks: [URL], dngs: [URL]) {
        let stem = out.deletingPathExtension().path
        var masks: [URL] = []
        var dngs: [URL] = []
        if lowLightSaveMask {
            let u = URL(fileURLWithPath: stem + "_robustness.pgm")
            if FileManager.default.fileExists(atPath: u.path) { masks.append(u) }
        }
        if lowLightSaveUnresolved {
            let u = URL(fileURLWithPath: stem + "_unresolved.dng")
            if FileManager.default.fileExists(atPath: u.path) { dngs.append(u) }
        }
        return (masks, dngs)
    }
    /// Hot-pixel removal of Night Sight / Astrophotography (Settings > Night Sight > "Hot Pixels", key
    /// "lowlight_hot_pixels", default 0; NOT RCam): 0 = GCam's, 1 = off, 2 = gentle (only pixels flagged in every one
    /// of the first frames).
    @Published var lowLightHotPixels: Int = {
        let v = UserDefaults.standard.integer(forKey: "lowlight_hot_pixels")
        return [0, 1, 2].contains(v) ? v : 0
    }() {
        didSet { UserDefaults.standard.set(lowLightHotPixels, forKey: "lowlight_hot_pixels") }
    }
    /// Astrophotography at the camera's limits (Settings > Night Sight > "Astro: Longest Shutter + Max ISO", key
    /// "astro_max_all", default off; NOT RCam): every astro frame at activeFormat.maxExposureDuration and maxISO; the
    /// frame count keeps the plan's total exposure time (or Astro: Total time when set).
    @Published var astroMaxAll: Bool = UserDefaults.standard.bool(forKey: "astro_max_all") {
        didSet { UserDefaults.standard.set(astroMaxAll, forKey: "astro_max_all") }
    }
    /// Astrophotography total capture time (Settings > Night Sight > "Astro: Total time", key "astro_total_seconds";
    /// NOT RCam): 0 = Auto (Google's tripod plan decides, up to 4 min); else the frames keep the planned exposure and
    /// their number is this time / that exposure (at least 2).
    @Published var astroTotalSeconds: Int = {
        let v = UserDefaults.standard.integer(forKey: "astro_total_seconds")
        return CameraModel.astroTotalChoices.contains(v) ? v : 0
    }() {
        didSet { UserDefaults.standard.set(astroTotalSeconds, forKey: "astro_total_seconds") }
    }
    static let astroTotalChoices = [0, 15, 30, 60, 120, 180, 240]
    /// Low Light noise reduction (Settings > Low Light, key "lowlight_nr", default 0.05; NOT RCam): RCam's luma and
    /// chroma denoisers in the Low Light / astro finishing see the noise x this (1 = Google's own denoise, 0 = off).
    /// Read by the bridge when a Low Light shot is finished (SRBridge LowLightNR).
    @Published var lowLightNR: Double = (UserDefaults.standard.object(forKey: "nightsight_nr") as? NSNumber)?.doubleValue ?? 0.05 {
        didSet { UserDefaults.standard.set(lowLightNR, forKey: "nightsight_nr") }
    }
    /// Settings > Noise Model (key "device_noise_model", default on): with the Project Indigo noise tables imported,
    /// every merge uses this iPhone's calibrated per-channel noise model at the frame's ISO instead of the DNG
    /// NoiseProfile. Read by the bridge (SRBridge DeviceNoiseSync) whenever a burst is merged.
    @Published var deviceNoiseModel: Bool = (UserDefaults.standard.object(forKey: "device_noise_model") as? NSNumber)?.boolValue ?? true {
        didSet { UserDefaults.standard.set(deviceNoiseModel, forKey: "device_noise_model") }
    }
    /// Low Light / Astrophotography finishing (Settings > Low Light > Finishing, key "lowlight_finishing", default
    /// RCam 7.1): read by the bridge when a Low Light shot is finished; 7.1 needs its own imported library.
    @Published var lowLightFinishing: LowLightFinishing = {
        if let raw = UserDefaults.standard.string(forKey: "lowlight_finishing"),
           let f = LowLightFinishing(rawValue: raw) {
            return f
        }
        return .v71
    }() {
        didSet { UserDefaults.standard.set(lowLightFinishing.rawValue, forKey: "lowlight_finishing") }
    }
    /// Low Light Pipeline (Settings > Low Light, key "lowlight_pipeline"; see LowLightPipeline): stored only when it
    /// differs from the default (RCam 7.1 with its library imported, else RCam 8.4), so the default follows the library.
    @Published var lowLightPipeline: LowLightPipeline = LowLightPipeline.current {
        didSet {
            if lowLightPipeline == LowLightPipeline.automatic {
                UserDefaults.standard.removeObject(forKey: "lowlight_pipeline")
            } else {
                UserDefaults.standard.set(lowLightPipeline.rawValue, forKey: "lowlight_pipeline")
            }
        }
    }
    /// After the 7.1 library is imported: the default pipeline may have changed.
    func refreshLowLightPipeline() {
        let p = LowLightPipeline.current
        if p != lowLightPipeline { lowLightPipeline = p }
    }
    /// Viewfinder state of the astro decision: "Astro ready" / "Keep steady" / "Too bright for astro" ("" = off).
    @Published var astroStatus = ""
    /// Astrophotography capture running (the viewfinder shows astroCountdown and a Cancel button).
    @Published var astroActive = false
    @Published var astroCountdown = ""
    /// Last Settings > Debug: Camera Capability Probe result ("Saved probe-....txt" or why it did not run).
    @Published var probeStatus = ""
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
            // A fresh preset already has Save Robustness Mask off: the one-time switch-off below must not undo a
            // choice made from here on.
            UserDefaults.standard.set(true, forKey: "TuningParamsSaveMaskOffOnce")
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
            // Save Robustness Mask is off by default, but a preset saved while it was on (its default when the
            // toggle was added, fbac8dd) keeps loading it on. Switch it off once, and only it; turning it on
            // afterwards sticks.
            let maskOffKey = "TuningParamsSaveMaskOffOnce"
            if !UserDefaults.standard.bool(forKey: maskOffKey) {
                UserDefaults.standard.set(true, forKey: maskOffKey)
                if params.robustness_save_mask {
                    params.robustness_save_mask = false
                    if let repaired = try? JSONEncoder().encode(params) {
                        UserDefaults.standard.set(repaired, forKey: "TuningParams")
                    }
                }
            }
            // Options removed from Settings go back to their defaults (they have no control any more).
            let before = params
            params.pinRemovedSettings()
            if params != before, let pinned = try? JSONEncoder().encode(params) {
                UserDefaults.standard.set(pinned, forKey: "TuningParams")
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

    private enum CaptureKind { case none, burst, zsl, nightMeter }
    /// Low Light shot in progress (session queue): the planned frames (exposure s, ISO) the brackets take, and
    /// the planner's summary for the save message. nightBurstPending hands the burst to processBurst.
    private var nightActive = false
    private var nightPlan: [(exposure: Double, iso: Float)] = []
    private var nightPlanNote = ""
    private var nightBurstPending = false
    /// uniqueID of the metering photo's settings: its didFinishCaptureFor must not start a bracket.
    private var nightMeterID: Int64 = -1
    /// Astrophotography state (session queue): this shot is astro, frames go to the bridge as they arrive, Cancel.
    private var nightAstro = false
    private var astroCapturing = false
    private var astroEnded = false
    private var astroCancelRequested = false
    private var astroStart = Date()
    private var astroExposure = 1.0
    private var astroOutURL: URL?
    private var astroJPEGURL: URL?
    /// The per-viewfinder-frame feed of RCam's Java side (camera queue timer while Low Light + Astrophotography).
    private var astroTicker: DispatchSourceTimer?
    private var astroLastFrame: Double = 0
    private var lastAstroStatus = ""
    /// Camera Capability Probe (CameraProbe.swift) running: the shutter and a second probe are refused.
    var probeRunning = false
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
        SRBridge.astroResetDetectors()   // gzy.d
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
        updateAstroTicker()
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
        guard !isBusy, !probeRunning else { return }
        if lowLightMode {
            captureLowLight(astro: astroMode)
            return
        }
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
            self.nightActive = false
            self.nightBurstPending = false
            self.nightPlan = []
            SRBridge.setLowLightRequestedExposures([], isos: [])
            SRBridge.astroFreeze(false)
            if self.astroCapturing || self.nightAstro {
                self.astroCapturing = false
                self.nightAstro = false
                self.processingQueue.async { SRBridge.abortAstro() }
                DispatchQueue.main.async { self.astroActive = false; self.astroCountdown = "" }
            }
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
        // Low Light: brackets of the planned frames (each entry its own exposure / ISO, RCam's BurstSpec clamped to
        // this device), lens stabilisation on where bracketed capture supports it, up to
        // maxBracketedCapturePhotoCount per bracket; the next bracket starts from didFinishCaptureFor.
        if nightActive && !isZSL {
            let maxN = max(1, photoOutput.maxBracketedCapturePhotoCount)
            let n = max(1, min(maxN, currentBurstTotal - capturesRequested))
            guard capturesRequested + n <= nightPlan.count else {
                abortBurst("Night Sight: capture plan out of range")
                return false
            }
            let items: [AVCaptureBracketedStillImageSettings] = (0..<n).map { i in
                let p = nightPlan[capturesRequested + i]
                return AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                    exposureDuration: CMTime(seconds: p.exposure, preferredTimescale: 1_000_000_000),
                    iso: p.iso)
            }
            let bracket = AVCapturePhotoBracketSettings(rawPixelFormatType: rawFormat,
                                                        processedFormat: nil,
                                                        bracketedSettings: items)
            bracket.isLensStabilizationEnabled = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
            bracket.flashMode = .off
            bracket.photoQualityPrioritization = .speed
            bracket.isAutoStillImageStabilizationEnabled = false
            applyRawCaptureLimits(to: bracket)
            applyShutterSoundSuppression(to: bracket)
            capturesRequested += n
            photoOutput.capturePhoto(with: bracket, delegate: self)
            return true
        }
        // OIS During Burst (RCam mode). iOS only lets an app turn lens stabilization
        // on explicitly for a BRACKETED capture, so the frames are taken as RAW brackets
        // of up to maxBracketedCapturePhotoCount, each element at exactly the current
        // exposure and ISO (the burst's locked values), with isLensStabilizationEnabled.
        // Every photo still arrives through didFinishProcessingPhoto and the next
        // bracket starts from didFinishCaptureFor, as for single frames.
        if tuningParams.rcam_burst_ois && tuningParams.robustness_rcam_enabled &&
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
        // Low Light: a Low Light capture, or imported DNGs while the mode is on
        if nightBurstPending || (lowLightMode && importedDNGs.count >= 2) {
            nightBurstPending = false
            processLowLight()
            return
        }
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
        // Imported DNGs are never cropped (cropZoomForCapture is 1 for them), so they take the selected
        // 12MP / 48MP scale like an uncropped capture. (This was `!usingDocDNGs && ...`, which forced every
        // import to 2x / 48MP regardless of the selection.)
        let useSelectedOutputScale = cropZoomForCapture <= 1.0001
        let algorithmScale: Float = useSelectedOutputScale
            ? outputResolutionMode.algorithmScale
            : 2.0
        // The burst's settings, for the crash log (built step by step to keep the type checker fast).
        let crumbFrames = usingDocDNGs ? paths.count : max(rawFrames.count, paths.count)
        var crumb = "processBurst: " + (usingDocDNGs ? "import" : "capture")
        crumb += ", frames \(crumbFrames), scale \(algorithmScale), zoom \(cropZoomForCapture)"
        crumb += ", format \(exportFormat), tile \(tuningParams.alignment_tile_size)"
        crumb += ", gcamRobustness \(tuningParams.robustness_rcam_enabled)"
        crumb += ", noiseModel \(tuningParams.rcam_mfm_noise_model)"
        crumb += ", saveReference \(tuningParams.rcam_save_reference)"
        crumb += ", demosaic hard \(tuningParams.ref_demosaic_hard) soft \(tuningParams.ref_demosaic_fallback)"
        crumb += ", gridOffset \(tuningParams.align_grid_offset_enabled)"
        CrashLog.breadcrumb(crumb)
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
            "align_grid_offset_enabled": NSNumber(value: tuningParams.align_grid_offset_enabled),
            "hf_min_texture_snr": NSNumber(value: tuningParams.hf_min_texture_snr),
            "flow_regularize_aperture_ratio": NSNumber(value: tuningParams.flow_regularize_aperture_ratio),
            "flow_reject_1d_ambiguity_ratio": NSNumber(value: tuningParams.flow_reject_1d_ambiguity_ratio),
            "k_detail": NSNumber(value: tuningParams.k_detail),
            "k_denoise": NSNumber(value: tuningParams.k_denoise),
            "k_stretch": NSNumber(value: tuningParams.k_stretch),
            "k_shrink": NSNumber(value: tuningParams.k_shrink),
            "kernel_tensor16": NSNumber(value: tuningParams.kernel_tensor16),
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
            "ref_demosaic_steered": NSNumber(value: tuningParams.ref_demosaic_steered),
            "ref_demosaic_steer_h": NSNumber(value: tuningParams.ref_demosaic_steer_h),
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
            "robustness_gcam_enabled": NSNumber(value: tuningParams.robustness_rcam_enabled),
            "gcam_mult": NSNumber(value: tuningParams.rcam_mult),
            "gcam_thresh": NSNumber(value: tuningParams.rcam_thresh),
            "gcam_boost": NSNumber(value: tuningParams.rcam_boost),
            "gcam_tex_gate": NSNumber(value: tuningParams.rcam_tex_gate),
            "gcam_irr_gate": NSNumber(value: tuningParams.rcam_irr_gate),
            "gcam_green_k": NSNumber(value: tuningParams.rcam_green_k),
            "gcam_dilate_soft": NSNumber(value: tuningParams.rcam_dilate_soft),
            "gcam_filter_var_scale": NSNumber(value: tuningParams.rcam_filter_var_scale),
            "gcam_sabre_green_factor": NSNumber(value: tuningParams.rcam_mfm_green_factor),
            "gcam_sabre_clip_point": NSNumber(value: tuningParams.rcam_mfm_clip_point),
            "gcam_sabre_k_rgb": NSNumber(value: tuningParams.rcam_mfm_k_rgb),
            "gcam_sabre_k_green": NSNumber(value: tuningParams.rcam_mfm_k_green),
            "gcam_sabre_rob_noise": NSNumber(value: tuningParams.rcam_mfm_rob_noise),
            "gcam_sabre_mult_rgb": NSNumber(value: tuningParams.rcam_mfm_mult_rgb),
            "gcam_sabre_mult_green": NSNumber(value: tuningParams.rcam_mfm_mult_green),
            "gcam_sabre_boost": NSNumber(value: tuningParams.rcam_mfm_boost),
            "gcam_sabre_boost_var_mult": NSNumber(value: tuningParams.rcam_mfm_boost_var_mult),
            "gcam_sabre_motion_thresh": NSNumber(value: tuningParams.rcam_mfm_motion_thresh),
            "gcam_sabre_dilate_deadzone": NSNumber(value: tuningParams.rcam_mfm_dilate_deadzone),
            "gcam_sabre_dilate_div": NSNumber(value: tuningParams.rcam_mfm_dilate_div),
            "gcam_sabre_gpu": NSNumber(value: tuningParams.rcam_mfm_gpu),
            "gcam_sabre_gpu_guide": NSNumber(value: tuningParams.rcam_mfm_gpu_guide),
            "gcam_sabre_raw_res": NSNumber(value: tuningParams.rcam_mfm_raw_res),
            "gcam_save_reference": NSNumber(value: tuningParams.rcam_save_reference),
            "gcam63_unblocker": NSNumber(value: tuningParams.rcam63_unblocker),
            "gcam63_rob_cdm_rgb": NSNumber(value: tuningParams.rcam63_rob_cdm_rgb),
            "gcam63_rob_cdm_green": NSNumber(value: tuningParams.rcam63_rob_cdm_green),
            "gcam63_rob_noise_scale": NSNumber(value: tuningParams.rcam63_rob_noise_scale),
            "gcam63_rob_boost": NSNumber(value: tuningParams.rcam63_rob_boost),
            "gcam63_rob_boost_var": NSNumber(value: tuningParams.rcam63_rob_boost_var),
            "gcam63_rob_motion_thresh": NSNumber(value: tuningParams.rcam63_rob_motion_thresh),
            "gcam63_rob_unb_thresh": NSNumber(value: tuningParams.rcam63_rob_unb_thresh),
            "gcam63_rob_unb_scale": NSNumber(value: tuningParams.rcam63_rob_unb_scale),
            "gcam63_rob_unb_offset": NSNumber(value: tuningParams.rcam63_rob_unb_offset),
            "gcam63_rob_dilate_div": NSNumber(value: tuningParams.rcam63_rob_dilate_div),
            "gcam63_rob_exact": NSNumber(value: tuningParams.rcam63_rob_exact),
            "gcam63_rob_cpu": NSNumber(value: tuningParams.rcam63_rob_cpu),
            "rob63s_debug_dump": NSNumber(value: tuningParams.rob63s_debug_dump),
            "gcam63_align": NSNumber(value: tuningParams.rcam63_align),
            "rawlens_mfsr": NSNumber(value: tuningParams.rawlens_mfsr),
            "lsq_merge": NSNumber(value: tuningParams.lsq_merge),
            "lsq_merge_cycles": NSNumber(value: tuningParams.lsq_merge_iterations),
            "gcam_sabre_bilinear_upscale": NSNumber(value: tuningParams.rcam_mfm_bilinear_upscale),
            "gcam_sabre_min5x5": NSNumber(value: tuningParams.rcam_mfm_min5x5),
            "gcam_sabre_merge_res": NSNumber(value: tuningParams.rcam_mfm_merge_res),
            "gcam_sabre_min_window": NSNumber(value: tuningParams.rcam_mfm_min_window),
            "gcam_sabre_noise_model": NSNumber(value: tuningParams.rcam_mfm_noise_model),
            "gcam_sabre_dilate_2x": NSNumber(value: tuningParams.rcam_mfm_dilate_2x),
            "gcam_sabre_rejection_only": NSNumber(value: tuningParams.rcam_mfm_rejection_only),
            "gcam_sabre_flow_bilinear": NSNumber(value: tuningParams.rcam_mfm_flow_bilinear),
            "gcam_structure_match": NSNumber(value: tuningParams.rcam_structure_match),
            "ref_demosaic_hard": NSNumber(value: tuningParams.ref_demosaic_hard),
            "blur_drop_enabled": NSNumber(value: tuningParams.blur_drop_enabled),
            "gcam_unblocker_enabled": NSNumber(value: tuningParams.rcam_unblocker_enabled),
            "gcam_unblocker_scale": NSNumber(value: tuningParams.rcam_unblocker_scale),
            "gcam_unblocker_offset": NSNumber(value: tuningParams.rcam_unblocker_offset),
            "gcam_structure_tau_strength": NSNumber(value: tuningParams.rcam_structure_tau_strength),
            "gcam_structure_tau_angle": NSNumber(value: tuningParams.rcam_structure_tau_angle),
            "gcam_structure_noise_k": NSNumber(value: tuningParams.rcam_structure_noise_k),
            "gcam_structure_min_window": NSNumber(value: tuningParams.rcam_structure_min_window),
            "gcam_sabre_kernel": NSNumber(value: tuningParams.rcam_mfm_kernel),
            "gcam_cov_scale": NSNumber(value: tuningParams.rcam_cov_scale),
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
                self?.progress = 0.15 + frac * 0.85
                // The per-frame "Frame N: analyze" and "Noise ..." (alpha/beta/SNR)
                // stage strings are no longer surfaced in the UI; only the progress
                // bar advances and the sticky "Processing…" line stays. Errors are
                // still captured so finish() can report them.
                if stage.hasPrefix("Error") { self?.lastPipelineError = stage }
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

        // JPG through a finishing (Settings > JPEG Finishing): FuzeFrame's own (built in) or our reproduction of RCam
        // 8.4's (imported library; FuzeFrame's without it). Both need the merge's reference frame (metadata + raw),
        // which the bridge keeps for this burst. "Standard": the standard renderer (renderExportJPEG).
        let rcamJPEG = exportFormat == .jpg && jpegFinishing != .standard
        SRBridge.setJPEGFinishingBuiltin(!jpegFinishing.needsRcam84Library || !SRBridge.rcam84LibraryInstalled())
        SRBridge.setJPEGFinishingLowLight(jpegFinishing == .rcam84night)
        SRBridge.setRcam84JPEGRequested(rcamJPEG)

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
            // RCam: the reference frame alone through the same merge (<stem>_reference.dng), its own Photos asset.
            var extraDNGs: [URL] = []
            if tuningParams.rcam_save_reference && tuningParams.robustness_rcam_enabled {
                let refURL = URL(fileURLWithPath: base + "_reference.dng")
                if FileManager.default.fileExists(atPath: refURL.path) { extraDNGs.append(refURL) }
            }
            saveToPhotos(url: outURL, robustnessMasks: robURLs, extraDNGs: extraDNGs, preview: preview,
                         burstDir: burstDir, rcamJPEG: rcamJPEG)
        } else {
            SRBridge.releaseRcam84BaseFrame()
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

    /// JPG export of a merged DNG. rcam: through a finishing from the kept reference frame (FuzeFrame's built-in
    /// one or RCam 8.4's, as set by +setJPEGFinishingBuiltin:); when it cannot run for this shot, the standard
    /// renderer above.
    /// `note` is a short status line for the save message ("" = nothing to say).
    private static func renderJPEG(fromDNG dngURL: URL, rcam: Bool) -> (url: URL?, note: String) {
        guard rcam else {
            return (renderExportJPEG(fromDNG: dngURL), "standard JPEG")
        }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("handheld_sr_finish_\(UUID().uuidString).jpg")
        if SRBridge.exportRcam84JPEG(fromLinearDNG: dngURL.path, toPath: outURL.path) {
            let label = SRBridge.rcam84LastJPEGLabel()
            if !label.isEmpty { return (outURL, label) }
            let note = SRBridge.rcam84LastJPEGNote()
            return (outURL, note.hasPrefix("FuzeFrame") ? "FuzeFrame finishing" : "GCam 8.4 finishing")
        }
        try? FileManager.default.removeItem(at: outURL)
        let why = SRBridge.rcam84LastJPEGNote()
        return (renderExportJPEG(fromDNG: dngURL), why.isEmpty ? "standard JPEG" : "standard JPEG (finishing: \(why))")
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
                              burstDir: URL?, rcamJPEG: Bool = false, nightJPEG: URL? = nil, nightNote: String = "") {
        let format = exportFormat
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                SRBridge.releaseRcam84BaseFrame()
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
            // Short note on how the JPG was made, appended to the save message.
            var jpegNote = ""
            if let nj = nightJPEG, FileManager.default.fileExists(atPath: nj.path) {
                // Low Light: the shot's own JPEG (RCam's Low Light finishing on the merge). JPG export saves it;
                // DNG export saves the merge (its IFD0 preview was rendered by the MFM engine) and the JPEG only
                // gives the in-app thumbnail.
                jpegNote = nightNote
                if format == .jpg {
                    saveURL = nj
                    tempJPEG = nj
                }
                ispThumb = Self.thumbnailImage(fromFile: nj, maxSide: 1600) ?? preview
            } else if format == .dng {
                // DNG-only asset: embed tone-mapped JPEG SubIFD so Photos can
                // thumbnail (ImageIO cannot decode Deflate LinearRaw IFD0), and
                // reuse that exact render as the in-app thumbnail.
                ispThumb = SRBridge.embedJPEGPreview(inDNG: url.path, maxSide: 4096) ?? preview
            } else if format == .jpg {
                if rcamJPEG {
                    DispatchQueue.main.async { self.statusText = "Finishing JPEG\u{2026}" }
                }
                let rendered = Self.renderJPEG(fromDNG: url, rcam: rcamJPEG)
                jpegNote = rendered.note
                if let jpg = rendered.url {
                    saveURL = jpg
                    tempJPEG = jpg
                    // Decoded back from the JPEG that was actually written, so
                    // the thumbnail cannot drift from the saved file.
                    ispThumb = Self.thumbnailImage(fromFile: jpg, maxSide: 1600) ?? preview
                } else {
                    SRBridge.releaseRcam84BaseFrame()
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
                if format == .dng {
                    _ = SRBridge.embedJPEGPreview(inDNG: dng.path, maxSide: 4096)
                    extraFiles.append((dng, true))
                } else if let jpg = Self.renderJPEG(fromDNG: dng, rcam: rcamJPEG).url {
                    extraFiles.append((jpg, false))
                }
            }
            // Every JPEG of this shot is written: free the kept reference frame.
            SRBridge.releaseRcam84BaseFrame()
            let label = format == .jpg ? "JPG" : "DNG"
            let noteSuffix = jpegNote.isEmpty ? "" : " \u{00B7} " + jpegNote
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
                                       ? "Saved \(label) + \(maskJPEGs.count) robustness mask\(maskJPEGs.count == 1 ? "" : "s") to Photos" + noteSuffix
                                       : "Saved super-res \(label) to Photos" + noteSuffix)
                                    : "Could not save to Photos")
                }
                self.removeBurstDir(burstDir)
                self.burstDir = nil
            })
        }
    }

    /// The RCam shutter sound (Resources/rcam_shutter.wav, 0.14 s), registered once as
    /// a system sound so it starts with no player latency. Like every system sound it
    /// follows the ringer volume and the silent switch. Falls back to the system
    /// shutter (1108) if the file is missing.
    private static let rcamShutterSoundID: SystemSoundID? = {
        guard let url = Bundle.main.url(forResource: "rcam_shutter", withExtension: "wav") else { return nil }
        var sid: SystemSoundID = 0
        return AudioServicesCreateSystemSoundID(url as CFURL, &sid) == kAudioServicesNoError ? sid : nil
    }()

    private func playShutterSound() {
        guard shutterSoundEnabled else { return }
        AudioServicesPlaySystemSound(Self.rcamShutterSoundID ?? 1108)
    }

    /// Last "Error…" line the C++ pipeline reported, kept because finish()
    /// overwrites statusText with its own summary.
    private var lastPipelineError = ""

    private func finish(success: Bool, message: String) {
        SRBridge.astroFreeze(false)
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
        if captureKind == .nightMeter {
            handleNightMeterPhoto(photo, error: error)
            return
        }
        if astroCapturing {
            handleAstroPhoto(photo, error: error)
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

        if capturesProcessed == currentBurstTotal && nightActive {
            let summary = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
                ? "OIS active on \(oisActiveFrames)/\(currentBurstTotal) frames"
                : "OIS during bracketed capture not supported on this camera"
            DispatchQueue.main.async { self.oisSummary = summary }
            nightActive = false
            nightBurstPending = true
            unlockAfterBurst()
            captureKind = .none
            processingQueue.async { self.processBurst() }
            return
        }
        if capturesProcessed == currentBurstTotal {
            if tuningParams.rcam_burst_ois && tuningParams.robustness_rcam_enabled {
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
            if resolvedSettings.uniqueID == self.nightMeterID { return }   // Low Light's metering frame
            if self.astroCapturing {
                if error != nil { self.astroCancelRequested = true }   // keep what was merged so far
                if self.astroCancelRequested {
                    if self.capturesProcessed >= self.capturesRequested { self.endAstroCapture() }
                    return
                }
            }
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

// MARK: - Low Light mode (Settings > Low Light)
//
// Shutter -> one metering RAW frame at the current exposure -> RCam 8.4.167's Low Light planner on it (our exact
// Low Light AE gives the scene's TETs, as lowlight84 --plan-from-dng; gyro speed = motion / tripod input) ->
// bracketed RAW capture of the planned frames (each entry its own exposure / ISO, lens stabilisation on, as many
// brackets as needed) -> SRBridge.processLowLightRawFrames (frame selection, RCam AWB, hot pixels, RCam 8.4 MFM,
// Low Light finishing) -> Photos. Everything Google's is read from the imported library; without it the shot is
// refused with the reason.

extension CameraModel {
    func captureLowLight(astro: Bool = false) {
        // Low Light Pipeline RCam 7.1 needs only its own library; RCam 8.4 (also the fallback) needs the 8.4 library
        guard (LowLightPipeline.current == .v71 && SRBridge.rcam71LibraryInstalled()) || SRBridge.rcam84LibraryInstalled() else {
            statusText = (astro ? "Astrophotography" : "Night Sight")
                + (LowLightPipeline.current == .v71
                   ? " needs the Google Camera 7.1 library (Settings > Night Sight > Import) or the 8.4 library"
                   : " needs the Google Camera 8.4 library: Settings > JPEG Finishing > Import")
            return
        }
        // FORCED (user decision 2026-12-09): with Astrophotography on, EVERY shot is an astro shot (tripod plan, streaming
        // merge, sky processing). RCam itself only takes one with its tripod flag (eam.m(): steady >= 2 s and dark).
        SRBridge.astroFreeze(true)   // eam.k: the flag is frozen during the capture
        flushPendingLensSwitch()
        playShutterSound()
        isBusy = true
        isCapturing = true
        isProcessing = false
        progress = 0
        captureFraction = 0
        burstPreviewThumb = nil
        statusText = "Night Sight: metering\u{2026}"
        sessionQueue.async(qos: .userInteractive) {
            self.pipelineBusy = true
            self.pauseZSLForProcessing()
            if self.cachedRawPixelFormat == nil {
                self.cachedRawPixelFormat = self.photoOutput.availableRawPhotoPixelFormatTypes.first
            }
            guard let rawFormat = self.cachedRawPixelFormat else {
                self.abortBurst("Night Sight: RAW capture is not supported on this camera")
                return
            }
            self.ensureReadyBurstDir()
            guard let dir = self.readyBurstDir else {
                self.abortBurst("Could not create capture folder")
                return
            }
            self.burstDir = dir
            self.readyBurstDir = nil
            self.capturedRawFrames.removeAll(keepingCapacity: true)
            self.capturedDNGs.removeAll(keepingCapacity: true)
            self.frameCaptureTimes.removeAll(keepingCapacity: true)
            self.burstInputMode = .undecided
            self.capturesRequested = 0
            self.capturesProcessed = 0
            self.currentBurstTotal = 1
            self.oisActiveFrames = 0
            self.pendingBurstPreview = nil
            self.nightPlan = []
            SRBridge.setLowLightRequestedExposures([], isos: [])
            self.nightPlanNote = ""
            self.nightBurstPending = false
            self.nightActive = true
            self.nightAstro = astro
            self.astroCapturing = false
            self.zslCapturing = false
            self.captureKind = .nightMeter
            // the metering frame: one RAW photo at the camera's current exposure (+ a small preview for the thumbnail)
            let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFormat)
            settings.flashMode = .off
            settings.photoQualityPrioritization = .speed
            settings.isAutoStillImageStabilizationEnabled = false
            if let fmt = settings.availablePreviewPhotoPixelFormatTypes.first {
                settings.previewPhotoFormat = [kCVPixelBufferPixelFormatTypeKey as String: fmt,
                                               kCVPixelBufferWidthKey as String: 320,
                                               kCVPixelBufferHeightKey as String: 320]
            }
            self.applyRawCaptureLimits(to: settings)
            self.applyShutterSoundSuppression(to: settings)
            self.nightMeterID = settings.uniqueID
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    /// The metering frame arrived (photo delegate queue): plan the burst off the session queue, then capture it.
    func handleNightMeterPhoto(_ photo: AVCapturePhoto, error: Error?) {
        if let error = error {
            abortBurst("Night Sight metering failed: \(error.localizedDescription)")
            return
        }
        guard let dir = burstDir else {
            abortBurst("Night Sight: no capture folder")
            return
        }
        let url = dir.appendingPathComponent("nightsight_meter.raw16")
        guard let frame = autoreleasepool(invoking: { rawFrameDictionary(from: photo, writingTo: url) }) else {
            try? FileManager.default.removeItem(at: url)
            abortBurst("Night Sight: the metering frame has no usable RAW data")
            return
        }
        if pendingBurstPreview == nil, let pb = photo.previewPixelBuffer {
            let ci = CIImage(cvPixelBuffer: pb)
            if let cg = Self.thumbCIContext.createCGImage(ci, from: ci.extent) {
                pendingBurstPreview = UIImage(cgImage: cg, scale: 1,
                                              orientation: cameraSelection == .front ? .leftMirrored : .right)
            }
        }
        captureKind = .none
        let width = (frame["width"] as? NSNumber)?.doubleValue ?? 4032
        sessionQueue.async {
            guard let d = self.device else {
                try? FileManager.default.removeItem(at: url)
                self.abortBurst("Night Sight: no camera")
                return
            }
            let fmt = d.activeFormat
            let minE = CMTimeGetSeconds(fmt.minExposureDuration)
            let maxE = CMTimeGetSeconds(fmt.maxExposureDuration)
            let fov = Double(fmt.videoFieldOfView) * .pi / 180.0
            let focalPx = fov > 0 ? (width * 0.5) / tan(fov * 0.5) : 0
            let gyro = self.gyroTracker.meanAngularSpeed(window: 0.5) ?? -1
            let minISO = fmt.minISO, maxISO = fmt.maxISO
            let astro = self.nightAstro
            DispatchQueue.main.async { self.statusText = "Night Sight: planning\u{2026}" }
            self.processingQueue.async {
                let plan = SRBridge.planLowLight(withMeteringFrame: frame, gyroRadPerSec: gyro,
                                                   minExposure: minE, maxExposure: maxE,
                                                   minISO: minISO, maxISO: maxISO, focalPx: focalPx,
                                                   astro: astro)
                try? FileManager.default.removeItem(at: url)
                self.sessionQueue.async { self.startLowLightBursts(plan) }
            }
        }
    }

    /// Session queue: the planner's frames -> bracketed RAW captures (captureNextRaw's Low Light branch).
    private func startLowLightBursts(_ plan: [String: Any]) {
        guard nightActive else { return }   // aborted meanwhile
        let ok = (plan["ok"] as? NSNumber)?.boolValue ?? false
        let entries = (plan["frames"] as? [Any]) ?? []
        var frames: [(exposure: Double, iso: Float)] = []
        for e in entries {
            guard let d = e as? [String: Any],
                  let ex = (d["exposure"] as? NSNumber)?.doubleValue,
                  let iso = (d["iso"] as? NSNumber)?.floatValue else { continue }
            frames.append((ex, iso))
        }
        guard ok, !frames.isEmpty, frames.count == entries.count else {
            let why = (plan["why"] as? String) ?? "the planner produced no frames"
            abortBurst("Night Sight: \(why)")
            return
        }
        nightPlanNote = (plan["note"] as? String) ?? ""
        if nightAstro && UserDefaults.standard.bool(forKey: "astro_max_all"), let d = device {
            // Settings > Astro: Longest Shutter + Max ISO: every frame at the camera's longest exposure and highest ISO,
            // as many frames as the plan's total exposure time (Astro: Total time below overrides the count)
            let maxE = CMTimeGetSeconds(d.activeFormat.maxExposureDuration)
            let maxISO = d.activeFormat.maxISO
            if maxE.isFinite, maxE > 0, maxISO > 0 {
                let plannedSeconds = frames.reduce(0.0) { $0 + $1.exposure }
                let count = max(2, Int((plannedSeconds / maxE).rounded(.up)))
                let planned = frames.count
                frames = Array(repeating: (exposure: maxE, iso: maxISO), count: count)
                nightPlanNote += String(format: " \u{00B7} longest shutter + max ISO: %d x %.2f s at ISO %.0f (planned %d frames)",
                                        count, maxE, maxISO, planned)
            }
        } else if nightAstro && UserDefaults.standard.bool(forKey: "astro_max_iso"), let d = device {
            // Settings > Astro: Shoot at Max ISO: the planned exposures and frame count, every frame at the highest ISO
            let maxISO = d.activeFormat.maxISO
            if maxISO > 0 {
                let planned = frames.first?.iso ?? 0
                frames = frames.map { (exposure: $0.exposure, iso: maxISO) }
                nightPlanNote += String(format: " \u{00B7} max ISO %.0f (planned %.0f)", maxISO, planned)
            }
        }
        let astroTotal = UserDefaults.standard.integer(forKey: "astro_total_seconds")
        if nightAstro, astroTotal > 0, CameraModel.astroTotalChoices.contains(astroTotal), let f0 = frames.first, f0.exposure > 0 {
            // Settings > Astro: Total time: the planned exposure per frame, as many frames as fit in the chosen time
            let count = max(2, Int((Double(astroTotal) / f0.exposure).rounded()))
            let planned = frames.count
            frames = Array(repeating: f0, count: count)
            nightPlanNote += String(format: " \u{00B7} total time %d s: %d frames (planned %d)", astroTotal, count, planned)
        }
        nightPlan = frames
        // what is requested for each frame (RCam 7.1's frame validity check), consumed by the shot's bridge call
        SRBridge.setLowLightRequestedExposures(frames.map { NSNumber(value: $0.exposure) },
                                               isos: frames.map { NSNumber(value: $0.iso) })
        CrashLog.breadcrumb(nightPlanNote)
        currentBurstTotal = frames.count
        capturesRequested = 0
        capturesProcessed = 0
        oisActiveFrames = 0
        captureKind = .burst
        let seconds = frames.reduce(0.0) { $0 + $1.exposure }
        let n = frames.count
        if nightAstro {
            // frames go to the streaming merge as they arrive (the bridge keeps the first 8, then merges each one)
            guard let dir = burstDir else {
                abortBurst("Astrophotography: no capture folder")
                return
            }
            let out = dir.appendingPathComponent("astro.dng")
            let jpg = dir.appendingPathComponent("astro_\(UUID().uuidString).jpg")
            let err = SRBridge.beginAstro(withPlannedFrames: n, prefixFrames: 8, toPath: out.path, jpegPath: jpg.path)
            if !err.isEmpty {
                abortBurst("Astrophotography: " + err)
                return
            }
            astroOutURL = out
            astroJPEGURL = jpg
            astroCapturing = true
            astroEnded = false
            astroCancelRequested = false
            astroStart = Date()
            astroExposure = frames.first?.exposure ?? 1.0
            let text = astroCountdownText(done: 0, total: n)
            DispatchQueue.main.async {
                self.astroActive = true
                self.astroCountdown = text
                self.statusText = self.nightPlanNote
            }
        }
        DispatchQueue.main.async {
            if !self.nightAstro {
                self.statusText = String(format: "Night Sight: hold still \u{00B7} %d frames, %.1f s", n, seconds)
            }
        }
        // focus and white balance stay where they are for the burst; each bracket entry carries its own exposure
        if let d = device, (try? d.lockForConfiguration()) != nil {
            if d.isFocusModeSupported(.locked) { d.focusMode = .locked }
            if d.isWhiteBalanceModeSupported(.locked) { d.whiteBalanceMode = .locked }
            d.unlockForConfiguration()
        }
        captureNextRaw(isZSL: false)
        ensureReadyBurstDir()
    }

    /// Processing queue: the Low Light chain on the captured frames (or on imported DNGs while the mode is on).
    func processLowLight() {
        let rawFrames = capturedRawFrames
        let usingImports = rawFrames.count < 2 && importedDNGs.count >= 2
        let dngPaths: [String] = usingImports ? importedDNGs.map { $0.path }.sorted() : capturedDNGs.map { $0.path }
        let capturedFiles = capturedDNGs
        let rawInputPaths = rawFrames.compactMap { $0["path"] as? String }
        let burstDir = self.burstDir
        let dir = burstDir ?? FileManager.default.temporaryDirectory
        let outURL = dir.appendingPathComponent("nightsight.dng")
        let jpgURL = dir.appendingPathComponent("nightsight_\(UUID().uuidString).jpg")
        // imports without a capture folder reuse this name in tmp: no debug file of an earlier shot may be picked up
        for suffix in ["_robustness.pgm", "_unresolved.dng"] {
            try? FileManager.default.removeItem(atPath: outURL.deletingPathExtension().path + suffix)
        }
        CrashLog.breadcrumb("processNightSight: " + (usingImports ? "import" : "capture")
                            + ", frames \(max(rawFrames.count, dngPaths.count)), format \(exportFormat)")
        DispatchQueue.main.async {
            self.isCapturing = false
            self.isProcessing = true
            self.statusText = "Night Sight: processing\u{2026}"
            self.progress = 0.15
        }
        lastPipelineError = ""
        let progressBlock: (String, Float) -> Void = { [weak self] _, frac in
            DispatchQueue.main.async { self?.progress = 0.15 + frac * 0.85 }
        }
        var preview: UIImage?
        // 48MP: GCam 7.1's SABRE merge on a 2x output grid (GCam 7.1 pipeline only; 8.4 / < 6 frames / astro: 12MP)
        let gridScale = outputResolutionMode == .super48mp ? 2 : 1
        let ok = SRBridge.processLowLightRawFrames(rawFrames, dngPaths: dngPaths, toPath: outURL.path,
                                                     jpegPath: jpgURL.path, gridScale: gridScale, progress: progressBlock,
                                                     previewImage: &preview)
        let note = SRBridge.lowLightLastNote()
        CrashLog.breadcrumb("Night Sight: " + note + "\n" + SRBridge.lowLightLastLog())
        capturedRawFrames.removeAll()
        capturedDNGs.removeAll()
        for u in capturedFiles { try? FileManager.default.removeItem(at: u) }
        for p in rawInputPaths { try? FileManager.default.removeItem(atPath: p) }
        if ok {
            let label = SRBridge.lowLightLastPipeline() == "v71"
                ? "GCam 7.1 Night Sight"
                : note.contains("< 6 frames")
                ? "GCam 8.4 Night Sight (< 6 frames: SABRE, GCam would use its HDR+ merge)"
                : "GCam 8.4 Night Sight"
            let extra = lowLightDebugOutputs(outURL)   // Save Robustness Mask / Save Raw Before Resolve
            saveToPhotos(url: outURL, robustnessMasks: extra.masks, extraDNGs: extra.dngs, preview: preview,
                         burstDir: burstDir, rcamJPEG: false, nightJPEG: jpgURL, nightNote: label)
        } else {
            removeBurstDir(burstDir)
            self.burstDir = nil
            finish(success: false, message: "Night Sight: " + (note.isEmpty ? "processing failed" : note))
        }
    }

    // MARK: - Astrophotography

    /// Camera queue: runs the viewfinder feed of RCam's Java side while Low Light + Astrophotography are on.
    func updateAstroTicker() {
        let want = lowLightMode && astroMode && isAppActive
        if want, astroTicker == nil {
            let t = DispatchSource.makeTimerSource(queue: sessionQueue)
            t.schedule(deadline: .now(), repeating: .milliseconds(33))
            t.setEventHandler { [weak self] in self?.astroViewfinderTick() }
            astroTicker = t
            t.resume()
        } else if !want, let t = astroTicker {
            t.cancel()
            astroTicker = nil
            SRBridge.astroResetDetectors()
            DispatchQueue.main.async { self.astroStatus = "" }
        }
    }

    /// One "viewfinder frame" (RCam evaluates every preview frame; the app has no frame callback, so a frame is taken
    /// every max(exposure, 33 ms), the preview's own cadence): the frame's gyro speed (CoreMotion, bias-corrected rate
    /// averaged over the frame; RCam computes it natively), the device's current exposure / ISO, the camera, the zoom.
    private func astroViewfinderTick() {
        guard let d = device, !pipelineBusy else { return }
        let now = CACurrentMediaTime()
        let exposure = CMTimeGetSeconds(d.exposureDuration)
        let frameTime = max(exposure.isFinite ? exposure : 0.033, 0.033)
        if now - astroLastFrame < frameTime { return }
        astroLastFrame = now
        // one bin over the frame: |mean angular velocity| (the rotation over the frame / its duration)
        guard let gyro = gyroTracker.meanAngularSpeed(window: frameTime, bin: 1_000_000) else { return }
        let front = activeCameraSelection == .front
        let zoom: Float = activeCameraSelection == .ultraWide ? 0.5 : Float(max(1, activeCropZoom))
        let r = SRBridge.astroViewfinderFrame(atTime: now, gyroRadPerSec: Float(gyro), exposureSeconds: exposure,
                                              iso: d.iso, front: front, zoom: zoom, lowLight: lowLightMode,
                                              astroAllowed: astroMode)
        let ready = (r["ready"] as? NSNumber)?.boolValue ?? false
        // Astrophotography is forced on (captureLowLight): no tripod / darkness gate, so no "keep steady" hint
        let text = !ready ? "Astro: import the GCam 8.4 library" : "Astro on"
        if text != lastAstroStatus {
            lastAstroStatus = text
            DispatchQueue.main.async { self.astroStatus = text }
        }
    }

    /// "Astrophotography · 37 / 192 frames · 2:35 left" (remaining = remaining frames x the measured time per frame,
    /// or x the exposure before the first frame).
    private func astroCountdownText(done: Int, total: Int) -> String {
        let elapsed = Date().timeIntervalSince(astroStart)
        let per = done > 0 ? elapsed / Double(done) : astroExposure
        let left = max(0, Int((Double(total - done) * per).rounded()))
        return String(format: "Astrophotography \u{00B7} %d / %d frames \u{00B7} %d:%02d left", done, total, left / 60, left % 60)
    }

    /// One astro frame (photo delegate queue): to a .raw16 file, handed to the streaming merge on the processing queue
    /// (the bridge deletes the file once merged); never kept in memory.
    func handleAstroPhoto(_ photo: AVCapturePhoto, error: Error?) {
        if error == nil, photo.isRawPhoto, let dir = burstDir {
            let url = dir.appendingPathComponent("astro_\(capturesProcessed).raw16")
            if let frame = autoreleasepool(invoking: { rawFrameDictionary(from: photo, writingTo: url) }) {
                processingQueue.async { _ = SRBridge.astroAddFrame(frame) }
            } else {
                try? FileManager.default.removeItem(at: url)
            }
        } else if let error = error {
            CrashLog.breadcrumb("Astrophotography frame \(capturesProcessed): \(error.localizedDescription)")
        }
        if photo.lensStabilizationStatus == .active { oisActiveFrames += 1 }
        capturesProcessed += 1
        let done = capturesProcessed, total = currentBurstTotal
        let text = astroCountdownText(done: done, total: total)
        DispatchQueue.main.async {
            self.astroCountdown = text
            self.captureFraction = Double(done) / Double(max(1, total))
            self.progress = Float(done) / Float(max(1, total)) * 0.15
        }
        if capturesProcessed >= currentBurstTotal ||
            (astroCancelRequested && capturesProcessed >= capturesRequested) {
            sessionQueue.async { self.endAstroCapture() }
        }
    }

    /// Settings-free Cancel (viewfinder button): no further brackets; the frames merged so far are finished and saved.
    func cancelAstro() {
        sessionQueue.async {
            guard self.astroCapturing else { return }
            self.astroCancelRequested = true
            if self.capturesProcessed >= self.capturesRequested { self.endAstroCapture() }
        }
    }

    /// Session queue, once: the capture is over (complete, cancelled or a capture error) -> finish on the processing
    /// queue, after every queued frame.
    private func endAstroCapture() {
        guard astroCapturing, !astroEnded else { return }
        astroEnded = true
        astroCapturing = false
        nightActive = false
        nightAstro = false
        let n = capturesProcessed, total = currentBurstTotal, ois = oisActiveFrames
        let summary = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
            ? "OIS active on \(ois)/\(n) frames"
            : "OIS during bracketed capture not supported on this camera"
        DispatchQueue.main.async {
            self.oisSummary = summary
            self.astroCountdown = n < total ? "Finishing \(n) of \(total) frames\u{2026}" : "Finishing\u{2026}"
        }
        unlockAfterBurst()
        captureKind = .none
        processingQueue.async { self.processAstroFinish(captured: n, planned: total) }
    }

    /// Processing queue: normalise / resolve / Low Light finishing with sky processing -> Photos.
    private func processAstroFinish(captured: Int, planned: Int) {
        let burstDir = self.burstDir
        DispatchQueue.main.async {
            self.isCapturing = false
            self.isProcessing = true
            self.statusText = "Astrophotography: finishing\u{2026}"
            self.progress = 0.85
        }
        lastPipelineError = ""
        let progressBlock: (String, Float) -> Void = { [weak self] _, frac in
            DispatchQueue.main.async { self?.progress = 0.85 + frac * 0.15 }
        }
        let merged = SRBridge.astroFramesMerged()
        var preview: UIImage?
        let ok = SRBridge.finishAstro(progress: progressBlock, previewImage: &preview)
        let note = SRBridge.lowLightLastNote()
        CrashLog.breadcrumb("Astrophotography: " + note + "\n" + SRBridge.lowLightLastLog())
        DispatchQueue.main.async { self.astroActive = false; self.astroCountdown = "" }
        if ok, let out = astroOutURL {
            let label = (SRBridge.lowLightLastPipeline() == "v71" ? "GCam 7.1" : "GCam 8.4")
                + " Astrophotography (\(merged) of \(planned) frames" + (captured < planned ? ", cancelled)" : ")")
            let extra = lowLightDebugOutputs(out)   // Save Robustness Mask / Save Raw Before Resolve
            saveToPhotos(url: out, robustnessMasks: extra.masks, extraDNGs: extra.dngs, preview: preview,
                         burstDir: burstDir, rcamJPEG: false, nightJPEG: astroJPEGURL, nightNote: label)
        } else {
            removeBurstDir(burstDir)
            self.burstDir = nil
            finish(success: false, message: "Astrophotography: " + (note.isEmpty ? "processing failed" : note))
        }
    }

    // MARK: - Debug: Camera Capability Probe

    /// Settings > Debug: Camera Capability Probe > Run Probe. Refused while a burst (or another probe) runs. Runs on
    /// the camera queue (the UI stays live), restores the session afterwards, writes
    /// Documents/CameraProbe/probe-<yyyyMMdd-HHmmss>.txt and reports "Saved probe-....txt" in probeStatus.
    func runCapabilityProbe() {
        guard !isBusy, !probeRunning else {
            probeStatus = "Busy: a burst or a probe is running; try again when it has finished"
            return
        }
        probeRunning = true
        isBusy = true
        probeStatus = "Probing\u{2026} (about a minute; the timing test takes 1 s exposures)"
        let motion = CameraProbe.MotionInfo(
            deviceMotionAvailable: gyroTracker.isDeviceMotionAvailable,
            deviceMotionActive: gyroTracker.isDeviceMotionActive,
            gyroAvailable: gyroTracker.isGyroAvailable,
            requestedIntervalSeconds: gyroTracker.requestedIntervalSeconds,
            measuredRateHz: gyroTracker.measuredRate()?.hz,
            bufferedSamples: gyroTracker.measuredRate()?.samples ?? 0,
            meanAngularSpeed: gyroTracker.meanAngularSpeed(window: 1.0))
        sessionQueue.async {
            if self.pipelineBusy {
                DispatchQueue.main.async {
                    self.probeRunning = false
                    self.isBusy = false
                    self.probeStatus = "Busy: a burst is still being processed"
                }
                return
            }
            self.pipelineBusy = true
            self.pauseZSLForProcessing()
            let probe = CameraProbe(session: self.session, photoOutput: self.photoOutput,
                                    currentInput: self.videoInput,
                                    rawFormat: self.cachedRawPixelFormat
                                        ?? self.photoOutput.availableRawPhotoPixelFormatTypes.first,
                                    configure: { s in
                                        self.applyRawCaptureLimits(to: s)
                                        self.applyShutterSoundSuppression(to: s)
                                    })
            let result = probe.run(motion: motion)
            // the camera as the app had it: its input (run() restores it), the RAW limits and modes
            self.configureRawCaptureLimits()
            self.refreshExposureRange()
            self.applyDefaultDeviceModes()
            self.pipelineBusy = false
            self.resumeZSLAfterProcessing()
            if self.isAppActive && !self.previewSuspended { self.startPreviewIfNeeded() }
            DispatchQueue.main.async {
                self.probeRunning = false
                self.isBusy = false
                self.probeStatus = result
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
    private var samples: [(t: Double, q: CMQuaternion, w: CMRotationRate)] = []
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
            self.samples.append((dm.timestamp, att, dm.rotationRate))
            if self.samples.count > self.maxSamples {
                self.samples.removeFirst(self.samples.count - self.maxSamples)
            }
            self.lock.unlock()
        }
    }

    func stop() { motion.stopDeviceMotionUpdates() }

    var isDeviceMotionAvailable: Bool { motion.isDeviceMotionAvailable }
    var isDeviceMotionActive: Bool { motion.isDeviceMotionActive }
    var isGyroAvailable: Bool { motion.isGyroAvailable }
    var requestedIntervalSeconds: Double { motion.deviceMotionUpdateInterval }

    /// Mean angular speed (rad/s) over the last `window` seconds from CMDeviceMotion.rotationRate (bias-corrected
    /// gyro). The rate vectors are first averaged in bins of `bin` samples (~50 ms at 200 Hz) so the gyro's white noise
    /// does not read as motion; the mean of the bins' magnitudes is returned. nil without samples (Low Light's tripod /
    /// motion input; RCam compares its gyro speed with 0.0025 rad/s).
    func meanAngularSpeed(window: Double = 0.5, bin: Int = 10) -> Double? {
        lock.lock(); defer { lock.unlock() }
        guard let last = samples.last else { return nil }
        var recent: [CMRotationRate] = []
        for s in samples.reversed() {
            if last.t - s.t > window { break }
            recent.append(s.w)
        }
        guard !recent.isEmpty else { return nil }
        let b = max(1, bin)
        var sum = 0.0
        var bins = 0
        var i = 0
        while i < recent.count {
            let j = min(recent.count, i + b)
            var x = 0.0, y = 0.0, z = 0.0
            for k in i..<j { x += recent[k].x; y += recent[k].y; z += recent[k].z }
            let n = Double(j - i)
            sum += ((x / n) * (x / n) + (y / n) * (y / n) + (z / n) * (z / n)).squareRoot()
            bins += 1
            i = j
        }
        return sum / Double(bins)
    }

    /// Measured update rate (Hz) over the buffered samples, and how many there are.
    func measuredRate() -> (hz: Double, samples: Int)? {
        lock.lock(); defer { lock.unlock() }
        guard samples.count >= 2, let a = samples.first, let b = samples.last, b.t > a.t else { return nil }
        return (Double(samples.count - 1) / (b.t - a.t), samples.count)
    }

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
