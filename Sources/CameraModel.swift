import AVFoundation
import Photos
import UIKit
import SwiftUI
import Combine
import ImageIO
import AudioToolbox
import CoreMotion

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
    var snr_auto_tune: Bool = false
    var alignment_tile_size: Int = 16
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
    /// Save Reference Frame: also save the reference frame alone through the same merge (<stem>_reference.dng,
    /// Config::rcam_save_reference) to Photos as its own asset. Not in Night mode / Astrophotography / HDR mode.
    var rcam_save_reference: Bool = false
    /// Newer Robustness (8.4): the per-frame weight is the 8.4 robustness (Config::rob84s_enabled, core/rob84s) on the
    /// same alignment; off = the 6.3 robustness as before. Default on. Not in Astrophotography (always 6.3).
    var rcam84_robustness: Bool = true
    /// 8.4 Merge (Config::rcam84_merge_enabled, with Newer Robustness): the merge itself is 8.4's (its structure tensor,
    /// kernel covariance, merge kernel and normalise; core/rob84s), bit-identical to the PC reference build; off = this
    /// app's merge kernels. Default on.
    var rcam84_merge: Bool = true
    /// Reject High-Frequency Artifacts (Config::rcam_hf_reject_enabled, both robustness versions): a pixel whose
    /// reference patch is almost all fine repeating detail (5x5 low-pass variance loss above the threshold, texture
    /// above the noise threshold) AND whose alignment is irregular there is rejected. Off by default.
    var rcam_hf_reject: Bool = false
    var rcam_hf_loss_threshold: Float = 0.75
    var rcam_hf_texture_snr: Float = 4.0
    /// Robustness (Config::rcam_rejection_enabled): off = every frame is merged at full weight everywhere (the 6.3 / 8.4
    /// masks are replaced by 1 before the merge reads them); same alignment and merge. Default on. Not in Astrophotography.
    var rcam_rejection: Bool = true
    /// CNN Robustness (Config::rob_cnn_enabled): a small learned network grades every comparison frame per pixel and its
    /// weight replaces the 6.3 / 8.4 robustness mask (core/rob_cnn); same alignment and merge. Default off. Ignored with
    /// Robustness off; not in Astrophotography.
    var rob_cnn: Bool = false
    /// Handheld MFSR Merge (Config::ssr_merge_enabled): the whole burst through core/ssr (handheld multi-frame
    /// super-resolution, 2026 revision, reproduced stage for stage) in place of this app's alignment, robustness and
    /// merge. Default off. Not in Astrophotography.
    var ssr_merge: Bool = false
    /// Handheld MFSR Grid Offset (Config::ssr_grid_offset_enabled): with Handheld MFSR Merge, each comparison frame is
    /// aligned on its own shifted tile grid so tile-border steps average out. Default off (= the merge as published).
    var ssr_grid_offset: Bool = false
    /// Handheld MFSR kernel overrides (tuning "ssr_k_detail" / "ssr_k_denoise"; off = the merge's own per-shot values, -1)
    var ssr_k_override: Bool = false
    var ssr_k_detail: Float = 0.29
    var ssr_k_denoise: Float = 3.6
    /// RCam 8.4 MFSR (Config::mfsr84_enabled): the whole burst through the RCam 8.4.167 MFM engine
    /// (core/rcam84/mfsr84_pipeline.h: its frame selection, alignment, robustness, merge and resolve) in place of this
    /// app's; always a 2x DNG (first 8 frames). Needs the imported RCam 8.4 library. Default off. Not in Astrophotography.
    var mfsr84: Bool = false
    /// Its 15 robustness values, in mfsr84RobNames order (tuning keys "mfsr84_rob_<name>"). A value equal to its default
    /// (RCam 8.4's own) is sent as -1, so untouched values keep the exact path.
    static let mfsr84RobNames = ["mult_rgb", "mult_green", "boost", "boost_var", "motion_factor", "unb_factor",
                                 "unb_scale", "unb_offset", "fvs_green", "fvs_rgb", "green_ratio", "dilate_bias",
                                 "dilate_div", "noise_mult", "wscale_mult"]
    static let mfsr84RobDefaults: [Float] = [0.07, 0.35, 6.0, 25.0, 0.0001, 0.0001, 0.2, 0.45, 0.211665, 0.0898866,
                                             3.0, 0.2, 2.0, 1.0, 1.0]
    var mfsr84_rob: [Float] = TuningParams.mfsr84RobDefaults
    /// Merge-kernel overrides (tuning "mfsr84_k_detail" / "mfsr84_k_denoise"; off = RCam's own per-shot value, -1)
    var mfsr84_k_detail_override: Bool = false
    var mfsr84_k_detail: Float = 0.25
    var mfsr84_k_denoise_override: Bool = false
    var mfsr84_k_denoise: Float = 3.0
    /// RCam's resolve after the merge (tuning "mfsr84_resolve", default on = the exact path). Off = the merge without
    /// the resolve: the merged colour everywhere, no demosaic blend where few frames merged.
    var mfsr84_resolve: Bool = true
    /// Save Reference Frame for RCam 8.4 MFSR (tuning "mfsr84_save_reference"): also <stem>_reference.dng, the base frame
    /// the engine selected, alone through the same engine and settings; its own Photos asset.
    var mfsr84_save_reference: Bool = false
    /// "Exact" status of RCam 8.4 MFSR: every value at its default and no kernel override.
    var mfsr84IsDefault: Bool {
        mfsr84_rob == TuningParams.mfsr84RobDefaults && !mfsr84_k_detail_override && !mfsr84_k_denoise_override
            && mfsr84_resolve
    }
    /// RCam 9.8 MFSR (Config::mfsr98_enabled): the whole burst through the RCam 9.8 MFM engine (core/rcam98/mfsr98_pipeline.h:
    /// own code, every tuning number built in, no library import) in place of this app's; always a 2x DNG (first 8 frames).
    /// Takes precedence over RCam 8.4 MFSR. Default off. Not in Astrophotography.
    var mfsr98: Bool = false
    /// Its resolve after the merge (tuning "mfsr98_resolve", default on = the exact path)
    var mfsr98_resolve: Bool = true
    /// Save Reference Frame for RCam 9.8 MFSR (tuning "mfsr98_save_reference"): also <stem>_reference.dng
    var mfsr98_save_reference: Bool = false
    /// Exact GPU model (tuning "mfsr98_exact", default off = the fast kernels: native GPU maths, same algorithm,
    /// values differ only in the last bits). On = bit-identical to the reference, slower.
    var mfsr98_exact: Bool = false
    /// Fix 9.8 Flow Lookup (tuning "mfsr98_lookup_fix", default on): each pixel reads the motion of the 9.8 tile whose
    /// window is centred on it (RCam 9.8 itself reads the tile 8 / 6..12 grey px up-left). Off = RCam 9.8 exactly.
    var mfsr98_lookup_fix: Bool = true
    /// Its 15 robustness values, in mfsr84RobNames order (tuning keys "mfsr98_rob_<name>"). A value equal to its default
    /// (the 9.8 reference's own) is sent as -1, so untouched values keep the exact path. 9.8 differs from 8.4 only in
    /// the unblocker scale (1.0, 8.4: 0.2).
    static let mfsr98RobDefaults: [Float] = [0.07, 0.35, 6.0, 25.0, 0.0001, 0.0001, 1.0, 0.45, 0.211665, 0.0898866,
                                             3.0, 0.2, 2.0, 1.0, 1.0]
    var mfsr98_rob: [Float] = TuningParams.mfsr98RobDefaults
    /// Merge-kernel overrides (tuning "mfsr98_k_detail" / "mfsr98_k_denoise"; off = the reference's per-shot value, -1)
    var mfsr98_k_detail_override: Bool = false
    var mfsr98_k_detail: Float = 0.33
    var mfsr98_k_denoise_override: Bool = false
    var mfsr98_k_denoise: Float = 4.2
    /// Every value at its default, no kernel override, resolve on.
    var mfsr98IsDefault: Bool {
        mfsr98_rob == TuningParams.mfsr98RobDefaults && !mfsr98_k_detail_override && !mfsr98_k_denoise_override
            && mfsr98_resolve
    }
    /// Forward-Backward Check (Config::align_fb_check_enabled, this app's own): each frame is also aligned the other way;
    /// a flow tile whose shift does not come back to its start within align_fb_tolerance raw px gets no shift. Default off.
    var align_fb_check: Bool = false
    /// Fix 8.4 Flow Lookup (Config::rcam84_lookup_fix, default on): the rejection and merge read each pixel's motion from
    /// the 8.4 tile whose window is centred on it (RCam 8.4 itself reads the tile 8 / 12 grey px up-left). Off = RCam 8.4
    /// exactly. Applies to the 8.4 alignment of the RCam robustness path and to RCam 8.4 MFSR.
    var rcam84_lookup_fix: Bool = true
    var align_fb_tolerance: Float = 1.0
    /// Biquadratic Sampling (Config::rcam_biquadratic_enabled): the 6.3 and 8.4 robustness samples the reference and the
    /// aligned frame with the 3 x 3 Dodgson biquadratic of |texel| instead of the 4 x 4 bicubic. Default off.
    var rcam_biquadratic: Bool = false
    /// Robustness Values (Config::rcam63_rob / rcam84_rob = hhsr::RobValues): the 6.3 and 8.4 rejection constants,
    /// in robValueNames order (tuning keys "rcam63_rob_<name>" / "rcam84_rob_<name>"). The defaults are RCam's own, so
    /// left there every mask stays bit-identical. Astrophotography always uses the defaults.
    static let robValueNames = ["cdm_rgb", "cdm_green", "noise_scale", "boost", "boost_var",
                                "motion_thresh", "unb_thresh", "unb_scale", "unb_offset", "dilate_div"]
    static let rob63Defaults: [Float] = [0.15, 1.5, 1.0, 6.0, 25.0, 1.0, 1.0, 0.2, 0.45, 3.0]
    static let rob84Defaults: [Float] = [0.07, 0.35, 1.0, 6.0, 25.0, 1.0, 1.0, 0.2, 0.45, 2.0]
    var rcam63_rob: [Float] = TuningParams.rob63Defaults
    var rcam84_rob: [Float] = TuningParams.rob84Defaults
    /// Bit-Exact Robustness (Config::rcam63_rob_exact, 6.3 and 8.4): the robustness runs the exact GPU model (the
    /// replica's ALU tables, bit-identical to the PC and the 8.4 replica) instead of the fast native kernels. Default on.
    var rcam_rob_exact: Bool = true
    /// Save Debug Data (Config::rob63s_dump_dir): each burst writes its flow textures, robustness masks and the merge's
    /// fetch hashes to Documents/debug/<time>/ (Files app) for the PC comparison. Off by default.
    var save_debug_data: Bool = false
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
    var align_match_14: Bool = true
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
    var flow_upsample_candidates: Bool = false
    var real_rgb_guide: Bool = false
    var guide_white_balance: Bool = false
    var guide_color_matrix: Bool = false
    /// -1 auto (follow sqrt guide), 0 none, 1 sqrt, 2 gamma, 3 srgb.
    var guide_curve: Int = 1   // Sqrt
    /// Per-pixel motion scale s (Wronski's per-pixel M): sample s bilinearly per
    /// pixel instead of one value per 16px tile, removing the tile-block R the
    /// paper never had. Off by default.
    /// Geometry-aware rejection: drop pixels where the per-tile translation is a
    /// poor model of local motion (flow-gradient × offset, weighted by |∇I|).
    /// Cleans rotation tile-ghosts by rejecting the worst pixels (they fall back
    /// to the reference); inert under one-direction motion. A hiding fix — it
    /// trades some burst samples for artifact-free output. Off by default.
    var motion_geom_reject_enabled: Bool = true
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
    var robustness_raw_resolution_enabled: Bool = true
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

    // HDR+ mode tone map (core/hdrplus finish). Separate from the hdr_* params
    // above, which drive the NORMAL pipeline's finish_hdr; these reach only the
    // HDR+ JPG. HDR+'s own CLI defaults (gain 1.1 / compression 3.8) are tuned
    // for deliberately UNDER-exposed bursts; this app captures at normal
    // exposure, so those defaults render too bright. Lowered here so the HDR JPG
    // is correctly exposed out of the box; the C++ Params still default to the
    // true HDR+ values so the ported twin stays faithful.
    var hdrplus_gain: Float = 0.69
    var hdrplus_compression: Float = 2.4

    // JPEG/preview rendering (core/render_isp.cpp). Defaults mirror the C++
    // exactly; they were tuned against real DNG/reference pairs, so changing one
    // here without changing the other silently splits the two.
    var jpeg_match_python14: Bool = false
    /// JPG output through the RCam 8.4.167 finishing (as the FuzeFrame MFM replica) instead of this app's finish.
    /// Needs the imported RCam 8.4 library; falls back to the app's finish (with a note) when it cannot run.
    var rcam84_finish: Bool = true
    /// With rcam84_finish: RCam 8.4's Low Light finishing (its own white balance + night exposure), the replica's default.
    var rcam84_lowlight: Bool = true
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
        case k_detail, k_denoise, k_stretch, k_shrink
        case snr_auto_tune, alignment_tile_size
        case global_prealignment_enabled, global_prealignment_choose_reference
        case global_prealignment_rotation_range_deg, global_prealignment_rotation_step_deg
        case global_prealignment_max_shift
        case robustness_enabled, robustness_save_mask
        case rcam_save_reference
        case rcam84_robustness, rcam84_merge
        case rcam_hf_reject, rcam_hf_loss_threshold, rcam_hf_texture_snr
        case rcam_rejection
        case rob_cnn
        case ssr_merge, ssr_grid_offset
        case ssr_k_override, ssr_k_detail, ssr_k_denoise
        case mfsr84, mfsr84_rob, mfsr84_k_detail_override, mfsr84_k_detail, mfsr84_k_denoise_override, mfsr84_k_denoise
        case mfsr84_resolve, mfsr84_save_reference
        case mfsr98, mfsr98_resolve, mfsr98_save_reference, mfsr98_exact, mfsr98_lookup_fix
        case mfsr98_rob, mfsr98_k_detail_override, mfsr98_k_detail, mfsr98_k_denoise_override, mfsr98_k_denoise
        case align_fb_check, align_fb_tolerance
        case rcam84_lookup_fix
        case rcam_biquadratic
        case rcam63_rob, rcam84_rob
        case rcam_rob_exact, save_debug_data
        case dng_codec, dng_store_unwhitened
        case merge_arch
        case align_match_14
        case guide_white_balance, guide_color_matrix, guide_curve
        case real_rgb_guide, flow_upsample_candidates
        case motion_geom_reject_enabled, motion_geom_reject_threshold
        case motion_geom_relative, motion_geom_noise_floor_mult, motion_geom_reject_threshold_relative
        case align_ambiguous_fallback_enabled
        case debug_noise_model_disabled, robustness_raw_resolution_enabled
        case kernel_selection_linear
        case use_neural_robustness
        case robustness_refine_nn_enabled, robustness_refine_max_reduction
        case robustness_refine_deadzone
        case hdr_black_percentile, hdr_vibrance
        case hdrplus_gain, hdrplus_compression
        case jpeg_match_python14
        case rcam84_finish, rcam84_lowlight = "rcam84_night_mode"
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
        snr_auto_tune = try c.decodeIfPresent(Bool.self, forKey: .snr_auto_tune) ?? snr_auto_tune
        alignment_tile_size = try c.decodeIfPresent(Int.self, forKey: .alignment_tile_size) ?? alignment_tile_size
        global_prealignment_enabled = try c.decodeIfPresent(Bool.self, forKey: .global_prealignment_enabled) ?? global_prealignment_enabled
        global_prealignment_choose_reference = try c.decodeIfPresent(Bool.self, forKey: .global_prealignment_choose_reference) ?? global_prealignment_choose_reference
        global_prealignment_rotation_range_deg = try c.decodeIfPresent(Float.self, forKey: .global_prealignment_rotation_range_deg) ?? global_prealignment_rotation_range_deg
        global_prealignment_rotation_step_deg = try c.decodeIfPresent(Float.self, forKey: .global_prealignment_rotation_step_deg) ?? global_prealignment_rotation_step_deg
        global_prealignment_max_shift = try c.decodeIfPresent(Int.self, forKey: .global_prealignment_max_shift) ?? global_prealignment_max_shift
        robustness_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_enabled) ?? robustness_enabled
        robustness_save_mask = try c.decodeIfPresent(Bool.self, forKey: .robustness_save_mask) ?? robustness_save_mask
        rcam_save_reference = try c.decodeIfPresent(Bool.self, forKey: .rcam_save_reference) ?? rcam_save_reference
        rcam84_robustness = try c.decodeIfPresent(Bool.self, forKey: .rcam84_robustness) ?? rcam84_robustness
        rcam84_merge = try c.decodeIfPresent(Bool.self, forKey: .rcam84_merge) ?? rcam84_merge
        rcam_hf_reject = try c.decodeIfPresent(Bool.self, forKey: .rcam_hf_reject) ?? rcam_hf_reject
        rcam_hf_loss_threshold = try c.decodeIfPresent(Float.self, forKey: .rcam_hf_loss_threshold) ?? rcam_hf_loss_threshold
        rcam_hf_texture_snr = try c.decodeIfPresent(Float.self, forKey: .rcam_hf_texture_snr) ?? rcam_hf_texture_snr
        rcam_rejection = try c.decodeIfPresent(Bool.self, forKey: .rcam_rejection) ?? rcam_rejection
        rob_cnn = try c.decodeIfPresent(Bool.self, forKey: .rob_cnn) ?? rob_cnn
        ssr_merge = try c.decodeIfPresent(Bool.self, forKey: .ssr_merge) ?? ssr_merge
        ssr_grid_offset = try c.decodeIfPresent(Bool.self, forKey: .ssr_grid_offset) ?? ssr_grid_offset
        ssr_k_override = try c.decodeIfPresent(Bool.self, forKey: .ssr_k_override) ?? ssr_k_override
        ssr_k_detail = try c.decodeIfPresent(Float.self, forKey: .ssr_k_detail) ?? ssr_k_detail
        ssr_k_denoise = try c.decodeIfPresent(Float.self, forKey: .ssr_k_denoise) ?? ssr_k_denoise
        mfsr84 = try c.decodeIfPresent(Bool.self, forKey: .mfsr84) ?? mfsr84
        if let v = try c.decodeIfPresent([Float].self, forKey: .mfsr84_rob), v.count == TuningParams.mfsr84RobNames.count {
            mfsr84_rob = v
        }
        mfsr84_k_detail_override = try c.decodeIfPresent(Bool.self, forKey: .mfsr84_k_detail_override) ?? mfsr84_k_detail_override
        mfsr84_k_detail = try c.decodeIfPresent(Float.self, forKey: .mfsr84_k_detail) ?? mfsr84_k_detail
        mfsr84_k_denoise_override = try c.decodeIfPresent(Bool.self, forKey: .mfsr84_k_denoise_override) ?? mfsr84_k_denoise_override
        mfsr84_k_denoise = try c.decodeIfPresent(Float.self, forKey: .mfsr84_k_denoise) ?? mfsr84_k_denoise
        mfsr84_resolve = try c.decodeIfPresent(Bool.self, forKey: .mfsr84_resolve) ?? mfsr84_resolve
        mfsr84_save_reference = try c.decodeIfPresent(Bool.self, forKey: .mfsr84_save_reference) ?? mfsr84_save_reference
        mfsr98 = try c.decodeIfPresent(Bool.self, forKey: .mfsr98) ?? mfsr98
        mfsr98_resolve = try c.decodeIfPresent(Bool.self, forKey: .mfsr98_resolve) ?? mfsr98_resolve
        mfsr98_save_reference = try c.decodeIfPresent(Bool.self, forKey: .mfsr98_save_reference) ?? mfsr98_save_reference
        mfsr98_exact = try c.decodeIfPresent(Bool.self, forKey: .mfsr98_exact) ?? mfsr98_exact
        mfsr98_lookup_fix = try c.decodeIfPresent(Bool.self, forKey: .mfsr98_lookup_fix) ?? mfsr98_lookup_fix
        if let v = try c.decodeIfPresent([Float].self, forKey: .mfsr98_rob), v.count == TuningParams.mfsr98RobDefaults.count {
            mfsr98_rob = v
        }
        mfsr98_k_detail_override = try c.decodeIfPresent(Bool.self, forKey: .mfsr98_k_detail_override) ?? mfsr98_k_detail_override
        mfsr98_k_detail = try c.decodeIfPresent(Float.self, forKey: .mfsr98_k_detail) ?? mfsr98_k_detail
        mfsr98_k_denoise_override = try c.decodeIfPresent(Bool.self, forKey: .mfsr98_k_denoise_override) ?? mfsr98_k_denoise_override
        mfsr98_k_denoise = try c.decodeIfPresent(Float.self, forKey: .mfsr98_k_denoise) ?? mfsr98_k_denoise
        align_fb_check = try c.decodeIfPresent(Bool.self, forKey: .align_fb_check) ?? align_fb_check
        rcam84_lookup_fix = try c.decodeIfPresent(Bool.self, forKey: .rcam84_lookup_fix) ?? rcam84_lookup_fix
        align_fb_tolerance = try c.decodeIfPresent(Float.self, forKey: .align_fb_tolerance) ?? align_fb_tolerance
        rcam_biquadratic = try c.decodeIfPresent(Bool.self, forKey: .rcam_biquadratic) ?? rcam_biquadratic
        if let v = try c.decodeIfPresent([Float].self, forKey: .rcam63_rob), v.count == TuningParams.robValueNames.count {
            rcam63_rob = v
        }
        if let v = try c.decodeIfPresent([Float].self, forKey: .rcam84_rob), v.count == TuningParams.robValueNames.count {
            rcam84_rob = v
        }
        rcam_rob_exact = try c.decodeIfPresent(Bool.self, forKey: .rcam_rob_exact) ?? rcam_rob_exact
        save_debug_data = try c.decodeIfPresent(Bool.self, forKey: .save_debug_data) ?? save_debug_data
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
        rcam84_finish = try c.decodeIfPresent(Bool.self, forKey: .rcam84_finish) ?? rcam84_finish
        rcam84_lowlight = try c.decodeIfPresent(Bool.self, forKey: .rcam84_lowlight) ?? rcam84_lowlight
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
        flow_upsample_candidates = try c.decodeIfPresent(Bool.self, forKey: .flow_upsample_candidates) ?? flow_upsample_candidates
        real_rgb_guide = try c.decodeIfPresent(Bool.self, forKey: .real_rgb_guide) ?? real_rgb_guide
        guide_white_balance = try c.decodeIfPresent(Bool.self, forKey: .guide_white_balance) ?? guide_white_balance
        guide_color_matrix = try c.decodeIfPresent(Bool.self, forKey: .guide_color_matrix) ?? guide_color_matrix
        guide_curve = try c.decodeIfPresent(Int.self, forKey: .guide_curve) ?? guide_curve
        motion_geom_reject_enabled = try c.decodeIfPresent(Bool.self, forKey: .motion_geom_reject_enabled) ?? motion_geom_reject_enabled
        motion_geom_reject_threshold = try c.decodeIfPresent(Float.self, forKey: .motion_geom_reject_threshold) ?? motion_geom_reject_threshold
        motion_geom_relative = try c.decodeIfPresent(Bool.self, forKey: .motion_geom_relative) ?? motion_geom_relative
        motion_geom_noise_floor_mult = try c.decodeIfPresent(Float.self, forKey: .motion_geom_noise_floor_mult) ?? motion_geom_noise_floor_mult
        motion_geom_reject_threshold_relative = try c.decodeIfPresent(Float.self, forKey: .motion_geom_reject_threshold_relative) ?? motion_geom_reject_threshold_relative
        align_ambiguous_fallback_enabled = try c.decodeIfPresent(Bool.self, forKey: .align_ambiguous_fallback_enabled) ?? align_ambiguous_fallback_enabled
        debug_noise_model_disabled = try c.decodeIfPresent(Bool.self, forKey: .debug_noise_model_disabled) ?? debug_noise_model_disabled
        kernel_selection_linear = try c.decodeIfPresent(Bool.self, forKey: .kernel_selection_linear) ?? kernel_selection_linear
        robustness_raw_resolution_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_raw_resolution_enabled) ?? robustness_raw_resolution_enabled
        use_neural_robustness = try c.decodeIfPresent(Bool.self, forKey: .use_neural_robustness) ?? use_neural_robustness
        robustness_refine_nn_enabled = try c.decodeIfPresent(Bool.self, forKey: .robustness_refine_nn_enabled) ?? robustness_refine_nn_enabled
        robustness_refine_max_reduction = try c.decodeIfPresent(Float.self, forKey: .robustness_refine_max_reduction) ?? robustness_refine_max_reduction
        robustness_refine_deadzone = try c.decodeIfPresent(Float.self, forKey: .robustness_refine_deadzone) ?? robustness_refine_deadzone
        hdr_black_percentile = try c.decodeIfPresent(Float.self, forKey: .hdr_black_percentile) ?? hdr_black_percentile
        hdr_vibrance = try c.decodeIfPresent(Float.self, forKey: .hdr_vibrance) ?? hdr_vibrance
        hdrplus_gain = try c.decodeIfPresent(Float.self, forKey: .hdrplus_gain) ?? hdrplus_gain
        hdrplus_compression = try c.decodeIfPresent(Float.self, forKey: .hdrplus_compression) ?? hdrplus_compression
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
    @Published var shutterSoundEnabled: Bool = UserDefaults.standard.bool(forKey: "ShutterSoundOn") {
        didSet { UserDefaults.standard.set(shutterSoundEnabled, forKey: "ShutterSoundOn") }
    }

    /// Self-timer delay in seconds before the burst fires. 0 = off. Chosen in
    /// Settings; the capture screen only arms/disarms it. Persisted like the
    /// other capture-UI flags above.
    @Published var selfTimerSeconds: Int = {
        // object(forKey:) distinguishes "never set" from an explicit 0.
        guard UserDefaults.standard.object(forKey: "SelfTimerSeconds") != nil else { return 0 }
        return max(0, UserDefaults.standard.integer(forKey: "SelfTimerSeconds"))
    }() {
        didSet { UserDefaults.standard.set(selfTimerSeconds, forKey: "SelfTimerSeconds") }
    }
    /// Live countdown shown over the viewfinder while a self-timer capture is
    /// pending. 0 = no countdown in flight. Transient (not persisted).
    @Published var countdownRemaining: Int = 0
    /// Draw the rule-of-thirds grid over the viewfinder. Persisted; default off.
    @Published var gridEnabled: Bool = UserDefaults.standard.bool(forKey: "ViewfinderGrid") {
        didSet { UserDefaults.standard.set(gridEnabled, forKey: "ViewfinderGrid") }
    }
    /// HDR mode: route capture through the HDR+ pipeline (align + merge +
    /// exposure-fusion finish) instead of the super-resolution path. Disables
    /// the 12MP/48MP choice (always native 12MP). DNG = merged linear Bayer,
    /// JPG = HDR+ tone-mapped render. Persisted; default off.
    @Published var hdrMode: Bool = UserDefaults.standard.bool(forKey: "HDRMode") {
        didSet {
            UserDefaults.standard.set(hdrMode, forKey: "HDRMode")
            // Leaving HDR+ drops the longer-stack allowance back to the SR cap.
            if frameCount > effectiveMaxFrameCount { frameCount = effectiveMaxFrameCount }
        }
    }

    // MARK: Astrophotography

    /// Astrophotography mode: the shutter starts a long tripod capture (long exposures for `astroTotalSeconds`)
    /// merged with the burst algorithm while it runs; a second tap stops it early and saves what was captured.
    /// Persisted; default off.
    @Published var astroEnabled: Bool = UserDefaults.standard.bool(forKey: "AstroMode") {
        didSet {
            UserDefaults.standard.set(astroEnabled, forKey: "AstroMode")
            if astroEnabled && nightEnabled { nightEnabled = false }
        }
    }
    /// Total capture time of an astro shot, in seconds (Settings). Persisted; default 1 minute.
    @Published var astroTotalSeconds: Int = {
        let v = UserDefaults.standard.integer(forKey: "AstroTotalSeconds")
        return CameraModel.astroTotalChoices.contains(v) ? v : 60
    }() {
        didSet { UserDefaults.standard.set(astroTotalSeconds, forKey: "AstroTotalSeconds") }
    }
    static let astroTotalChoices = [15, 30, 60, 120, 180, 240]
    /// Alignment tile size of Night mode and Astrophotography shots (Settings > Night mode > Alignment Tile, key
    /// "NightAlignTile", default 64): forced on RCam 6.3's aligner (tuning "rcam63_align_tile"); 0 = RCam's SNR rule.
    @Published var nightAlignTile: Int = {
        let v = UserDefaults.standard.object(forKey: "NightAlignTile") as? Int ?? 64
        return [0, 16, 32, 64].contains(v) ? v : 64
    }() {
        didSet { UserDefaults.standard.set(nightAlignTile, forKey: "NightAlignTile") }
    }
    /// makeTuningDict() plus the Night mode / Astrophotography alignment tile.
    private func nightTuningDict() -> [String: NSNumber] {
        var t = makeTuningDict()
        t["rcam63_align_tile"] = NSNumber(value: nightAlignTile)
        return t
    }
    /// Astrophotography: every frame at the camera's longest shutter (capped at the total time) and its highest ISO,
    /// instead of the metered exposure (Settings > Astrophotography, key "AstroMaxAll"). Default off.
    @Published var astroMaxAll: Bool = UserDefaults.standard.bool(forKey: "AstroMaxAll") {
        didSet { UserDefaults.standard.set(astroMaxAll, forKey: "AstroMaxAll") }
    }
    /// Optical image stabilization during astro shots (Settings). Persisted; default ON.
    @Published var astroOIS: Bool = UserDefaults.standard.object(forKey: "AstroOIS") as? Bool ?? true {
        didSet { UserDefaults.standard.set(astroOIS, forKey: "AstroOIS") }
    }
    /// Upper bound on the frames one astro shot asks the merge for (short exposures in bright scenes).
    static let astroMaxFrames = 600
    /// True from the astro shutter press until the capture ends: the shutter shows the progress ring and the X.
    @Published var astroActive = false
    /// Capture progress of the running astro shot (0...1) and the time left in whole seconds.
    @Published var astroProgress: Double = 0
    @Published var astroRemaining: Int = 0
    @Published var astroFramesTaken = 0
    private var astroTicker: Timer?
    private var astroStartDate: Date?
    private var astroTotal: Double = 0
    // Session-queue state of the running astro capture.
    /// True while the astro capture takes frames. captureKind stays .astro until the shot is finished (finish /
    /// resumeZSLAfterProcessing), so a frame landing after a forced end is still routed to handleAstroPhoto.
    private var astroRunning = false
    private var astroStopRequested = false
    private var astroDeadline = Date.distantPast
    private var astroExposure: Double = 0
    private var astroISO: Float = 0
    /// Lens stabilization requested for this shot's frames (taken as RAW brackets, see astroScheduleNext).
    private var astroOISOn = false
    /// Frames in the request being exposed (a bracket can hold several) and frames the camera reported OIS active for.
    private var astroInFlight = 1
    private var astroOISActive = 0
    /// True once the shot's exposure is set and the first frame has been requested (begin in streamCaptureBegin).
    /// Nothing is requested before: frames at the preview exposure must not enter the shot.
    private var astroStarted = false
    /// Frames (or requests) the camera returned with an error / without usable RAW; the shot fails after 3.
    private var astroBadFrames = 0
    /// Why the capture failed (shown instead of a bare "stopped before 2 frames"); guarded by astroCond.
    private var astroFailReason = ""
    /// uniqueIDs of this shot's capture requests (guarded by astroIDLock). The photo callbacks route by request:
    /// a zero-shutter-lag frame that was in flight when the shutter was pressed, or a frame of an earlier shot,
    /// is not one of these and is ignored, so it can neither become a shot frame nor start a second request chain.
    private let astroIDLock = NSLock()
    private var astroRequestIDs = Set<Int64>()
    private var astroRequested = 0
    private var astroPlanned = 0
    private var astroCaptureFailed = false
    // Handed between the capture callbacks and the merge's frame provider (guarded by astroCond).
    private let astroCond = NSCondition()
    private var astroFrames: [Int: [String: Any]] = [:]
    private var astroDelivered = 0
    private var astroAsked = 0
    private var astroEnded = false

    // MARK: Night mode

    /// Night mode: the shutter takes a night shot planned like RCam's Low Light (core/night/night_plan.h:
    /// its planner picks the frame count, the exposure time and the ISO from the camera's metering and the gyro),
    /// the frames merged at 1x with the burst algorithm as they arrive (the astro capture machinery). Persisted;
    /// default off. Night mode and Astrophotography exclude each other.
    @Published var nightEnabled: Bool = UserDefaults.standard.bool(forKey: "NightMode") {
        didSet {
            UserDefaults.standard.set(nightEnabled, forKey: "NightMode")
            if nightEnabled && astroEnabled { astroEnabled = false }
            updateNightMotion()
        }
    }
    /// Optical image stabilization during Night mode shots (Settings). Persisted; default ON.
    @Published var nightOIS: Bool = UserDefaults.standard.object(forKey: "NightOIS") as? Bool ?? true {
        didSet { UserDefaults.standard.set(nightOIS, forKey: "NightOIS") }
    }
    /// True from the Night mode shutter press until the capture ends: the viewfinder shows the progress ring
    /// (astroProgress) and "Hold still".
    @Published var nightActive = false
    /// The running stream capture is a Night mode shot (set before the capture starts, read by its callbacks).
    private var streamIsNight = false
    /// Capture crop of the running stream's RAW frames (rawFrameDictionary centerCrop): 2 for a Night mode shot in 2x
    /// mode (each frame keeps its centre 3 MP), else 1. Set under astroCond by streamCaptureBegin.
    private var astroFrameCrop = 1
    // Main-thread state of the Night mode progress ring.
    private var nightPlannedUI = 0
    private var nightFrameSecondsUI: Double = 0.3
    private var nightLastFrameDate: Date?
    // Gyro (device motion, bias-corrected): the planner's motion input = mean angular speed over the last 0.5 s.
    private let nightMotion = CMMotionManager()
    private let nightMotionQueue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        q.name = "night.motion"
        return q
    }()
    private let nightMotionLock = NSLock()
    private var nightGyroSamples: [(t: TimeInterval, w: Double)] = []

    @Published var zslBufferReady = 0
    @Published var tuningParams: TuningParams = {
        // Bump when app defaults change so existing installs pick up the new preset once.
        let defaultsVersion = 13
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
            let clamped = min(effectiveMaxFrameCount, max(Self.minFrameCount, frameCount))
            if frameCount != clamped {
                frameCount = clamped
                return
            }
            UserDefaults.standard.set(clamped, forKey: Self.frameCountDefaultsKey)
            sessionQueue.async { self.activeFrameCount = clamped }
        }
    }

    /// Upper bound on the burst length for the current mode: HDR+ allows a longer
    /// stack (15) than the super-resolution path (10).
    var effectiveMaxFrameCount: Int { hdrMode ? Self.maxFrameCountHDR : Self.maxFrameCount }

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
    // HDR+ runs at native 12MP with its own frame-residency pipeline, so it can
    // take a longer stack than the super-resolution path's memory budget allows.
    static let maxFrameCountHDR = 15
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

    private func rawFrameDictionary(from photo: AVCapturePhoto, writingTo url: URL? = nil,
                                    centerCrop: Int = 1) -> [String: Any]? {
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

        // 2x mode (the 2x lens button, centerCrop 2): only the sensor's centre (width / 2) x (height / 2) is kept -- a
        // 3 MP Bayer frame out of the 12 MP readout -- before the frame is saved, so the burst on disk and the burst the
        // merge receives are 3 MP. The same box the merge's input crop takes (SRBridge DecodeRawFrameDictionary): extents
        // and origin even, so the CFA phase, and the "cfa" entry below, are unchanged.
        let crop = max(1, centerCrop)
        var outW = width, outH = height, outRowBytes = bytesPerRow
        let data: Data
        if crop > 1 {
            let z = Float(crop)
            let ch = Int(Float(height) / z + 1e-4) & ~1
            let cw = Int(Float(width) / z + 1e-4) & ~1
            guard ch > 0, cw > 0 else { return nil }
            let y0 = ((height - ch) / 2) & ~1
            let x0 = ((width - cw) / 2) & ~1
            let px = MemoryLayout<UInt16>.stride
            let rowBytes = cw * px
            var cropped = Data(count: rowBytes * ch)
            cropped.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                guard let d = dst.baseAddress else { return }
                for y in 0..<ch {
                    memcpy(d + y * rowBytes, baseAddress + (y0 + y) * bytesPerRow + x0 * px, rowBytes)
                }
            }
            data = cropped
            outW = cw
            outH = ch
            outRowBytes = rowBytes
        } else {
            data = Data(bytes: baseAddress, count: bytesPerRow * height)
        }
        var frame: [String: Any] = [
            "width": NSNumber(value: outW),
            "height": NSNumber(value: outH),
            "bytesPerRow": NSNumber(value: outRowBytes),
            "pixelFormat": NSNumber(value: format),
            "cfa": cfa,
            "metadata": metadata as NSDictionary,
            "captureCrop": NSNumber(value: crop)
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
        updateNightMotion()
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
    /// Session-queue copy of cropZoom, so capture never reads published state
    /// from the wrong thread.
    private var activeCropZoom: CGFloat = 1
    private var currentBurstTotal = CameraModel.persistedFrameCount()
    private var capturesRequested = 0
    private var capturesProcessed = 0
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

    private enum CaptureKind { case none, burst, zsl, astro }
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
            // Leaving the app during an astro / Night mode shot ends the capture; what was taken is merged and saved.
            if !active && self.astroRunning {
                AstroCrashLog.note("app left the foreground: capture stopped")
                self.astroStopRequested = true
                self.sessionQueue.asyncAfter(deadline: .now() + self.astroStopWait) {
                    if self.astroRunning { self.astroEndCapture() }
                }
            }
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
    /// above, these deliberately do not carry a prior session's choice): HDR mode
    /// off, 48MP super-resolution output in DNG, and 8-frame bursts. The user can
    /// still switch any of them during the session; the next launch starts here again.
    func ensureCaptureDefaultsOnLaunch() {
        hdrMode = false               // before frameCount: leaving HDR clamps the frame count
        outputResolutionMode = .super48mp
        exportFormat = .dng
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
        // 2x mode: the wide camera at exactly 2x (the 2x lens button, or the zoom slider resting on 2x). A device whose
        // telephoto is the 2x lens selects that lens instead, so its frames are not cropped.
        let twoX = cameraSelection != .front && lensFor(zoomFactor) == .wide && abs(zoomFactor - 2) < 0.02
        rawCaptureCropLock.lock()
        rawCaptureCropValue = twoX ? 2 : 1
        rawCaptureCropLock.unlock()
    }

    /// The burst capture crop of the RAW frames as they arrive (photo delegate threads): 2 in 2x mode (each 12 MP frame
    /// keeps its centre 3 MP, rawFrameDictionary), else 1. Written on the main thread by publishCropZoom.
    private let rawCaptureCropLock = NSLock()
    private var rawCaptureCropValue = 1
    private func rawCaptureCrop() -> Int {
        rawCaptureCropLock.lock()
        defer { rawCaptureCropLock.unlock() }
        return rawCaptureCropValue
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

    /// True while a self-timer countdown is running (burst not yet fired).
    var isCountingDown: Bool { countdownRemaining > 0 }

    private var countdownTimer: Timer?

    /// Arm the self-timer: count `selfTimerSeconds` down at 1 Hz, then call
    /// `onFire` on the main thread. With the timer off (0s) it fires at once, so
    /// callers always go through here. The caller owns the actual capture and
    /// its free-tier bookkeeping; this only handles the delay + countdown UI.
    func startSelfTimer(onFire: @escaping () -> Void) {
        cancelSelfTimer()
        let secs = selfTimerSeconds
        guard secs > 0 else { onFire(); return }
        countdownRemaining = secs
        countdownTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] t in
            guard let self = self else { t.invalidate(); return }
            self.countdownRemaining -= 1
            if self.countdownRemaining <= 0 {
                t.invalidate()
                self.countdownTimer = nil
                self.countdownRemaining = 0
                onFire()
            }
        }
    }

    /// Stop a pending self-timer without firing (e.g. a second shutter tap).
    func cancelSelfTimer() {
        countdownTimer?.invalidate()
        countdownTimer = nil
        countdownRemaining = 0
    }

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
            self.burstInputMode = .undecided
            self.currentBurstTotal = self.activeFrameCount
            self.capturesRequested = 0
            self.capturesProcessed = 0
            self.captureKind = .burst
            self.zslCapturing = false

            self.lockForBurst {
                self.captureNextRaw(isZSL: false)
                self.ensureReadyBurstDir()
            }
        }
    }

    // MARK: - Astrophotography

    /// "m:ss" of the time left in the running astro shot.
    var astroRemainingText: String {
        let r = max(0, astroRemaining)
        return String(format: "%d:%02d", r / 60, r % 60)
    }

    /// Starts an astro shot: frames at one locked long exposure for `astroTotalSeconds`, each handed to the merge
    /// (the burst algorithm, SRBridge.processRawFrameStream) as soon as it is captured, so memory and disk stay flat
    /// however long the shot is. `stopAstro` ends it early; the frames taken so far are merged and saved.
    func captureAstro() {
        guard !isBusy else { return }
        flushPendingLensSwitch()
        playShutterSound()
        let total = Double(max(1, astroTotalSeconds))
        isBusy = true
        isCapturing = true
        isProcessing = false
        progress = 0
        streamIsNight = false
        astroActive = true
        astroProgress = 0
        astroRemaining = Int(total)
        astroFramesTaken = 0
        astroTotal = total
        astroStartDate = nil
        statusText = ""
        UIApplication.shared.isIdleTimerDisabled = true
        // A manual shutter / ISO is the user's own per-frame exposure; on auto the frames are planned from metering.
        let manualShutter: Double? = shutterIsAuto ? nil : durationFromSlider(shutterSlider)
        let manualISO: Float? = isoIsAuto ? nil : isoValue
        let tuning = nightTuningDict()
        let saveMask = tuningParams.robustness_save_mask
        let ois = astroOIS
        let maxAll = astroMaxAll
        AstroCrashLog.beginSession("Astrophotography", details: [
            "Total time: \(Int(total)) s",
            "Longest shutter + max ISO: " + (maxAll ? "on" : "off"),
            "Shutter: " + (manualShutter.map { String(format: "manual %.4f s", $0) } ?? "auto"),
            "ISO: " + (manualISO.map { String(format: "manual %.0f", $0) } ?? "auto"),
            "OIS: " + (ois ? "on" : "off"),
        ].joined(separator: "\n"))

        sessionQueue.async(qos: .userInteractive) {
            self.pipelineBusy = true
            self.pauseZSLForProcessing()
            // From here on a photo that is not one of the shot's requests (the zero-shutter-lag frame still in
            // flight) is ignored instead of entering the burst path (see didFinishProcessingPhoto).
            self.captureKind = .astro
            if self.cachedRawPixelFormat == nil {
                self.cachedRawPixelFormat = self.photoOutput.availableRawPhotoPixelFormatTypes.first
            }
            guard self.cachedRawPixelFormat != nil, let d = self.device else {
                self.astroAbortBeforeStart("RAW capture not supported on this camera")
                return
            }
            self.ensureReadyBurstDir()
            guard let dir = self.readyBurstDir else {
                self.astroAbortBeforeStart("Could not create capture folder")
                return
            }
            self.burstDir = dir
            self.readyBurstDir = nil
            self.capturedRawFrames.removeAll()
            self.capturedDNGs.removeAll()

            // Per-frame exposure: the metered total exposure (shutter x ISO) at the lowest ISO, as long as the
            // device allows; what the device cannot take in shutter goes into the ISO. One exposure for the shot.
            let minS = max(CMTimeGetSeconds(d.activeFormat.minExposureDuration), 1e-6)
            let maxS = max(CMTimeGetSeconds(d.activeFormat.maxExposureDuration), minS)
            let minISO = Double(d.activeFormat.minISO)
            let maxISO = Double(d.activeFormat.maxISO)
            // The current exposure; an invalid CMTime (NaN) would end in Int(NaN), a crash.
            let expNow = CMTimeGetSeconds(d.exposureDuration)
            let isoNow = Double(d.iso)
            let tet = (expNow.isFinite && expNow > 0 ? max(expNow, minS) : 1.0 / 30.0)
                * (isoNow.isFinite && isoNow > 0 ? max(isoNow, minISO) : minISO)
            var e = manualShutter ?? (tet / max(minISO, 1))
            e = min(maxS, max(minS, min(e, total)))
            var iso = Float(min(maxISO, max(minISO, manualISO.map { Double($0) } ?? (tet / e))))
            if maxAll {
                // Longest shutter + max ISO (Settings): the device's longest exposure (within the total time) at its
                // highest ISO, whatever the metering or the manual shutter / ISO.
                e = min(maxS, max(minS, total))
                iso = Float(maxISO)
            }
            let planned = min(Self.astroMaxFrames, max(2, Int((total / e).rounded(.up)) + 1))
            self.streamCaptureBegin(device: d, dir: dir, exposure: e, iso: iso, planned: planned,
                                    timeLimit: total, ois: ois, tuning: tuning, saveMask: saveMask)
        }
    }

    /// sessionQueue: the start shared by astro and Night mode shots. Locks focus, white balance and the exposure
    /// (`exposure` s at `iso`), then requests `planned` frames one after the other (ending early once `timeLimit`
    /// seconds have passed, when given) while the merge (runAstroMerge) takes them as they arrive.
    /// Both modes merge at 1x (native RAW resolution), whatever the 12MP / 48MP selection or a crop zoom: the
    /// extra frames of a long / night exposure buy noise, not resolution.
    /// `ois`: optical image stabilization for the frames (when the camera supports it in bracketed captures).
    private func streamCaptureBegin(device d: AVCaptureDevice, dir: URL, exposure e: Double, iso: Float, planned: Int,
                                    timeLimit: Double?, ois: Bool, tuning: [String: NSNumber], saveMask: Bool,
                                    frameCrop: Int = 1, mergeScale: Float = 1) {
        astroCond.lock()
        astroFrameCrop = max(1, frameCrop)
        astroFrames.removeAll()
        astroDelivered = 0
        astroAsked = 0
        astroEnded = false
        astroCond.unlock()
        astroStopRequested = false
        astroCaptureFailed = false
        astroRequested = 0
        astroPlanned = planned
        astroExposure = e
        astroISO = iso
        astroOISOn = ois && photoOutput.isLensStabilizationDuringBracketedCaptureSupported
            && photoOutput.maxBracketedCapturePhotoCount >= 1
        astroInFlight = 1
        astroOISActive = 0
        astroStarted = false
        astroBadFrames = 0
        astroDeadline = .distantFuture   // set for real in begin(); never a previous shot's deadline
        astroCond.lock()
        astroFailReason = ""
        astroCond.unlock()
        astroIDLock.lock()
        astroRequestIDs.removeAll()
        astroIDLock.unlock()
        if ois && !astroOISOn { NSLog("OIS: lens stabilization in bracketed captures not supported on this camera") }
        AstroCrashLog.note(String(format: "shot planned: %d frames of %.4f s at ISO %.0f, time limit %@, OIS %@ (bracket max %d)",
                                  planned, e, iso, timeLimit.map { String(format: "%.0f s", $0) } ?? "none",
                                  astroOISOn ? "on" : (ois ? "requested, not supported" : "off"),
                                  photoOutput.maxBracketedCapturePhotoCount))
        captureKind = .astro
        astroRunning = true

        // Frames cropped at capture (Night mode in 2x mode) already carry frameCrop of the zoom; the merge crops the rest.
        let cropZoom = max(1, Float(max(1, activeCropZoom)) / Float(max(1, frameCrop)))
        // 1x (native resolution) except a Night mode shot in 2x mode with 48MP selected (captureNight): the 2x grid.
        let scale: Float = mergeScale > 1.5 ? 2.0 : 1.0
        let outURL = dir.appendingPathComponent(scale > 1.5 ? "handheld_sr_x2.dng" : "handheld_sr_x1.dng")

        // One-shot: the exposure callback and its fallback both land here (sessionQueue).
        var started = false
        let begin: () -> Void = {
            if started { return }
            started = true
            let now = Date()
            self.astroDeadline = timeLimit.map { now.addingTimeInterval($0) } ?? .distantFuture
            self.astroStarted = true
            AstroCrashLog.note("exposure set, capture started")
            DispatchQueue.main.async { self.astroStartTicker(at: now) }
            self.processingQueue.async {
                self.runAstroMerge(planned: planned, outURL: outURL, scale: scale, cropZoom: cropZoom,
                                   tuning: tuning, saveMask: saveMask, burstDir: dir)
            }
            self.astroScheduleNext()
        }
        guard (try? d.lockForConfiguration()) != nil else {
            begin()
            return
        }
        if d.isFocusModeSupported(.locked) { d.focusMode = .locked }
        if d.isWhiteBalanceModeSupported(.locked) { d.whiteBalanceMode = .locked }
        if d.isExposureModeSupported(.custom) {
            d.setExposureModeCustom(duration: clampedExposure(e, d), iso: clampedISO(iso, d)) { [weak self] _ in
                self?.sessionQueue.async { begin() }
            }
            // Same reason as lockForBurst: never start in the middle of the exposure change.
            sessionQueue.asyncAfter(deadline: .now() + 2.0 + 2.0 * e) { begin() }
        } else {
            if d.isExposureModeSupported(.locked) { d.exposureMode = .locked }
            sessionQueue.async { begin() }
        }
        d.unlockForConfiguration()
    }

    // MARK: - Night mode

    /// Starts a Night mode shot: the camera's metering (its auto exposure's exposure x ISO and target offset) and
    /// the gyro go to the Low Light planner (SRBridge.planNightShot), which returns the frame count and the
    /// per-frame exposure / ISO; the frames are captured at that locked exposure and merged at 1x as they arrive.
    /// The viewfinder shows the progress ring and "Hold still" until the last frame is in.
    func captureNight() {
        guard !isBusy else { return }
        flushPendingLensSwitch()
        playShutterSound()
        isBusy = true
        isCapturing = true
        isProcessing = false
        progress = 0
        streamIsNight = true
        nightActive = true
        astroProgress = 0
        astroFramesTaken = 0
        astroStartDate = nil
        nightLastFrameDate = nil
        statusText = ""
        UIApplication.shared.isIdleTimerDisabled = true
        let tuning = nightTuningDict()
        let saveMask = tuningParams.robustness_save_mask
        let gyro = nightGyroSpeed()
        let ois = nightOIS
        // 2x mode (the 2x lens button): the frames are cropped to the centre 3 MP as they arrive, like a 2x burst. With
        // 48MP selected, and only in 2x mode, the 3 MP burst is merged onto the 2x grid (12 MP picture); otherwise Night
        // mode merges at 1x.
        let nightCrop = rawCaptureCrop()
        let nightScale: Float = (nightCrop == 2 && outputResolutionMode == .super48mp) ? 2.0 : 1.0
        AstroCrashLog.beginSession("Night mode", details: [
            "OIS: " + (ois ? "on" : "off"),
            nightCrop == 2 ? String(format: "2x mode: 3 MP frames, merged at %.0fx", nightScale) : "1x",
            "Gyro (mean over 0.5 s): " + String(format: "%.4f", gyro) + " rad/s",
        ].joined(separator: "\n"))

        sessionQueue.async(qos: .userInteractive) {
            self.pipelineBusy = true
            self.pauseZSLForProcessing()
            // From here on a photo that is not one of the shot's requests (the zero-shutter-lag frame still in
            // flight) is ignored instead of entering the burst path (see didFinishProcessingPhoto).
            self.captureKind = .astro
            if self.cachedRawPixelFormat == nil {
                self.cachedRawPixelFormat = self.photoOutput.availableRawPhotoPixelFormatTypes.first
            }
            guard self.cachedRawPixelFormat != nil, let d = self.device else {
                self.astroAbortBeforeStart("RAW capture not supported on this camera")
                return
            }
            // Metering: what the auto exposure is doing right now (before the exposure is locked for the shot).
            let fov = Double(d.activeFormat.videoFieldOfView) * .pi / 180.0
            let focalPx = fov > 0.01 && fov < 3.1 ? 2016.0 / tan(fov / 2.0) : 0.0
            let input: [String: NSNumber] = [
                "exposure_s": NSNumber(value: CMTimeGetSeconds(d.exposureDuration)),
                "iso": NSNumber(value: d.iso),
                "target_offset_ev": NSNumber(value: d.exposureTargetOffset),
                "min_exposure_s": NSNumber(value: CMTimeGetSeconds(d.activeFormat.minExposureDuration)),
                "max_exposure_s": NSNumber(value: CMTimeGetSeconds(d.activeFormat.maxExposureDuration)),
                "min_iso": NSNumber(value: d.activeFormat.minISO),
                "max_iso": NSNumber(value: d.activeFormat.maxISO),
                "focal_px": NSNumber(value: focalPx),
                "gyro_rad_s": NSNumber(value: gyro),
            ]
            var why: NSString?
            guard let plan = SRBridge.planNightShot(input, why: &why),
                  let n = (plan["frames"] as? NSNumber)?.intValue, n >= 1,
                  let e = (plan["exposure_s"] as? NSNumber)?.doubleValue, e > 0,
                  let iso = (plan["iso"] as? NSNumber)?.floatValue, iso > 0 else {
                self.astroAbortBeforeStart("Night mode: " + ((why as String?) ?? "no plan"))
                return
            }
            if let note = plan["note"] as? String {
                NSLog("%@", note)
                AstroCrashLog.note(note)
            }
            self.ensureReadyBurstDir()
            guard let dir = self.readyBurstDir else {
                self.astroAbortBeforeStart("Could not create capture folder")
                return
            }
            self.burstDir = dir
            self.readyBurstDir = nil
            self.capturedRawFrames.removeAll()
            self.capturedDNGs.removeAll()
            // The merge needs 2 frames; the planner asks for at least 6.
            let planned = max(2, n)
            DispatchQueue.main.async {
                self.nightPlannedUI = planned
                self.nightFrameSecondsUI = max(0.05, e + 0.1)
            }
            self.streamCaptureBegin(device: d, dir: dir, exposure: e, iso: iso, planned: planned,
                                    timeLimit: nil, ois: ois, tuning: tuning, saveMask: saveMask,
                                    frameCrop: nightCrop, mergeScale: nightScale)
        }
    }

    /// Starts / stops the gyro with the Night mode toggle.
    private func updateNightMotion() {
        if nightEnabled {
            guard nightMotion.isDeviceMotionAvailable, !nightMotion.isDeviceMotionActive else { return }
            nightMotion.deviceMotionUpdateInterval = 1.0 / 50.0
            nightMotion.startDeviceMotionUpdates(to: nightMotionQueue) { [weak self] m, _ in
                guard let self, let m else { return }
                let r = m.rotationRate
                let w = (r.x * r.x + r.y * r.y + r.z * r.z).squareRoot()
                self.nightMotionLock.lock()
                self.nightGyroSamples.append((t: m.timestamp, w: w))
                let cutoff = m.timestamp - 0.5
                if let k = self.nightGyroSamples.firstIndex(where: { $0.t >= cutoff }), k > 0 {
                    self.nightGyroSamples.removeFirst(k)
                }
                self.nightMotionLock.unlock()
            }
        } else {
            if nightMotion.isDeviceMotionActive { nightMotion.stopDeviceMotionUpdates() }
            nightMotionLock.lock()
            nightGyroSamples.removeAll()
            nightMotionLock.unlock()
        }
    }

    /// Mean angular speed (rad/s) over the last 0.5 s; -1 when the gyro has no recent samples (the planner then
    /// uses its schedule without motion information).
    private func nightGyroSpeed() -> Float {
        nightMotionLock.lock()
        defer { nightMotionLock.unlock() }
        guard let last = nightGyroSamples.last,
              ProcessInfo.processInfo.systemUptime - last.t < 0.5 else { return -1 }
        let sum = nightGyroSamples.reduce(0.0) { $0 + $1.w }
        return Float(sum / Double(nightGyroSamples.count))
    }

    /// Second shutter tap during an astro shot: no new frames; the one being exposed finishes, then everything
    /// captured so far is merged and saved.
    func stopAstro() {
        guard astroActive || nightActive else { return }
        sessionQueue.async {
            guard self.astroRunning else { return }
            self.astroStopRequested = true
            // Normally the frame in flight ends the capture (didFinishCaptureFor); this covers a lost callback.
            let wait = self.astroStopWait
            self.sessionQueue.asyncAfter(deadline: .now() + wait) {
                if self.astroRunning && self.astroStopRequested { self.astroEndCapture() }
            }
        }
    }

    /// sessionQueue: request the next frame, or end the capture.
    private func astroScheduleNext() {
        guard astroRunning, astroStarted else { return }
        // A frame started in the last half exposure would run past the chosen time.
        let timeUp = astroRequested >= 2 &&
            Date().addingTimeInterval(astroExposure * 0.5) >= astroDeadline
        if astroStopRequested || astroCaptureFailed || astroRequested >= astroPlanned || timeUp {
            astroEndCapture()
            return
        }
        astroCond.lock()
        let backlog = astroDelivered - 1 - astroAsked
        astroCond.unlock()
        if backlog > 4 {
            // The merge is behind (short exposures in a bright scene): wait for it rather than piling up frames.
            sessionQueue.asyncAfter(deadline: .now() + 0.1) { self.astroScheduleNext() }
            return
        }
        guard let rawFormat = cachedRawPixelFormat else {
            astroCaptureFailed = true
            astroEndCapture()
            return
        }
        if astroOISOn {
            // OIS: iOS turns lens stabilization on explicitly only for a BRACKETED capture, so the frames are taken
            // as RAW brackets, every element at exactly the shot's locked exposure and ISO, with
            // isLensStabilizationEnabled. Several frames per bracket (up to maxBracketedCapturePhotoCount, the
            // planned count and the time left) keep the gaps between frames short; each photo still arrives through
            // didFinishProcessingPhoto and the next request starts from didFinishCaptureFor.
            var n = max(1, min(photoOutput.maxBracketedCapturePhotoCount, astroPlanned - astroRequested))
            let left = astroDeadline.timeIntervalSinceNow
            if left < 1e6 { n = max(1, min(n, Int(((left + 0.5 * astroExposure) / max(astroExposure, 1e-3)).rounded(.down)))) }
            let dur = device.map { clampedExposure(astroExposure, $0) }
                ?? CMTimeMakeWithSeconds(astroExposure, preferredTimescale: 1_000_000_000)
            let isoB = device.map { clampedISO(astroISO, $0) } ?? astroISO
            let items: [AVCaptureBracketedStillImageSettings] = (0..<n).map { _ in
                AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                    exposureDuration: dur, iso: isoB)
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
            if let why = astroSubmit(bracket) {
                // The camera refused the bracket (an exception, caught in the bridge): no OIS for the rest of the
                // shot, single frames instead.
                NSLog("OIS bracket refused (%@); single frames without OIS", why)
                astroOISOn = false
            } else {
                astroRequested += n
                astroInFlight = n
                return
            }
        }
        let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFormat)
        settings.flashMode = .off
        settings.photoQualityPrioritization = .speed
        settings.isAutoStillImageStabilizationEnabled = false
        applyRawCaptureLimits(to: settings)
        applyShutterSoundSuppression(to: settings)
        if let why = astroSubmit(settings) {
            astroFail("the camera refused the capture request (\(why))")
            astroCaptureFailed = true
            astroEndCapture()
            return
        }
        astroRequested += 1
        astroInFlight = 1
    }

    /// sessionQueue: submits one capture request of this shot; nil when accepted, else the reason. The request's
    /// uniqueID is registered first, so its photos route to the shot (see astroRequestIDs).
    private func astroSubmit(_ settings: AVCapturePhotoSettings) -> String? {
        astroIDLock.lock()
        astroRequestIDs.insert(settings.uniqueID)
        astroIDLock.unlock()
        let frames = (settings as? AVCapturePhotoBracketSettings)?.bracketedSettings.count ?? 1
        let kind = frames > 1 ? " frames (OIS bracket)" : " frame"
        AstroCrashLog.note("request \(settings.uniqueID): \(frames)" + kind)
        if let why = SRBridge.capturePhotoCatchingException(photoOutput, settings: settings, delegate: self) {
            astroIDLock.lock()
            astroRequestIDs.remove(settings.uniqueID)
            astroIDLock.unlock()
            AstroCrashLog.note("request refused: \(why)")
            return why
        }
        return nil
    }

    private func isAstroRequest(_ id: Int64) -> Bool {
        astroIDLock.lock()
        defer { astroIDLock.unlock() }
        return astroRequestIDs.contains(id)
    }

    /// Removes a finished request (didFinishCaptureFor); true if it was one of this shot's.
    private func takeAstroRequest(_ id: Int64) -> Bool {
        astroIDLock.lock()
        defer { astroIDLock.unlock() }
        return astroRequestIDs.remove(id) != nil
    }

    /// Records the first failure reason of the shot (any thread).
    private func astroFail(_ reason: String) {
        astroCond.lock()
        if astroFailReason.isEmpty { astroFailReason = reason }
        astroCond.unlock()
        NSLog("Astro/Night capture: %@", reason)
        AstroCrashLog.note("problem: \(reason)")
    }

    /// sessionQueue: a frame came back unusable. One bad frame is skipped; the shot ends after 3.
    private func astroBadFrame(_ reason: String) {
        astroBadFrames += 1
        astroFail(reason)
        if astroBadFrames >= 3 { astroCaptureFailed = true }
    }

    /// The exposure time as a CMTime inside the active format's range (rounding must never step outside it:
    /// AVFoundation raises an exception for an out-of-range exposure).
    private func clampedExposure(_ seconds: Double, _ d: AVCaptureDevice) -> CMTime {
        let lo = d.activeFormat.minExposureDuration, hi = d.activeFormat.maxExposureDuration
        let s = seconds.isFinite && seconds > 0 ? seconds : CMTimeGetSeconds(lo)
        let t = CMTimeMakeWithSeconds(s, preferredTimescale: 1_000_000_000)
        return CMTimeMinimum(CMTimeMaximum(t, lo), hi)
    }

    private func clampedISO(_ iso: Float, _ d: AVCaptureDevice) -> Float {
        let lo = d.activeFormat.minISO, hi = d.activeFormat.maxISO
        return iso.isFinite ? min(hi, max(lo, iso)) : lo
    }

    /// How long a forced end waits for the request being exposed (all of its frames) before giving up on it.
    private var astroStopWait: Double { astroExposure * Double(max(1, astroInFlight)) + 3.0 }

    /// sessionQueue: the capture is over (time up, stopped, or a capture error). The merge gets every frame
    /// delivered so far and nil for the rest.
    private func astroEndCapture() {
        guard astroRunning else { return }
        astroRunning = false
        astroCond.lock()
        let taken = astroDelivered
        astroCond.unlock()
        if astroOISOn { NSLog("OIS active on %d/%d frames", astroOISActive, taken) }
        let endFlags = (astroStopRequested ? ", stopped" : "") + (astroCaptureFailed ? ", failed" : "")
        AstroCrashLog.note("capture ended: \(taken) frames" + endFlags)
        // UI first, so anything the merge thread posts after seeing astroEnded comes later on the main queue.
        DispatchQueue.main.async {
            self.astroStopTicker()
            self.astroActive = false
            self.nightActive = false
            self.isCapturing = false
            self.isProcessing = true
            self.statusText = taken >= 2 ? "Merging \(taken) frames…" : ""
            UIApplication.shared.isIdleTimerDisabled = false
        }
        astroCond.lock()
        astroEnded = true
        astroCond.broadcast()
        astroCond.unlock()
        unlockAfterBurst()
    }

    private func astroAbortBeforeStart(_ message: String) {
        AstroCrashLog.endSession("not started: \(message)")
        resumeZSLAfterProcessing()
        DispatchQueue.main.async {
            self.astroStopTicker()
            self.astroActive = false
            self.nightActive = false
            self.isBusy = false
            self.isCapturing = false
            self.isProcessing = false
            self.statusText = message
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    /// Photo callback for an astro frame: written to disk and handed to the merge.
    private func handleAstroPhoto(_ photo: AVCapturePhoto, error: Error?) {
        if let error {
            let why = "camera error: \(error.localizedDescription)"
            sessionQueue.async { self.astroBadFrame(why) }
            return
        }
        guard photo.isRawPhoto, let dir = burstDir else {
            sessionQueue.async { self.astroBadFrame("the camera delivered a frame without RAW data") }
            return
        }
        astroCond.lock()
        let idx = astroDelivered
        let ended = astroEnded
        let crop = astroFrameCrop
        astroCond.unlock()
        if photo.lensStabilizationStatus == .active { sessionQueue.async { self.astroOISActive += 1 } }
        if ended { return }   // a frame after a forced end: the merge has already been told there are no more
        let url = dir.appendingPathComponent("astro_\(idx).raw16")
        let frame = autoreleasepool { rawFrameDictionary(from: photo, writingTo: url, centerCrop: crop) }
        guard let frame else {
            try? FileManager.default.removeItem(at: url)
            sessionQueue.async { self.astroBadFrame("a RAW frame could not be read or saved") }
            return
        }
        astroCond.lock()
        if astroEnded {
            astroCond.unlock()
            try? FileManager.default.removeItem(at: url)
            return
        }
        astroFrames[idx] = frame
        astroDelivered = idx + 1
        astroCond.broadcast()
        astroCond.unlock()
        let oisNote = photo.lensStabilizationStatus == .active ? " (OIS active)" : ""
        AstroCrashLog.note("frame \(idx) captured" + oisNote)
        DispatchQueue.main.async {
            self.astroFramesTaken = idx + 1
            self.nightLastFrameDate = Date()
        }
    }

    /// The merge's frame provider (worker threads): blocks until frame `idx` is captured; nil once the capture
    /// ended without it.
    private func astroWaitFrame(_ idx: Int) -> [String: Any]? {
        astroCond.lock()
        defer { astroCond.unlock() }
        if idx > astroAsked { astroAsked = idx }
        while astroFrames[idx] == nil && !astroEnded { astroCond.wait() }
        // The merge reads frames in order with one frame of prefetch, so everything before idx - 1 is done with
        // (frame 0, the reference, stays until the end).
        for k in Array(astroFrames.keys) where k > 0 && k < idx - 1 {
            if let p = astroFrames[k]?["path"] as? String { try? FileManager.default.removeItem(atPath: p) }
            astroFrames[k] = nil
        }
        return astroFrames[idx]
    }

    /// processingQueue: the merge of one astro shot, running from the first frame to the end of the capture.
    private func runAstroMerge(planned: Int, outURL: URL, scale: Float, cropZoom: Float,
                               tuning: [String: NSNumber], saveMask: Bool, burstDir: URL) {
        lastPipelineError = ""
        var preview: UIImage?
        let stageLock = NSLock()
        var lastStage = ""
        let progressBlock: (String, Float) -> Void = { [weak self] stage, frac in
            stageLock.lock()
            let changed = stage != lastStage
            if changed { lastStage = stage }
            stageLock.unlock()
            if changed { AstroCrashLog.note("merge: \(stage)") }
            DispatchQueue.main.async {
                guard let self else { return }
                self.progress = 0.15 + frac * 0.85
                if stage.hasPrefix("Error") { self.lastPipelineError = stage }
            }
        }
        AstroCrashLog.note("merge started (\(planned) frames planned)")
        let ok = SRBridge.processRawFrameStream(
            planned,
            provider: { [weak self] idx in self?.astroWaitFrame(idx) },
            toPath: outURL.path,
            scale: scale,
            cropZoom: cropZoom,
            tuningParams: tuning,
            progress: progressBlock,
            previewImage: &preview
        )
        // A merge that failed early returns while the camera is still capturing: stop it and wait for the end.
        sessionQueue.async {
            if self.astroRunning {
                self.astroStopRequested = true
                let wait = self.astroStopWait
                self.sessionQueue.asyncAfter(deadline: .now() + wait) {
                    if self.astroRunning { self.astroEndCapture() }
                }
            }
        }
        astroCond.lock()
        while !astroEnded { astroCond.wait() }
        let taken = astroDelivered
        for f in astroFrames.values {
            if let p = f["path"] as? String { try? FileManager.default.removeItem(atPath: p) }
        }
        astroFrames.removeAll()
        astroCond.unlock()
        let mergeResult = ok ? "ok" : "failure"
        AstroCrashLog.note("merge returned \(mergeResult) with \(taken) frames captured; saving")

        if ok && taken >= 2 {
            let mask = URL(fileURLWithPath: outURL.deletingPathExtension().path + "_robustness.pgm")
            let masks = saveMask && FileManager.default.fileExists(atPath: mask.path) ? [mask] : []
            saveToPhotos(url: outURL, robustnessMasks: masks, preview: preview, burstDir: burstDir)
        } else {
            removeBurstDir(burstDir)
            self.burstDir = nil
            let mode = streamIsNight ? "Night mode" : "Astrophotography"
            astroCond.lock()
            let reason = astroFailReason
            astroCond.unlock()
            let message: String
            if taken < 2 {
                message = "\(mode): only \(taken) frame\(taken == 1 ? "" : "s") captured"
                    + (reason.isEmpty ? (lastPipelineError.isEmpty ? "" : " (\(lastPipelineError))") : " (\(reason))")
            } else {
                message = lastPipelineError.isEmpty ? "\(mode) merge failed" : lastPipelineError
            }
            finish(success: false, message: message)
        }
    }

    private func astroStartTicker(at start: Date) {
        guard astroActive || nightActive else { return }
        astroStartDate = start
        astroTicker?.invalidate()
        astroTicker = Timer.scheduledTimer(withTimeInterval: nightActive ? 0.1 : 0.25, repeats: true) { [weak self] _ in
            self?.astroTick()
        }
        astroTick()
    }

    private func astroTick() {
        if nightActive {
            // Night mode: the frames captured plus the running frame's share (at most 90% of it), never backwards.
            guard let s = astroStartDate else { return }
            let n = Double(max(1, nightPlannedUI))
            let since = Date().timeIntervalSince(nightLastFrameDate ?? s)
            let partial = min(0.9, max(0, since / max(0.05, nightFrameSecondsUI)))
            astroProgress = max(astroProgress, min(1, (Double(astroFramesTaken) + partial) / n))
            return
        }
        guard let s = astroStartDate, astroTotal > 0 else { return }
        let elapsed = Date().timeIntervalSince(s)
        astroProgress = min(1, max(0, elapsed / astroTotal))
        astroRemaining = max(0, Int((astroTotal - elapsed).rounded(.up)))
    }

    private func astroStopTicker() {
        astroTicker?.invalidate()
        astroTicker = nil
        astroStartDate = nil
    }

    private func abortBurst(_ message: String) {
        sessionQueue.async {
            let dir = self.burstDir
            self.burstDir = nil
            self.capturesRequested = self.currentBurstTotal
            self.capturesProcessed = self.currentBurstTotal
            self.capturedRawFrames.removeAll(keepingCapacity: true)
            self.capturedDNGs.removeAll(keepingCapacity: true)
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
        if !isZSL { capturesRequested += 1 }
        let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFormat)
        settings.flashMode = .off
        settings.photoQualityPrioritization = .speed
        // RAW must stay unprocessed — forcing SIS on Bayer RAW aborts capturePhoto.
        settings.isAutoStillImageStabilizationEnabled = false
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
        importedDNGs = Array(dngs.prefix(effectiveMaxFrameCount))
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

    /// The tuning dictionary every merge sends to the bridge (bursts and astrophotography).
    private func makeTuningDict() -> [String: NSNumber] {
        var d: [String: NSNumber] = [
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
            "snr_auto_tune": NSNumber(value: tuningParams.snr_auto_tune),
            "alignment_tile_size": NSNumber(value: tuningParams.alignment_tile_size),
            "global_prealignment_enabled": NSNumber(value: tuningParams.global_prealignment_enabled),
            "global_prealignment_choose_reference": NSNumber(value: tuningParams.global_prealignment_choose_reference),
            "global_prealignment_rotation_range_deg": NSNumber(value: tuningParams.global_prealignment_rotation_range_deg),
            "global_prealignment_rotation_step_deg": NSNumber(value: tuningParams.global_prealignment_rotation_step_deg),
            "global_prealignment_max_shift": NSNumber(value: tuningParams.global_prealignment_max_shift),
            "robustness_enabled": NSNumber(value: tuningParams.robustness_enabled),
            "robustness_save_mask": NSNumber(value: tuningParams.robustness_save_mask),
            "rcam_save_reference": NSNumber(value: tuningParams.rcam_save_reference),
            "rcam84_robustness": NSNumber(value: tuningParams.rcam84_robustness),
            "rcam84_merge": NSNumber(value: tuningParams.rcam84_merge),
            "rcam_hf_reject": NSNumber(value: tuningParams.rcam_hf_reject),
            "rcam_hf_loss_threshold": NSNumber(value: tuningParams.rcam_hf_loss_threshold),
            "rcam_hf_texture_snr": NSNumber(value: tuningParams.rcam_hf_texture_snr),
            "rcam_rejection": NSNumber(value: tuningParams.rcam_rejection),
            "rob_cnn": NSNumber(value: tuningParams.rob_cnn),
            "ssr_merge": NSNumber(value: tuningParams.ssr_merge),
            "ssr_grid_offset": NSNumber(value: tuningParams.ssr_grid_offset),
            "mfsr84": NSNumber(value: tuningParams.mfsr84),
            "mfsr98": NSNumber(value: tuningParams.mfsr98),
            "align_fb_check": NSNumber(value: tuningParams.align_fb_check),
            "rcam84_lookup_fix": NSNumber(value: tuningParams.rcam84_lookup_fix),
            "align_fb_tolerance": NSNumber(value: tuningParams.align_fb_tolerance),
            "rcam_biquadratic": NSNumber(value: tuningParams.rcam_biquadratic),
            "rcam_rob_exact": NSNumber(value: tuningParams.rcam_rob_exact),
            "save_debug_data": NSNumber(value: tuningParams.save_debug_data),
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
            "flow_upsample_candidates": NSNumber(value: tuningParams.flow_upsample_candidates),
            "real_rgb_guide": NSNumber(value: tuningParams.real_rgb_guide),
            "guide_white_balance": NSNumber(value: tuningParams.guide_white_balance),
            "guide_color_matrix": NSNumber(value: tuningParams.guide_color_matrix),
            "guide_curve": NSNumber(value: tuningParams.guide_curve),
            "motion_geom_reject_enabled": NSNumber(value: tuningParams.motion_geom_reject_enabled),
            "motion_geom_reject_threshold": NSNumber(value: tuningParams.motion_geom_reject_threshold),
            "motion_geom_relative": NSNumber(value: tuningParams.motion_geom_relative),
            "motion_geom_noise_floor_mult": NSNumber(value: tuningParams.motion_geom_noise_floor_mult),
            "motion_geom_reject_threshold_relative": NSNumber(value: tuningParams.motion_geom_reject_threshold_relative),
            "align_ambiguous_fallback_enabled": NSNumber(value: tuningParams.align_ambiguous_fallback_enabled),
            "debug_noise_model_disabled": NSNumber(value: tuningParams.debug_noise_model_disabled),
            "kernel_selection_linear": NSNumber(value: tuningParams.kernel_selection_linear),
            "robustness_raw_resolution_enabled": NSNumber(value: tuningParams.robustness_raw_resolution_enabled),
            "use_neural_robustness": NSNumber(value: tuningParams.use_neural_robustness),
            "robustness_refine_nn_enabled": NSNumber(value: tuningParams.robustness_refine_nn_enabled),
            "robustness_refine_max_reduction": NSNumber(value: tuningParams.robustness_refine_max_reduction),
            "robustness_refine_deadzone": NSNumber(value: tuningParams.robustness_refine_deadzone),
            "hdr_black_percentile": NSNumber(value: tuningParams.hdr_black_percentile),
            "hdr_vibrance": NSNumber(value: tuningParams.hdr_vibrance),
            "hdrplus_gain": NSNumber(value: tuningParams.hdrplus_gain),
            "hdrplus_compression": NSNumber(value: tuningParams.hdrplus_compression),
            "hdr_mode": NSNumber(value: hdrMode),
            "rcam84_finish_jpeg": NSNumber(value: false),   // RCam 8.4 finishing removed from Settings: JPG uses the app's finish
            "rcam84_night_mode": NSNumber(value: tuningParams.rcam84_lowlight),
        ]
        // Robustness Values: one key per value (hhsr::RobValues order)
        for (i, n) in TuningParams.robValueNames.enumerated() {
            if i < tuningParams.rcam63_rob.count { d["rcam63_rob_" + n] = NSNumber(value: tuningParams.rcam63_rob[i]) }
            if i < tuningParams.rcam84_rob.count { d["rcam84_rob_" + n] = NSNumber(value: tuningParams.rcam84_rob[i]) }
        }
        // RCam 8.4 MFSR: -1 = RCam's own value (the exact path) for every value left at its default / not overridden
        let mr = tuningParams.mfsr84_rob
        for (i, n) in TuningParams.mfsr84RobNames.enumerated() where i < mr.count {
            d["mfsr84_rob_" + n] = NSNumber(value: mr[i] == TuningParams.mfsr84RobDefaults[i] ? Float(-1) : mr[i])
        }
        d["mfsr84_k_detail"] = NSNumber(value: tuningParams.mfsr84_k_detail_override ? tuningParams.mfsr84_k_detail : Float(-1))
        d["mfsr84_k_denoise"] = NSNumber(value: tuningParams.mfsr84_k_denoise_override ? tuningParams.mfsr84_k_denoise : Float(-1))
        d["mfsr84_resolve"] = NSNumber(value: tuningParams.mfsr84_resolve)
        d["ssr_k_detail"] = NSNumber(value: tuningParams.ssr_k_override ? tuningParams.ssr_k_detail : Float(-1))
        d["ssr_k_denoise"] = NSNumber(value: tuningParams.ssr_k_override ? tuningParams.ssr_k_denoise : Float(-1))
        d["mfsr84_save_reference"] = NSNumber(value: tuningParams.mfsr84_save_reference)
        d["mfsr98_resolve"] = NSNumber(value: tuningParams.mfsr98_resolve)
        d["mfsr98_save_reference"] = NSNumber(value: tuningParams.mfsr98_save_reference)
        d["mfsr98_exact"] = NSNumber(value: tuningParams.mfsr98_exact)
        d["mfsr98_lookup_fix"] = NSNumber(value: tuningParams.mfsr98_lookup_fix)
        // RCam 9.8 MFSR: -1 = the reference's own value for every value left at its default / not overridden
        let mr98 = tuningParams.mfsr98_rob
        for (i, n) in TuningParams.mfsr84RobNames.enumerated() where i < mr98.count {
            d["mfsr98_rob_" + n] = NSNumber(value: mr98[i] == TuningParams.mfsr98RobDefaults[i] ? Float(-1) : mr98[i])
        }
        d["mfsr98_k_detail"] = NSNumber(value: tuningParams.mfsr98_k_detail_override ? tuningParams.mfsr98_k_detail : Float(-1))
        d["mfsr98_k_denoise"] = NSNumber(value: tuningParams.mfsr98_k_denoise_override ? tuningParams.mfsr98_k_denoise : Float(-1))
        return d
    }

    private func processBurst() {
        var rawFrames = capturedRawFrames
        // 2x mode: the frames were cropped to the centre 3 MP as they arrived ("captureCrop" 2). A ZSL ring can still
        // hold frames from before the mode changed; only frames with the newest frame's crop go into one merge.
        let frameCrop = max(1, (rawFrames.last?["captureCrop"] as? NSNumber)?.intValue ?? 1)
        let otherCrop: ([String: Any]) -> Bool = { (($0["captureCrop"] as? NSNumber)?.intValue ?? 1) != frameCrop }
        for f in rawFrames where otherCrop(f) {
            if let p = f["path"] as? String { try? FileManager.default.removeItem(atPath: p) }
        }
        rawFrames.removeAll(where: otherCrop)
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
        let viewCrop: Float = usingDocDNGs ? 1 : Float(max(1, activeCropZoom))
        // Frames cropped at capture (2x mode) already carry frameCrop of the zoom; the merge crops only the rest.
        let capturedCrop: Float = (usingDocDNGs || rawFrames.count < 2) ? 1 : Float(frameCrop)
        let cropZoomForCapture: Float = max(1, viewCrop / capturedCrop)
        // The output-resolution choice only means anything when nothing is
        // cropped away; any zoom is realised as crop-then-2x, which is what the
        // 2x lens button always did and is now what every magnification does
        // (2x mode: the 3 MP burst merged at 2x, a 12 MP picture).
        let useSelectedOutputScale = !usingDocDNGs && viewCrop <= 1.0001 && capturedCrop <= 1.0001
        // HDR mode runs the HDR+ pipeline at native resolution — the 12/48 choice
        // does not apply, so the scale is forced to 1 regardless.
        let algorithmScale: Float = hdrMode
            ? 1.0
            : (useSelectedOutputScale ? outputResolutionMode.algorithmScale : 2.0)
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

        // Normal photos (Night mode and Astrophotography off; they use nightTuningDict()): the 6.3 aligner's tile is
        // fixed at 16 gray px (32 raw px) instead of its SNR rule, which switches to 64 / 32 in very dark scenes.
        var tuningDict = makeTuningDict()
        tuningDict["rcam63_align_tile"] = NSNumber(value: 16)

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
            let robURLs = maskSuffixes
                .map { URL(fileURLWithPath: base + $0) }
                .filter { FileManager.default.fileExists(atPath: $0.path) }
            // Save Reference Frame: the reference alone through the same merge (<stem>_reference.dng, written by
            // process_burst_loader_to_dng, or by RCam 9.8 / 8.4 MFSR with its own toggle), its own Photos asset.
            var extraDNGs: [URL] = []
            let saveReference = tuningParams.mfsr98 ? tuningParams.mfsr98_save_reference
                : tuningParams.mfsr84 ? tuningParams.mfsr84_save_reference : tuningParams.rcam_save_reference
            if saveReference && !hdrMode {
                let refURL = URL(fileURLWithPath: base + "_reference.dng")
                if FileManager.default.fileExists(atPath: refURL.path) { extraDNGs.append(refURL) }
            }
            saveToPhotos(url: outURL, robustnessMasks: robURLs, extraDNGs: extraDNGs, preview: preview,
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
        // RCam 8.4 finishing, written by the bridge right after the merge (<stem>.rcam84.jpg)
        let rcam = dngURL.deletingPathExtension().appendingPathExtension("rcam84.jpg")
        if FileManager.default.fileExists(atPath: rcam.path),
           (try? FileManager.default.moveItem(at: rcam, to: outURL)) != nil {
            return outURL
        }
        let ok = SRBridge.exportHDRJPEG(fromLinearDNG: dngURL.path, toPath: outURL.path)
        if ok { return outURL }
        try? FileManager.default.removeItem(at: outURL)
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
            if format == .dng {
                // DNG-only asset: embed tone-mapped JPEG SubIFD so Photos can
                // thumbnail (ImageIO cannot decode Deflate LinearRaw IFD0), and
                // reuse that exact render as the in-app thumbnail.
                ispThumb = SRBridge.embedJPEGPreview(inDNG: url.path, maxSide: 4096) ?? preview
            } else if format == .jpg {
                if let jpg = Self.renderExportJPEG(fromDNG: url) {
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
                guard FileManager.default.fileExists(atPath: rob.path),
                      let img = Self.uiImageFromPGM(url: rob),
                      let jpeg = img.jpegData(compressionQuality: 0.92) else { continue }
                let stem = rob.deletingPathExtension().lastPathComponent
                let tmp = FileManager.default.temporaryDirectory
                    .appendingPathComponent("\(stem)_\(UUID().uuidString).jpg")
                try? jpeg.write(to: tmp, options: .atomic)
                maskJPEGs.append(tmp)
            }
            // Extra DNGs (the reference frame through the merge) get the output's own export: an embedded preview
            // so Photos can show the DNG, or the same JPEG render when exporting JPG.
            var extraFiles: [(url: URL, isDNG: Bool)] = []
            for dng in extraDNGs where FileManager.default.fileExists(atPath: dng.path) {
                if format == .dng {
                    _ = SRBridge.embedJPEGPreview(inDNG: dng.path, maxSide: 4096)
                    extraFiles.append((dng, true))
                } else if format == .jpg, let jpg = Self.renderExportJPEG(fromDNG: dng) {
                    extraFiles.append((jpg, false))
                }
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
                    // No success banner above the shutter; only report failures (and a JPEG that could not use the
                    // RCam 8.4 finishing, with the reason).
                    let note = format == .jpg ? SRBridge.rcam84LastFinishNote() : ""
                    self.finish(success: success,
                                message: success ? (note.isEmpty ? "" : "JPG: app finish used (RCam 8.4 finishing: \(note))")
                                                 : "Could not save to Photos")
                }
                self.removeBurstDir(burstDir)
                self.burstDir = nil
            })
        }
    }

    /// 1108 is the system camera-shutter sound. Using it rather than a bundled
    /// asset keeps the app consistent with the platform and respects the
    /// device's own shutter policy in regions that mandate it.
    private func playShutterSound() {
        guard shutterSoundEnabled else { return }
        AudioServicesPlaySystemSound(1108)
    }

    /// Last "Error…" line the C++ pipeline reported, kept because finish()
    /// overwrites statusText with its own summary.
    private var lastPipelineError = ""

    private func finish(success: Bool, message: String) {
        // An astro / Night mode shot ends here (saved or failed): no crash, so its crash-log session is dropped.
        AstroCrashLog.endSession(success ? "saved" : "failed: " + message)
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
            self.statusText = (!success && !self.lastPipelineError.isEmpty)
                ? self.lastPipelineError : message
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
        // Astro / Night mode frames are routed by request, not by captureKind (see astroRequestIDs).
        if isAstroRequest(photo.resolvedSettings.uniqueID) {
            handleAstroPhoto(photo, error: error)
            return
        }
        if captureKind == .zsl {
            handleZSLPhoto(photo, error: error)
            return
        }
        // Not this shot's request during an astro / Night mode shot (e.g. the zero-shutter-lag frame that was in
        // flight when the shutter was pressed): ignored.
        if captureKind == .astro { return }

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
                    if let rawFrame = rawFrameDictionary(from: photo, writingTo: rawURL, centerCrop: rawCaptureCrop()) {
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
                    guard let rawFrame = rawFrameDictionary(from: photo, writingTo: rawURL, centerCrop: rawCaptureCrop()) else {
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

        capturesProcessed += 1
        DispatchQueue.main.async {
            self.progress = Float(self.capturesProcessed) / Float(self.currentBurstTotal) * 0.15
        }

        if capturesProcessed == currentBurstTotal {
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
           let rawFrame = autoreleasepool(invoking: { rawFrameDictionary(from: photo, writingTo: rawURL, centerCrop: rawCaptureCrop()) }) {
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
            if self.takeAstroRequest(resolvedSettings.uniqueID) {
                if let error { self.astroBadFrame("capture error: \(error.localizedDescription)") }
                self.astroScheduleNext()
                return
            }
            if self.captureKind == .astro { return }   // a stray request (see didFinishProcessingPhoto)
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
