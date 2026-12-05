import AVFoundation
import Photos
import UIKit
import SwiftUI
import Combine
import ImageIO
import AudioToolbox
import CoreImage

/// Final save format: the SABRE DNG, or the GCam 8.4 finishing JPEG (the DNG is always written by the engine).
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

    /// Output size with GCam's 2x digital zoom (the engine's centre crop, a quarter of the sensor): the 12MP pill
    /// merges the crop on its native grid (3 MP), the 48MP pill on the 2x grid (12 MP).
    var zoom2xLabel: String {
        switch self {
        case .native12mp: return "3MP"
        case .super48mp: return "12MP"
        }
    }
}

/// One of the stress test's two merged results, for the in-app ON / OFF comparison.
struct StressPreview: Identifiable {
    let id: Int
    let label: String
    let image: UIImage
}

/// Settings of the app's only engine: our reproduction of Google Camera 8.4.167's SABRE merge (core/gcam84/sabre) and
/// its GCam 8.4 finishing (core/gcam84/finish). 1x = 12 MP merge (JPEG: GCam 8.4 finishing at
/// 12 MP, no upscale; optional RAISR x2 to 48 MP), 2x = the full frame merged on the 2x grid (48 MP; JPEG: GCam 8.4
/// finishing at 48 MP, no upscale). The 2x lens button is GCam's 2x digital zoom (engine centre crop): 3 MP at 12MP,
/// 12 MP at 48MP (optional RAISR x2: 3 -> 12 MP JPEG, as GCam does for a real 2x shot). GCam's own
/// frame selection and a real shot's MergeOptions are always on. Saved presets from older builds decode fine: unknown
/// keys (the GCam 8.4 settings) are ignored.
struct TuningParams: Equatable, Codable {
    /// Saves ONE mask PNG beside the output: GCam's accumulated robustness mask over all frames, i.e. the fraction of
    /// frames merged per pixel (<stem>_gcam84emu_fraction_of_frames_merged.png; white = every frame merged). The engine
    /// lists it in SRBridge.gcam84LastOutputs (kind "mask").
    var gcam84_sabre_save_mask: Bool = false
    /// 12MP pill only: GCam 8.4's own ResampleRAISR2020 x2 after the finishing (1x: 12 -> 48 MP JPEG; 2x zoom:
    /// 3 -> 12 MP JPEG, what GCam does for a real 2x shot). JPEG only; the DNG is unaffected. Sent as "gcam84_raisr".
    var gcam84_raisr: Bool = false
    /// JPEG output: GCam 8.4's Night Sight finishing (Google's own FFCC white balance + Night Sight exposure / look) instead
    /// of the normal HDR+ finishing. Default on. Sent as "gcam84_nightsight".
    var gcam84_nightsight: Bool = true
    /// NOT Google: a global rotation + scale + translation per frame against the base frame before SABRE's tile
    /// alignment (outputs stamped "+ global prealign"). Off = Google's exact path. Sent as "gcam84_prealign".
    var gcam84_prealign: Bool = false
    /// NOT Google: replace GCam 8.4's alignment with the old app's (commit 88759c3). Sent as "gcam84_align88".
    var gcam84_align88: Bool = false
    /// NOT Google: GCam 8.4's alignment replaced by 88759c3's tile field used 1:1 (the geometry rob84s uses: no GCam
    /// aligner, no grid jitter, no median; exposure-matched frames). Sent as "gcam84_align88_grid".
    var gcam84_align88_grid: Bool = false
    /// NOT Google: disable GCam's unblocker. Sent as "gcam84_unblocker_off".
    var gcam84_unblocker_off: Bool = false
    /// NOT Google: replace SABRE's robustness with Algorithm 6 (IPOL / Wronski). Sent as "gcam84_alg6".
    var gcam84_alg6: Bool = false
    /// Capture the burst as RAW brackets with lens stabilization (OIS) on, where the camera supports it
    /// (AVCapturePhotoOutput.isLensStabilizationDuringBracketedCaptureSupported). Sent as "gcam84_ois" (+ frame counts).
    var gcam84_burst_ois: Bool = false
    /// Robustness on (exact GCam) / off (no rejection: every frame merges with weight 1).
    var gcam84_robustness: Bool = true
    /// Robustness tuning, defaults = GCam 8.4.167 (constants read from the library, or x1 multipliers of per-shot
    /// values). A value equal to its default is sent as -1 = "GCam's own value", so the default path stays bit-exact.
    var gcam84_rob_mult_rgb: Float = 0.07
    var gcam84_rob_mult_green: Float = 0.35
    var gcam84_rob_green_ratio: Float = 3.0
    var gcam84_rob_boost: Float = 6.0
    var gcam84_rob_boost_var: Float = 25.0
    var gcam84_rob_motion_factor: Float = 0.0001
    var gcam84_rob_unb_factor: Float = 0.0001
    var gcam84_rob_unb_scale: Float = 0.2
    var gcam84_rob_unb_offset: Float = 0.45
    var gcam84_rob_fvs_green: Float = 0.211665
    var gcam84_rob_fvs_rgb: Float = 0.0898866
    var gcam84_rob_dilate_bias: Float = 0.2
    var gcam84_rob_dilate_div: Float = 2.0
    var gcam84_rob_noise_mult: Float = 1.0
    var gcam84_rob_wscale_mult: Float = 1.0
    mutating func resetGcam84RobustnessTuning() {
        gcam84_rob_mult_rgb = 0.07
        gcam84_rob_mult_green = 0.35
        gcam84_rob_green_ratio = 3.0
        gcam84_rob_boost = 6.0
        gcam84_rob_boost_var = 25.0
        gcam84_rob_motion_factor = 0.0001
        gcam84_rob_unb_factor = 0.0001
        gcam84_rob_unb_scale = 0.2
        gcam84_rob_unb_offset = 0.45
        gcam84_rob_fvs_green = 0.211665
        gcam84_rob_fvs_rgb = 0.0898866
        gcam84_rob_dilate_bias = 0.2
        gcam84_rob_dilate_div = 2.0
        gcam84_rob_noise_mult = 1.0
        gcam84_rob_wscale_mult = 1.0
        gcam84_k_detail_override = false
        gcam84_k_denoise_override = false
        gcam84_k_stretch_override = false
        gcam84_k_shrink_override = false
        gcam84_align_tile = 0
    }
    /// Merge kernel: GCam derives k_detail / k_denoise per shot from an SNR curve (k_stretch 3, k_shrink 1.5 are
    /// constants). Each value is GCam's own ("auto", sent as -1) unless its override is on; the Float is the override
    /// value (kept while the override is off so turning it back on restores it).
    var gcam84_k_detail_override: Bool = false
    var gcam84_k_detail: Float = 0.3
    var gcam84_k_denoise_override: Bool = false
    var gcam84_k_denoise: Float = 3.0
    var gcam84_k_stretch_override: Bool = false
    var gcam84_k_stretch: Float = 3.0
    var gcam84_k_shrink_override: Bool = false
    var gcam84_k_shrink: Float = 1.5
    /// Alignment tile size: 0 = GCam auto (SNR curve: 16 in daylight, 32 / 64 in low light), else 16 / 32 / 64.
    var gcam84_align_tile: Int = 0
    /// "Wronski merge" (not Google's): SABRE's merge is replaced by the Wronski et al. kernel regression of commit
    /// 88759c3; GCam's frame selection, alignment and robustness masks feed it unchanged. Fixed kernel values (no SNR
    /// auto-tune of the k's). Sent as "gcam84_wronski" + "gcam84_wronski_k_*"; outputs stamped "merge: Wronski (88759c3)".
    var gcam84_wronski: Bool = false
    var gcam84_wronski_k_detail: Float = 0.17
    var gcam84_wronski_k_denoise: Float = 1.0
    var gcam84_wronski_k_stretch: Float = 3.0
    var gcam84_wronski_k_shrink: Float = 1.0
    /// "GCam resolve after Wronski" (default OFF): OFF = the Wronski merge is written to the DNG as is (88759c3's style);
    /// ON = GCam's resolve (re-demosaic blend where GCam merged few frames + green averaging) runs on it. Sent as
    /// "gcam84_wronski_resolve".
    var gcam84_wronski_resolve: Bool = false
    mutating func resetGcam84Wronski() {
        gcam84_wronski_k_detail = 0.17
        gcam84_wronski_k_denoise = 1.0
        gcam84_wronski_k_stretch = 3.0
        gcam84_wronski_k_shrink = 1.0
    }
    /// JPEG look (FuzeFrame controls on GCam 8.4's finishing, JPEG only): 1.0 = GCam (byte-identical JPEG).
    var gcam84_look_saturation: Float = 1.0
    var gcam84_look_contrast: Float = 1.0
    var gcam84_nr_luma: Float = 1.0
    var gcam84_nr_chroma: Float = 1.0
    mutating func resetGcam84Look() {
        gcam84_look_saturation = 1.0
        gcam84_look_contrast = 1.0
        gcam84_nr_luma = 1.0
        gcam84_nr_chroma = 1.0
    }
    /// The JPEG look is GCam 8.4's own (every value 1.0).
    var gcam84LookIsDefault: Bool {
        let values: [Float] = [gcam84_look_saturation, gcam84_look_contrast, gcam84_nr_luma, gcam84_nr_chroma]
        return values == [1.0, 1.0, 1.0, 1.0]
    }
    /// "Robustness stress test": Google Camera 8.4's own alignment-corruption debug hook (inlined at the start of
    /// ConvertAlignment), reproduced exactly (core/gcam84/sabre/cpu/stress84.h). p = fraction of tiles whose vector
    /// gets 64 x N(0,1) gray px, sigma = N(0,1) noise in gray px on every vector (Google's two flags, 1:1). SABRE then
    /// runs twice on the same corrupted flow: <stem>_stress_robustON.dng (robustness on) and _stress_robustOFF.dng.
    var gcam84_stress: Bool = false
    var gcam84_stress_p: Float = 0.2
    var gcam84_stress_sigma: Float = 1.0
    mutating func resetGcam84Stress() {
        gcam84_stress_p = 0.2
        gcam84_stress_sigma = 1.0
    }
    /// "Exact" status: robustness on, every tuning value at GCam 8.4's default, no merge-kernel override and the
    /// alignment tile on GCam auto.
    var gcam84RobustnessIsDefault: Bool {
        // arrays, not one long && chain (keeps the Swift type checker fast)
        let values: [Float] = [gcam84_rob_mult_rgb, gcam84_rob_mult_green, gcam84_rob_green_ratio, gcam84_rob_boost, gcam84_rob_boost_var, gcam84_rob_motion_factor, gcam84_rob_unb_factor, gcam84_rob_unb_scale, gcam84_rob_unb_offset, gcam84_rob_fvs_green, gcam84_rob_fvs_rgb, gcam84_rob_dilate_bias, gcam84_rob_dilate_div, gcam84_rob_noise_mult, gcam84_rob_wscale_mult]
        let defaults: [Float] = [0.07, 0.35, 3.0, 6.0, 25.0, 0.0001, 0.0001, 0.2, 0.45, 0.211665, 0.0898866, 0.2, 2.0, 1.0, 1.0]
        let overrides: [Bool] = [gcam84_k_detail_override, gcam84_k_denoise_override, gcam84_k_stretch_override, gcam84_k_shrink_override]
        return gcam84_robustness && values == defaults && !overrides.contains(true) && gcam84_align_tile == 0
    }

    /// App defaults.
    static let appDefaults = TuningParams()

    enum CodingKeys: String, CodingKey {
        case gcam84_sabre_save_mask, gcam84_robustness
        case gcam84_rob_mult_rgb, gcam84_rob_mult_green, gcam84_rob_green_ratio, gcam84_rob_boost
        case gcam84_rob_boost_var, gcam84_rob_motion_factor, gcam84_rob_unb_factor, gcam84_rob_unb_scale
        case gcam84_rob_unb_offset, gcam84_rob_fvs_green, gcam84_rob_fvs_rgb, gcam84_rob_dilate_bias
        case gcam84_rob_dilate_div, gcam84_rob_noise_mult, gcam84_rob_wscale_mult
        case gcam84_stress, gcam84_stress_p, gcam84_stress_sigma
        case gcam84_raisr, gcam84_prealign, gcam84_burst_ois, gcam84_align88, gcam84_unblocker_off, gcam84_nightsight, gcam84_alg6
        case gcam84_align88_grid
        case gcam84_k_detail_override, gcam84_k_detail, gcam84_k_denoise_override, gcam84_k_denoise
        case gcam84_k_stretch_override, gcam84_k_stretch, gcam84_k_shrink_override, gcam84_k_shrink
        case gcam84_align_tile
        case gcam84_wronski, gcam84_wronski_k_detail, gcam84_wronski_k_denoise, gcam84_wronski_k_stretch, gcam84_wronski_k_shrink
        case gcam84_wronski_resolve
        case gcam84_look_saturation, gcam84_look_contrast, gcam84_nr_luma, gcam84_nr_chroma
    }

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        gcam84_sabre_save_mask = try c.decodeIfPresent(Bool.self, forKey: .gcam84_sabre_save_mask) ?? gcam84_sabre_save_mask
        gcam84_robustness = try c.decodeIfPresent(Bool.self, forKey: .gcam84_robustness) ?? gcam84_robustness
        gcam84_rob_mult_rgb = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_mult_rgb) ?? gcam84_rob_mult_rgb
        gcam84_rob_mult_green = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_mult_green) ?? gcam84_rob_mult_green
        gcam84_rob_green_ratio = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_green_ratio) ?? gcam84_rob_green_ratio
        gcam84_rob_boost = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_boost) ?? gcam84_rob_boost
        gcam84_rob_boost_var = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_boost_var) ?? gcam84_rob_boost_var
        gcam84_rob_motion_factor = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_motion_factor) ?? gcam84_rob_motion_factor
        gcam84_rob_unb_factor = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_unb_factor) ?? gcam84_rob_unb_factor
        gcam84_rob_unb_scale = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_unb_scale) ?? gcam84_rob_unb_scale
        gcam84_rob_unb_offset = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_unb_offset) ?? gcam84_rob_unb_offset
        gcam84_rob_fvs_green = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_fvs_green) ?? gcam84_rob_fvs_green
        gcam84_rob_fvs_rgb = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_fvs_rgb) ?? gcam84_rob_fvs_rgb
        gcam84_rob_dilate_bias = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_dilate_bias) ?? gcam84_rob_dilate_bias
        gcam84_rob_dilate_div = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_dilate_div) ?? gcam84_rob_dilate_div
        gcam84_rob_noise_mult = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_noise_mult) ?? gcam84_rob_noise_mult
        gcam84_rob_wscale_mult = try c.decodeIfPresent(Float.self, forKey: .gcam84_rob_wscale_mult) ?? gcam84_rob_wscale_mult
        gcam84_stress = try c.decodeIfPresent(Bool.self, forKey: .gcam84_stress) ?? gcam84_stress
        gcam84_stress_p = try c.decodeIfPresent(Float.self, forKey: .gcam84_stress_p) ?? gcam84_stress_p
        gcam84_stress_sigma = try c.decodeIfPresent(Float.self, forKey: .gcam84_stress_sigma) ?? gcam84_stress_sigma
        gcam84_raisr = try c.decodeIfPresent(Bool.self, forKey: .gcam84_raisr) ?? gcam84_raisr
        gcam84_nightsight = try c.decodeIfPresent(Bool.self, forKey: .gcam84_nightsight) ?? gcam84_nightsight
        gcam84_prealign = try c.decodeIfPresent(Bool.self, forKey: .gcam84_prealign) ?? gcam84_prealign
        gcam84_align88 = try c.decodeIfPresent(Bool.self, forKey: .gcam84_align88) ?? gcam84_align88
        gcam84_align88_grid = try c.decodeIfPresent(Bool.self, forKey: .gcam84_align88_grid) ?? gcam84_align88_grid
        gcam84_unblocker_off = try c.decodeIfPresent(Bool.self, forKey: .gcam84_unblocker_off) ?? gcam84_unblocker_off
        gcam84_alg6 = try c.decodeIfPresent(Bool.self, forKey: .gcam84_alg6) ?? gcam84_alg6
        gcam84_burst_ois = try c.decodeIfPresent(Bool.self, forKey: .gcam84_burst_ois) ?? gcam84_burst_ois
        gcam84_k_detail_override = try c.decodeIfPresent(Bool.self, forKey: .gcam84_k_detail_override) ?? gcam84_k_detail_override
        gcam84_k_detail = try c.decodeIfPresent(Float.self, forKey: .gcam84_k_detail) ?? gcam84_k_detail
        gcam84_k_denoise_override = try c.decodeIfPresent(Bool.self, forKey: .gcam84_k_denoise_override) ?? gcam84_k_denoise_override
        gcam84_k_denoise = try c.decodeIfPresent(Float.self, forKey: .gcam84_k_denoise) ?? gcam84_k_denoise
        gcam84_k_stretch_override = try c.decodeIfPresent(Bool.self, forKey: .gcam84_k_stretch_override) ?? gcam84_k_stretch_override
        gcam84_k_stretch = try c.decodeIfPresent(Float.self, forKey: .gcam84_k_stretch) ?? gcam84_k_stretch
        gcam84_k_shrink_override = try c.decodeIfPresent(Bool.self, forKey: .gcam84_k_shrink_override) ?? gcam84_k_shrink_override
        gcam84_k_shrink = try c.decodeIfPresent(Float.self, forKey: .gcam84_k_shrink) ?? gcam84_k_shrink
        gcam84_align_tile = try c.decodeIfPresent(Int.self, forKey: .gcam84_align_tile) ?? gcam84_align_tile
        if ![0, 16, 32, 64].contains(gcam84_align_tile) { gcam84_align_tile = 0 }
        gcam84_wronski = try c.decodeIfPresent(Bool.self, forKey: .gcam84_wronski) ?? gcam84_wronski
        gcam84_wronski_k_detail = try c.decodeIfPresent(Float.self, forKey: .gcam84_wronski_k_detail) ?? gcam84_wronski_k_detail
        gcam84_wronski_k_denoise = try c.decodeIfPresent(Float.self, forKey: .gcam84_wronski_k_denoise) ?? gcam84_wronski_k_denoise
        gcam84_wronski_k_stretch = try c.decodeIfPresent(Float.self, forKey: .gcam84_wronski_k_stretch) ?? gcam84_wronski_k_stretch
        gcam84_wronski_k_shrink = try c.decodeIfPresent(Float.self, forKey: .gcam84_wronski_k_shrink) ?? gcam84_wronski_k_shrink
        gcam84_wronski_resolve = try c.decodeIfPresent(Bool.self, forKey: .gcam84_wronski_resolve) ?? gcam84_wronski_resolve
        gcam84_look_saturation = try c.decodeIfPresent(Float.self, forKey: .gcam84_look_saturation) ?? gcam84_look_saturation
        gcam84_look_contrast = try c.decodeIfPresent(Float.self, forKey: .gcam84_look_contrast) ?? gcam84_look_contrast
        gcam84_nr_luma = try c.decodeIfPresent(Float.self, forKey: .gcam84_nr_luma) ?? gcam84_nr_luma
        gcam84_nr_chroma = try c.decodeIfPresent(Float.self, forKey: .gcam84_nr_chroma) ?? gcam84_nr_chroma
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
    /// Stress test: both merged results of the last shot (robustness ON first, then OFF) for the in-app comparison;
    /// empty after a normal shot.
    @Published var lastStressPreviews: [StressPreview] = []
    /// Whether the active camera / format can keep OIS on during a bracketed capture
    /// (AVCapturePhotoOutput.isLensStabilizationDuringBracketedCaptureSupported), for the OIS setting.
    @Published var oisBracketSupported = false
    /// GCam's own merge-kernel values of the last successful shot (k_detail, k_denoise, k_stretch, k_shrink; empty
    /// before any run) and its own alignment tile (0 = unknown), shown next to the overrides in Settings.
    @Published var lastGcamKernelValues: [Float] = []
    @Published var lastGcamAlignTile: Int = 0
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
        if let data = UserDefaults.standard.data(forKey: "TuningParams"),
           let params = try? JSONDecoder().decode(TuningParams.self, from: data) {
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
        guard photo.isRawPhoto, let pixelBuffer = photo.pixelBuffer else {
            lastRawFrameFailure = "the photo has no RAW pixel buffer"
            return nil
        }
        let metadata = photo.metadata
        guard Self.hasEssentialDirectRawMetadata(metadata) else {
            lastRawFrameFailure = "the photo's DNG metadata is incomplete (AsShotNeutral / BlackLevel / WhiteLevel / NoiseProfile / ColorMatrix)"
            return nil
        }
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        guard let cfa = Self.cfaPattern(for: format, metadata: metadata) else {
            lastRawFrameFailure = "unknown CFA pattern (pixel format \(Self.fourCCString(format)))"
            return nil
        }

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
            lastRawFrameFailure = "unreadable RAW pixel buffer (\(width)x\(height), \(bytesPerRow) bytes per row)"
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
                lastRawFrameFailure = "could not write the RAW frame (\(error.localizedDescription))"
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
    /// Session-queue copy of cropZoom, so capture never reads published state
    /// from the wrong thread.
    private var activeCropZoom: CGFloat = 1
    private var currentBurstTotal = CameraModel.persistedFrameCount()
    private var capturesRequested = 0
    private var capturesProcessed = 0
    /// First frame's embedded preview, held until the last frame arrives.
    private var pendingBurstPreview: UIImage?
    /// OIS during burst, per burst (set on sessionQueue when the burst starts): the state sent to the engine as
    /// "gcam84_ois" (0 off, 1 requested + supported, 2 requested but not supported / ZSL ring frames), whether the
    /// frames are requested as OIS brackets, whether the burst came from the ZSL ring, and the frames whose photo
    /// reported lens stabilization active.
    private var burstOISState = 0
    private var burstOISBrackets = false
    private var burstOISFromZSL = false
    private var oisActiveFrames = 0
    private static let thumbCIContext = CIContext()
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
    /// Why the last rawFrameDictionary call returned nil (shown when a burst cannot be completed).
    private var lastRawFrameFailure = ""
    /// Direct-RAW burst: replacement captures already requested for frames that could not be read (max 2 per burst),
    /// and the reason of the last unreadable frame (empty = none).
    private var directRawRetries = 0
    private var burstFrameFailure = ""
    /// Burst watchdog (session queue): if the camera delivers no photo for kBurstStallSeconds, the burst ends with the
    /// frames it has (>= 2) or stops with the reason -- it never hangs.
    private var burstWatchdog: DispatchWorkItem?
    private static let kBurstStallSeconds: Double = 6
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
        publishOISSupport()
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
        publishOISSupport()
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

    /// Call on sessionQueue after the inputs changed: whether this camera / format keeps OIS on in a bracketed
    /// capture (the only way iOS lets an app request lens stabilization explicitly), for the Settings line.
    private func publishOISSupport() {
        let supported = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
        DispatchQueue.main.async { self.oisBracketSupported = supported }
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

    /// The "2x" lens button = GCam's 2x digital zoom on the wide camera (the engine's centre crop, Config
    /// gcam84_zoom2x). Offered only where 2x is served by the wide lens: on a device whose telephoto is itself ~2x,
    /// magnification 2 belongs to the telephoto (lensFor), and its own chip already covers it.
    var zoom2xAvailable: Bool {
        guard availableCameras.contains(.wide) else { return false }
        if availableCameras.contains(.telephoto) && telephotoNativeZoom <= 2.05 { return false }
        return true
    }

    /// The shot will use GCam's 2x zoom: the wide camera at crop zoom 2 (the 2x button, or a pinch onto 2x).
    /// Never the telephoto or the ultra-wide.
    var zoom2xActive: Bool {
        cameraSelection == .wide && abs(cropZoom - 2) < 0.02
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
        // Read on the main thread (published state); the session queue only sees this copy.
        let oisWanted = tuningParams.gcam84_burst_ois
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
                // The ring frames were single captures taken before the shutter: OIS cannot be requested per
                // bracket for them, so a requested OIS is reported as not applied (state 2), never as active.
                self.burstOISState = oisWanted ? 2 : 0
                self.burstOISBrackets = false
                self.burstOISFromZSL = true
                self.oisActiveFrames = 0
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
            self.directRawRetries = 0
            self.burstFrameFailure = ""
            self.currentBurstTotal = self.activeFrameCount
            self.capturesRequested = 0
            self.capturesProcessed = 0
            self.pendingBurstPreview = nil
            // OIS during burst: brackets only where the camera / format keeps lens stabilization on in a bracket.
            let oisSupported = self.photoOutput.isLensStabilizationDuringBracketedCaptureSupported
            self.burstOISState = oisWanted ? (oisSupported ? 1 : 2) : 0
            self.burstOISBrackets = oisWanted && oisSupported
            self.burstOISFromZSL = false
            self.oisActiveFrames = 0
            self.captureKind = .burst
            self.zslCapturing = false
            self.armBurstWatchdog()

            self.lockForBurst {
                self.captureNextRaw(isZSL: false)
                self.ensureReadyBurstDir()
            }
        }
    }

    /// (Re)arms the burst watchdog; called on the session queue at burst start and after every burst photo.
    private func armBurstWatchdog() {
        burstWatchdog?.cancel()
        let item = DispatchWorkItem { [weak self] in self?.burstStalled() }
        burstWatchdog = item
        sessionQueue.asyncAfter(deadline: .now() + Self.kBurstStallSeconds, execute: item)
    }

    /// No photo for kBurstStallSeconds: merge what arrived (>= 2 frames) or stop with the reason.
    private func burstStalled() {
        guard captureKind == .burst else { return }
        burstWatchdog = nil
        let have = burstInputMode == .dngFallback ? capturedDNGs.count : capturedRawFrames.count
        let stall = "the camera stopped delivering frames after \(have)"
        burstFrameFailure = burstFrameFailure.isEmpty ? stall : burstFrameFailure + "; " + stall
        NSLog("%@", "FuzeFrame burst stalled: \(burstFrameFailure)")
        if have >= 2 {
            currentBurstTotal = capturesProcessed
            captureKind = .none
            unlockAfterBurst()
            processingQueue.async { self.processBurst() }
        } else {
            abortBurst("Capture stopped: \(burstFrameFailure)")
        }
    }

    private func abortBurst(_ message: String) {
        sessionQueue.async {
            self.burstWatchdog?.cancel()
            self.burstWatchdog = nil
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
        // OIS during burst (ported from 3e6ff52). iOS only lets an app turn lens stabilization on explicitly for a
        // BRACKETED capture, so the burst's frames are taken as RAW brackets of up to maxBracketedCapturePhotoCount,
        // each element at exactly the device's current (burst-locked) exposure and ISO, with
        // isLensStabilizationEnabled. Every photo still arrives through didFinishProcessingPhoto (its
        // lensStabilizationStatus is counted there) and the next bracket starts from didFinishCaptureFor, as for
        // single frames. Never for the ZSL ring (burstOISBrackets is false for it).
        if !isZSL && burstOISBrackets && photoOutput.isLensStabilizationDuringBracketedCaptureSupported {
            let maxN = max(1, photoOutput.maxBracketedCapturePhotoCount)
            let n = max(1, min(maxN, currentBurstTotal - capturesRequested))
            var items: [AVCaptureBracketedStillImageSettings] = []
            for _ in 0..<n {
                items.append(AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                    exposureDuration: AVCaptureDevice.currentExposureDuration,
                    iso: AVCaptureDevice.currentISO))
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
            capturesRequested += n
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
            let why = burstFrameFailure
            finish(success: false, message: why.isEmpty ? "Not enough frames captured"
                                                         : "Not enough frames captured: \(why)")
            return
        }
        // Documents debug DNGs: no centre-crop, to match the full-frame Python run.
        let cropZoomForCapture: Float = usingDocDNGs ? 1 : Float(max(1, activeCropZoom))
        // GCam's 2x digital zoom: the wide camera at crop zoom 2 (the 2x button, or a pinch onto 2x). The engine
        // crops the sensor centre (Config gcam84_zoom2x) and the 12MP / 48MP pill picks the grid: 3 MP / 12 MP out.
        // Never for the telephoto / ultra-wide, and never for imported DNGs (picked files have nothing to do with
        // the lens on screen; they are always merged full frame).
        let zoom2x = !usingDocDNGs && activeCameraSelection == .wide && abs(activeCropZoom - 2) < 0.02
        // The output-resolution choice only means anything when nothing is
        // cropped away; any other zoom is realised as crop-then-2x, which is what
        // the 2x lens button always did and is what every other magnification does.
        // Imports honour the 12MP / 48MP choice too (they used to be forced to 48MP).
        let useSelectedOutputScale = zoom2x || cropZoomForCapture <= 1.0001
        let algorithmScale: Float = useSelectedOutputScale
            ? outputResolutionMode.algorithmScale
            : 2.0
        let scaleTag = algorithmScale <= 1.01 ? "x1" : "x2"
        let namePrefix: String = zoom2x ? "handheld_sr_zoom2x_" : "handheld_sr_"
        let outputName = namePrefix + scaleTag + ".dng"
        let outURL = (burstDir ?? FileManager.default.temporaryDirectory)
            .appendingPathComponent(outputName)
        // RAISR x2 after the finishing: only with the 12MP pill (the engine ignores it at 48 MP anyway).
        let raisr = tuningParams.gcam84_raisr && outputResolutionMode == .native12mp && algorithmScale <= 1.01
        // OIS state of this burst for the engine (provenance + diagnostics): -1 for imports.
        let oisState = usingDocDNGs ? -1 : burstOISState
        let oisFrames = usingDocDNGs ? 0 : max(rawFrames.count, paths.count)
        let oisActive = usingDocDNGs ? 0 : min(oisActiveFrames, oisFrames)
        let oisNote = Self.oisSummary(state: oisState, active: oisActive, frames: oisFrames,
                                      fromZSL: burstOISFromZSL)
        // Names in Photos: FuzeFrame_<yyyyMMdd_HHmmss>[_zoom2x][_robustness_ON|_OFF].<ext>
        let fileStem = "FuzeFrame_" + Self.fileTimestamp() + (zoom2x ? "_zoom2x" : "")

        DispatchQueue.main.async {
            self.isCapturing = false
            self.isProcessing = true
            self.statusText = "Processing…"
            self.noiseDiagText = ""
            self.progress = 0.15
        }

        // GCam 8.4 SABRE is the only engine: no engine selection, no fallback. A robustness value equal to its GCam
        // default goes over as -1 (= GCam's own value, bit-exact path).
        let tp = tuningParams
        var tuningDict: [String: NSNumber] = [
            "gcam84_sabre_save_mask": NSNumber(value: tp.gcam84_sabre_save_mask),
            "gcam84_sabre_jpeg": NSNumber(value: exportFormat == .jpg),
            "gcam84_robustness": NSNumber(value: tp.gcam84_robustness),
            "gcam84_rob_mult_rgb": Self.gcam84Tuned(tp.gcam84_rob_mult_rgb, 0.07),
            "gcam84_rob_mult_green": Self.gcam84Tuned(tp.gcam84_rob_mult_green, 0.35),
            "gcam84_rob_green_ratio": Self.gcam84Tuned(tp.gcam84_rob_green_ratio, 3.0),
            "gcam84_rob_boost": Self.gcam84Tuned(tp.gcam84_rob_boost, 6.0),
            "gcam84_rob_boost_var": Self.gcam84Tuned(tp.gcam84_rob_boost_var, 25.0),
            "gcam84_rob_motion_factor": Self.gcam84Tuned(tp.gcam84_rob_motion_factor, 0.0001),
            "gcam84_rob_unb_factor": Self.gcam84Tuned(tp.gcam84_rob_unb_factor, 0.0001),
            "gcam84_rob_unb_scale": Self.gcam84Tuned(tp.gcam84_rob_unb_scale, 0.2),
            "gcam84_rob_unb_offset": Self.gcam84Tuned(tp.gcam84_rob_unb_offset, 0.45),
            "gcam84_rob_fvs_green": Self.gcam84Tuned(tp.gcam84_rob_fvs_green, 0.211665),
            "gcam84_rob_fvs_rgb": Self.gcam84Tuned(tp.gcam84_rob_fvs_rgb, 0.0898866),
            "gcam84_rob_dilate_bias": Self.gcam84Tuned(tp.gcam84_rob_dilate_bias, 0.2),
            "gcam84_rob_dilate_div": Self.gcam84Tuned(tp.gcam84_rob_dilate_div, 2.0),
            "gcam84_rob_noise_mult": Self.gcam84Tuned(tp.gcam84_rob_noise_mult, 1.0),
            "gcam84_rob_wscale_mult": Self.gcam84Tuned(tp.gcam84_rob_wscale_mult, 1.0),
            "gcam84_stress": NSNumber(value: tp.gcam84_stress),
            "gcam84_stress_p": NSNumber(value: tp.gcam84_stress_p),
            "gcam84_stress_sigma": NSNumber(value: tp.gcam84_stress_sigma)
        ]
        // Separate assignments rather than more literal entries (keeps the type checker fast).
        tuningDict["gcam84_zoom2x"] = NSNumber(value: zoom2x)
        tuningDict["gcam84_raisr"] = NSNumber(value: raisr)
        tuningDict["gcam84_prealign"] = NSNumber(value: tp.gcam84_prealign)
        tuningDict["gcam84_nightsight"] = NSNumber(value: tp.gcam84_nightsight)
        tuningDict["gcam84_align88"] = NSNumber(value: tp.gcam84_align88)
        tuningDict["gcam84_align88_grid"] = NSNumber(value: tp.gcam84_align88_grid)
        tuningDict["gcam84_unblocker_off"] = NSNumber(value: tp.gcam84_unblocker_off)
        tuningDict["gcam84_alg6"] = NSNumber(value: tp.gcam84_alg6)
        tuningDict["gcam84_ois"] = NSNumber(value: oisState)
        tuningDict["gcam84_ois_active_frames"] = NSNumber(value: oisActive)
        tuningDict["gcam84_ois_frames"] = NSNumber(value: oisFrames)
        // Merge kernel overrides (-1 = GCam auto), alignment tile (0 = GCam auto), JPEG look (1 = GCam, always sent).
        tuningDict["gcam84_k_detail"] = NSNumber(value: tp.gcam84_k_detail_override ? tp.gcam84_k_detail : Float(-1))
        tuningDict["gcam84_k_denoise"] = NSNumber(value: tp.gcam84_k_denoise_override ? tp.gcam84_k_denoise : Float(-1))
        tuningDict["gcam84_k_stretch"] = NSNumber(value: tp.gcam84_k_stretch_override ? tp.gcam84_k_stretch : Float(-1))
        tuningDict["gcam84_k_shrink"] = NSNumber(value: tp.gcam84_k_shrink_override ? tp.gcam84_k_shrink : Float(-1))
        tuningDict["gcam84_align_tile"] = NSNumber(value: tp.gcam84_align_tile)
        // Wronski merge (commit 88759c3's kernel regression instead of SABRE's merge) and its fixed kernel values
        tuningDict["gcam84_wronski"] = NSNumber(value: tp.gcam84_wronski)
        tuningDict["gcam84_wronski_k_detail"] = NSNumber(value: tp.gcam84_wronski_k_detail)
        tuningDict["gcam84_wronski_k_denoise"] = NSNumber(value: tp.gcam84_wronski_k_denoise)
        tuningDict["gcam84_wronski_k_stretch"] = NSNumber(value: tp.gcam84_wronski_k_stretch)
        tuningDict["gcam84_wronski_k_shrink"] = NSNumber(value: tp.gcam84_wronski_k_shrink)
        tuningDict["gcam84_wronski_resolve"] = NSNumber(value: tp.gcam84_wronski_resolve)
        tuningDict["gcam84_look_saturation"] = NSNumber(value: tp.gcam84_look_saturation)
        tuningDict["gcam84_look_contrast"] = NSNumber(value: tp.gcam84_look_contrast)
        tuningDict["gcam84_nr_luma"] = NSNumber(value: tp.gcam84_nr_luma)
        tuningDict["gcam84_nr_chroma"] = NSNumber(value: tp.gcam84_nr_chroma)

        var preview: UIImage?
        let inputURLs = capturedDNGs
        let rawInputPaths = rawFrames.compactMap { $0["path"] as? String }
        let progressBlock: (String, Float) -> Void = { [weak self] _, frac in
            DispatchQueue.main.async {
                // Never backwards within one run (the stress test's second run reports from its own start).
                guard let self = self else { return }
                self.progress = max(self.progress, 0.15 + frac * 0.85)
            }
        }

        let ok: Bool
        if !usingDocDNGs && rawFrames.count >= 2 {
            ok = SRBridge.processRawFrames(
                rawFrames,
                toPath: outURL.path,
                scale: algorithmScale,
                tuningParams: tuningDict,
                progress: progressBlock,
                previewImage: &preview
            )
        } else {
            ok = SRBridge.processDNGs(
                paths,
                toPath: outURL.path,
                scale: algorithmScale,
                tuningParams: tuningDict,
                progress: progressBlock,
                previewImage: &preview
            )
        }

        capturedRawFrames.removeAll()
        capturedDNGs.removeAll()
        // Free ZSL ring inputs (and non-ZSL frame_*.dng) as soon as the engine is done.
        // Non-ZSL files also live under burstDir; removeBurstDir later is then cheaper.
        for u in inputURLs {
            try? FileManager.default.removeItem(at: u)
        }
        for p in rawInputPaths {
            try? FileManager.default.removeItem(atPath: p)
        }

        // What the engine wrote (read right after the run): the results by label and the mask PNG.
        let outputs = SRBridge.gcam84LastOutputs()
        let offPreview = SRBridge.gcam84LastStressOffPreview()
        // GCam's own kernel values / alignment tile of this shot, for the Settings rows.
        let kernelValues: [Float] = (SRBridge.gcam84LastKernelValues() ?? []).map { $0.floatValue }
        let alignTile = SRBridge.gcam84LastAlignTile()
        DispatchQueue.main.async {
            if kernelValues.count == 4 { self.lastGcamKernelValues = kernelValues }
            if alignTile > 0 { self.lastGcamAlignTile = alignTile }
        }
        var modeLabel: String
        if zoom2x {
            modeLabel = algorithmScale <= 1.01 ? "2x zoom, 3 MP" : "2x zoom, 12 MP"
        } else {
            modeLabel = algorithmScale <= 1.01 ? "1x" : "2x"
        }
        if raisr && exportFormat == .jpg { modeLabel += " + RAISR" }
        if tp.gcam84_align88_grid { modeLabel += " + 88759c3 alignment (rob84s grid)" }
        else if tp.gcam84_align88 { modeLabel += " + 88759c3 alignment" } else if tp.gcam84_prealign { modeLabel += " + global prealign" }
        if tp.gcam84_unblocker_off { modeLabel += " + unblocker off" }
        if tp.gcam84_alg6 { modeLabel += " + Alg.6 robustness" }
        if tp.gcam84_wronski { modeLabel += " + Wronski merge" }
        if ok {
            var results = Self.engineResults(from: outputs)
            if results.isEmpty {
                // An engine that did not list its files: the documented names beside outURL.
                results = Self.legacyEngineResults(outURL: outURL, stress: tp.gcam84_stress)
            }
            var maskURLs: [URL] = []
            for o in outputs where o["kind"] == "mask" {
                if let p = o["path"], !p.isEmpty { maskURLs.append(URL(fileURLWithPath: p)) }
            }
            let job = PhotosSaveJob(results: results, masks: maskURLs, onPreview: preview, offPreview: offPreview,
                                    modeLabel: modeLabel, fileStem: fileStem, isStress: tp.gcam84_stress,
                                    oisSummary: oisNote, finishError: SRBridge.gcam84LastFinishError(),
                                    reportName: SRBridge.gcam84LastReportName())
            saveToPhotos(job, burstDir: burstDir)
        } else {
            // No fallback engine: nothing is saved, the reason is shown (the full text is in the report file).
            removeBurstDir(burstDir)
            self.burstDir = nil
            let why = SRBridge.gcam84LastFailure()
            var message = "GCam 8.4 SABRE could not run: " + Self.shortReason(why.isEmpty ? "unknown error" : why)
            message += Self.reportHint(SRBridge.gcam84LastReportName())
            finish(success: false, message: message)
        }
    }

    /// A robustness-tuning value for the bridge: -1 (= GCam's own value, bit-exact) when it equals its default.
    private static func gcam84Tuned(_ v: Float, _ gcamDefault: Float) -> NSNumber {
        return NSNumber(value: v == gcamDefault ? Float(-1) : v)
    }

    /// The first line(s) of an engine reason, short enough for the status line (the report file has all of it).
    private static func shortReason(_ s: String) -> String {
        let oneLine = s.replacingOccurrences(of: "\n", with: " ")
        if oneLine.count <= 300 { return oneLine }
        return String(oneLine.prefix(300)) + "\u{2026}"
    }

    /// " (details: Files > FuzeFrame > <name>)" for a failure report written to Documents, or "".
    private static func reportHint(_ name: String) -> String {
        if name.isEmpty { return "" }
        return " (details: Files > On My iPhone > FuzeFrame > " + name + ")"
    }

    /// One merged result the engine wrote, by its label ("" = a normal shot, "robustness ON" / "robustness OFF" = the
    /// stress test's two runs): its DNG and, in JPEG mode, its finished JPEG (<stem>.gcam84.jpg).
    private struct EngineResult {
        let label: String
        var dng: URL?
        var jpeg: URL?
    }

    /// Everything saveToPhotos needs about one finished burst.
    private struct PhotosSaveJob {
        let results: [EngineResult]
        let masks: [URL]
        let onPreview: UIImage?
        let offPreview: UIImage?
        let modeLabel: String
        let fileStem: String
        let isStress: Bool
        let oisSummary: String
        let finishError: String
        let reportName: String
    }

    /// One file going to Photos as its own asset, with its original file name there.
    private struct PhotosItem {
        let url: URL
        let isDNG: Bool
        let isTemp: Bool
        let filename: String
        let label: String
    }

    /// SRBridge.gcam84LastOutputs grouped by label (the DNG and the JPEG of the same run), in the engine's save
    /// order, robustness ON before OFF.
    private static func engineResults(from outputs: [[String: String]]) -> [EngineResult] {
        var results: [EngineResult] = []
        for o in outputs {
            guard let path = o["path"], !path.isEmpty else { continue }
            let kind = o["kind"] ?? ""
            guard kind == "dng" || kind == "jpeg" else { continue }
            let label = o["label"] ?? ""
            let url = URL(fileURLWithPath: path)
            var idx = results.firstIndex(where: { $0.label == label }) ?? -1
            if idx < 0 {
                results.append(EngineResult(label: label, dng: nil, jpeg: nil))
                idx = results.count - 1
            }
            if kind == "dng" {
                results[idx].dng = url
            } else {
                results[idx].jpeg = url
            }
        }
        let first = results.filter { $0.label != "robustness OFF" }
        let off = results.filter { $0.label == "robustness OFF" }
        return first + off
    }

    /// The documented output names beside outURL (sabre84_app.h), for an engine that did not list its files.
    private static func legacyEngineResults(outURL: URL, stress: Bool) -> [EngineResult] {
        let base = outURL.deletingPathExtension().path
        var out: [EngineResult] = []
        if stress {
            if let r = existingResult(stem: base + "_stress_robustON", label: "robustness ON") { out.append(r) }
            if let r = existingResult(stem: base + "_stress_robustOFF", label: "robustness OFF") { out.append(r) }
            if !out.isEmpty { return out }
        }
        if let r = existingResult(stem: base, label: "") { out.append(r) }
        return out
    }

    /// <stem>.dng / <stem>.gcam84.jpg if either exists.
    private static func existingResult(stem: String, label: String) -> EngineResult? {
        let fm = FileManager.default
        let dng = URL(fileURLWithPath: stem + ".dng")
        let jpg = URL(fileURLWithPath: stem + ".gcam84.jpg")
        let hasDNG = fm.fileExists(atPath: dng.path)
        let hasJPG = fm.fileExists(atPath: jpg.path)
        if !hasDNG && !hasJPG { return nil }
        return EngineResult(label: label, dng: hasDNG ? dng : nil, jpeg: hasJPG ? jpg : nil)
    }

    /// "_robustness_ON" / "_robustness_OFF" for a stress result's file name, "" for a normal shot.
    private static func filenameSuffix(_ label: String) -> String {
        if label.isEmpty { return "" }
        return "_" + label.replacingOccurrences(of: " ", with: "_")
    }

    /// yyyyMMdd_HHmmss (local time), for the file names in Photos.
    private static func fileTimestamp() -> String {
        let df = DateFormatter()
        df.locale = Locale(identifier: "en_US_POSIX")
        df.dateFormat = "yyyyMMdd_HHmmss"
        return df.string(from: Date())
    }

    /// The status line's OIS note for a burst ("" when OIS was not requested, or for imports).
    private static func oisSummary(state: Int, active: Int, frames: Int, fromZSL: Bool) -> String {
        switch state {
        case 1:
            return "OIS active on \(active)/\(frames) frames"
        case 2:
            return fromZSL ? "OIS not applied (ZSL frames are single captures)"
                           : "OIS during burst not supported on this camera/format"
        default:
            return ""
        }
    }

    /// A JPEG the engine wrote (<stem>.gcam84.jpg), moved to a temporary file with a plain .jpg extension for
    /// Photos. nil when it does not exist or cannot be moved.
    private static func movedToTempJPEG(_ url: URL) -> URL? {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path) else { return nil }
        let tmp = fm.temporaryDirectory.appendingPathComponent("fuzeframe_\(UUID().uuidString).jpg")
        if (try? fm.moveItem(at: url, to: tmp)) != nil { return tmp }
        return nil
    }

    /// "Saved robustness ON + robustness OFF (JPG) · 2x ..." / "Saved GCam 8.4 SABRE replica DNG (1x)", plus the
    /// mask, the OIS note and any JPEG-finishing fallback.
    private static func savedMessage(job: PhotosSaveJob, items: [PhotosItem], masks: Int, notes: [String]) -> String {
        let hasDNG = items.contains { $0.isDNG }
        let hasJPG = items.contains { !$0.isDNG }
        let format = (hasDNG && hasJPG) ? "JPG + DNG" : (hasDNG ? "DNG" : "JPG")
        var message: String
        if job.isStress {
            let labels: [String] = items.map { $0.label.isEmpty ? "output" : $0.label }
            message = "Saved " + labels.joined(separator: " + ") + " (" + format + ") \u{00B7} " + job.modeLabel
            if items.count < 2 { message += " (only one of the two stress results was written)" }
        } else {
            message = "Saved GCam 8.4 SABRE replica " + format + " (" + job.modeLabel + ")"
        }
        if masks > 0 { message += " + robustness mask" }
        if !job.oisSummary.isEmpty { message += " \u{00B7} " + job.oisSummary }
        for n in notes { message += " \u{2014} " + n }
        if !notes.isEmpty { message += reportHint(job.reportName) }
        return message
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

    /// Saves the burst to Photos in the chosen format, every file as its own asset with a clear original file name:
    /// a normal shot FuzeFrame_<yyyyMMdd_HHmmss>[_zoom2x].dng / .jpg; with the stress test BOTH merged results,
    /// ..._robustness_ON.<ext> and ..._robustness_OFF.<ext> (JPG: each run's finished JPEG, or that run's DNG if its
    /// finishing failed); the robustness mask ..._robustness_mask.png. Publishes the thumbnail (the robustness-ON
    /// result) and, after a stress shot, both previews for the in-app ON / OFF comparison.
    private func saveToPhotos(_ job: PhotosSaveJob, burstDir: URL?) {
        let format = exportFormat
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    self.lastThumbnail = job.onPreview
                    self.lastStressPreviews = []
                    self.finish(success: false,
                                message: "Grant Photos access to save captures")
                }
                self.removeBurstDir(burstDir)
                self.burstDir = nil
                return
            }

            let fm = FileManager.default
            var items: [PhotosItem] = []
            var previews: [StressPreview] = []
            var notes: [String] = []
            var firstThumb: UIImage? = job.onPreview
            for r in job.results {
                // In-app thumbnail: the engine's preview of that run (= its DNG's embedded preview), or decoded back
                // from the JPEG that is actually saved.
                let enginePreview: UIImage? = (r.label == "robustness OFF") ? job.offPreview : job.onPreview
                var thumb: UIImage? = enginePreview
                var item: PhotosItem?
                let name = job.fileStem + Self.filenameSuffix(r.label)
                if format == .jpg, let jpg = r.jpeg, let tmp = Self.movedToTempJPEG(jpg) {
                    thumb = Self.thumbnailImage(fromFile: tmp, maxSide: 1600) ?? enginePreview
                    item = PhotosItem(url: tmp, isDNG: false, isTemp: true, filename: name + ".jpg", label: r.label)
                } else if let dng = r.dng, fm.fileExists(atPath: dng.path) {
                    item = PhotosItem(url: dng, isDNG: true, isTemp: false, filename: name + ".dng", label: r.label)
                    if format == .jpg {
                        let who = r.label.isEmpty ? "" : r.label + ": "
                        let reason = job.finishError.isEmpty ? "no JPEG was written" : Self.shortReason(job.finishError)
                        notes.append(who + "JPEG finishing failed (" + reason + "); saved the SABRE DNG instead")
                    }
                }
                guard let saved = item else { continue }
                items.append(saved)
                if items.count == 1 { firstThumb = thumb }
                if job.isStress, let t = thumb {
                    previews.append(StressPreview(id: previews.count, label: r.label, image: t))
                }
            }
            guard !items.isEmpty else {
                DispatchQueue.main.async {
                    self.finish(success: false,
                                message: "GCam 8.4 SABRE ran but no output file was found" + Self.reportHint(job.reportName))
                }
                self.removeBurstDir(burstDir)
                self.burstDir = nil
                return
            }

            // The mask PNG (GCam's accumulated robustness mask): copied to a temporary file, its own asset.
            var maskItems: [PhotosItem] = []
            for mask in job.masks where fm.fileExists(atPath: mask.path) {
                let tmp = fm.temporaryDirectory.appendingPathComponent("fuzeframe_mask_\(UUID().uuidString).png")
                guard (try? fm.copyItem(at: mask, to: tmp)) != nil else { continue }
                let n = maskItems.isEmpty ? "" : "_\(maskItems.count + 1)"
                maskItems.append(PhotosItem(url: tmp, isDNG: false, isTemp: true,
                                            filename: job.fileStem + "_robustness_mask" + n + ".png", label: "mask"))
            }

            let saveItems = items
            let saveMasks = maskItems
            let saveNotes = notes
            let finalThumb = firstThumb
            let finalPreviews = previews
            PHPhotoLibrary.shared().performChanges({
                for it in saveItems {
                    // A fresh request and options per file: each is its own asset. Move rather than copy: these are
                    // our own temporary / burst-directory files, deleted right after anyway.
                    let opts = PHAssetResourceCreationOptions()
                    opts.shouldMoveFile = true
                    opts.originalFilename = it.filename
                    opts.uniformTypeIdentifier = it.isDNG ? "com.adobe.raw-image" : "public.jpeg"
                    let req = PHAssetCreationRequest.forAsset()
                    req.addResource(with: .photo, fileURL: it.url, options: opts)
                }
                for m in saveMasks {
                    let mopts = PHAssetResourceCreationOptions()
                    mopts.shouldMoveFile = false
                    mopts.originalFilename = m.filename
                    let mreq = PHAssetCreationRequest.forAsset()
                    mreq.addResource(with: .photo, fileURL: m.url, options: mopts)
                }
            }, completionHandler: { success, _ in
                for it in saveItems where it.isTemp { try? FileManager.default.removeItem(at: it.url) }
                for m in saveMasks { try? FileManager.default.removeItem(at: m.url) }
                var message = "Could not save to Photos"
                if success {
                    message = Self.savedMessage(job: job, items: saveItems, masks: saveMasks.count, notes: saveNotes)
                }
                DispatchQueue.main.async {
                    self.lastThumbnail = finalThumb
                    self.lastStressPreviews = success ? finalPreviews : []
                    self.finish(success: success, message: message)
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
            self.statusText = message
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
        // a photo that arrives after the burst ended (watchdog) must not touch the frames being merged
        guard captureKind == .burst else { return }
        sessionQueue.async { if self.captureKind == .burst { self.armBurstWatchdog() } }

        if let error = error {
            abortBurst("Capture error: \(error.localizedDescription)")
            return
        }

        var storedFrame = false
        var droppedFrame = false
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
                        // One unreadable frame no longer throws the whole burst away (it used to abort with "RAW
                        // pixel buffer unavailable"): up to two replacement captures per burst, then the burst
                        // continues with one frame fewer; processBurst still needs two frames and then reports why.
                        try? FileManager.default.removeItem(at: rawURL)
                        burstFrameFailure = lastRawFrameFailure
                        NSLog("%@", "FuzeFrame burst: frame \(capturesProcessed + 1) unreadable: \(lastRawFrameFailure)")
                        let shown = "Frame \(capturesProcessed + 1) unreadable: \(lastRawFrameFailure)"
                        DispatchQueue.main.async { self.statusText = shown }
                        if directRawRetries < 2 {
                            directRawRetries += 1
                            capturesRequested -= 1   // didFinishCaptureFor requests a replacement frame
                        } else {
                            currentBurstTotal -= 1
                            droppedFrame = true
                        }
                        return
                    }
                    capturedRawFrames.append(rawFrame)
                    storedFrame = true
                case .dngFallback:
                    storedFrame = appendDNGPhoto(photo, to: dir)
                }
            }
            if !storedFrame {
                // a dropped frame can be the one that completes the (now shorter) burst
                if droppedFrame && capturesProcessed >= currentBurstTotal {
                    sessionQueue.async { self.burstWatchdog?.cancel(); self.burstWatchdog = nil }
                    unlockAfterBurst()
                    captureKind = .none
                    processingQueue.async { self.processBurst() }
                }
                return
            }
        }

        if pendingBurstPreview == nil, let pb = photo.previewPixelBuffer {
            let ci = CIImage(cvPixelBuffer: pb)
            if let cg = Self.thumbCIContext.createCGImage(ci, from: ci.extent) {
                pendingBurstPreview = UIImage(cgImage: cg, scale: 1,
                                              orientation: cameraSelection == .front ? .leftMirrored : .right)
            }
        }
        capturesProcessed += 1
        // OIS during burst: what the camera reports for this photo (AVCapturePhoto.lensStabilizationStatus; .active
        // only for a bracket element that was really stabilized).
        if burstOISBrackets && photo.lensStabilizationStatus == .active { oisActiveFrames += 1 }
        let frac = Double(capturesProcessed) / Double(max(1, currentBurstTotal))
        let previewNow = capturesProcessed == currentBurstTotal ? pendingBurstPreview : nil
        DispatchQueue.main.async {
            self.progress = Float(self.capturesProcessed) / Float(self.currentBurstTotal) * 0.15
            self.captureFraction = frac
            if let p = previewNow { self.burstPreviewThumb = p }
        }

        if capturesProcessed == currentBurstTotal {
            sessionQueue.async { self.burstWatchdog?.cancel(); self.burstWatchdog = nil }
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
