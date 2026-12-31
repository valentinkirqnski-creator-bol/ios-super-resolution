import AVFoundation
import Photos
import UIKit
import SwiftUI
import Combine
import ImageIO
import UniformTypeIdentifiers
import AudioToolbox
import CoreMotion
import os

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

/// The settings the merge engine and the JPG finish read, sent to the bridge as the tuning dictionary
/// (CameraModel.makeTuningDict). Every burst goes through the one merge engine, RCam 6.1 MFM.
struct TuningParams: Equatable, Codable {
    /// RCam 6.1 Merge (tuning "rcam61", Config::rcam61_enabled): off = the output is the base frame alone through the
    /// same engine, nothing merged. Default on.
    var rcam61: Bool = true
    /// Save Robustness Mask: the engine's accumulated robustness mask (<stem>_robustness_fraction_of_frames_merged.png,
    /// whichever merge ran) is saved to Photos as a JPEG next to the photo. Default off.
    var robustness_save_mask: Bool = false
    /// Save Reference Frame (tuning "rcam61_save_reference"): also <stem>_reference.dng, the base frame alone through
    /// the same engine and settings, saved as its own Photos asset. Default off.
    var rcam61_save_reference: Bool = false
    /// Tile Grid Offset (tuning "rcam61_grid_offset"): each frame's alignment tile grid is shifted by its own offset;
    /// off = the reference behaviour. Default off.
    var rcam61_grid_offset: Bool = false
    /// Separate Frame 1 and 3 Grids (tuning "rcam61_grid_offset_fix3"): with Tile Grid Offset on, frame 3's tile grid
    /// moves from +4 to -3 alignment pixels vertically so it no longer shares frame 1's grid rows. Default off.
    var rcam61_grid_offset_fix3: Bool = false
    /// Centred Flow Lookup (tuning "rcam61_centred_lookup"): every flow lookup (rejection and merge) takes the alignment
    /// tile whose centre is nearest the pixel; off = the reference lookup, which drifts up to 4 alignment pixels toward
    /// the frame edges. Default off.
    var rcam61_centred_lookup: Bool = false
    /// Sharpest Reference Frame (tuning "rcam61_sharp_base"): the sharpest of the burst's first 4 frames is the reference
    /// (merge, Save Reference Frame, metadata, 8.4 finishing). Off = the first frame. Default off.
    var rcam61_sharp_base: Bool = false
    /// Global Pre-Alignment (tuning "rcam61_prealign"): one shift + roll per frame, found on a small copy, before the tile
    /// aligner. Off = the reference. Default off.
    var rcam61_prealign: Bool = false
    /// Rigid Flow (tuning "rcam61_rigid_flow"): the last alignment stage also finds each tile's rotation; rejection and
    /// both merges use the tile's motion at every pixel. Off = one translation per tile, the reference. Default off.
    var rcam61_rigid_flow: Bool = false
    /// Robustness Off (tuning "rcam61_robustness_off"): no rejection, every comparison frame merged with full weight
    /// wherever it covers the output, whichever merge runs. Default off.
    var rcam61_robustness_off: Bool = false
    /// Learned Robustness (tuning "rcam61_learned_rob"): a small network decides what is merged instead of the RCam 6.1
    /// robustness. Wronski or SR Merge only. Default off.
    var rcam61_learned_rob: Bool = false
    /// Green Difference Impact (tuning "rcam61_green_impact", 0 ... 20): the robustness guide's blend toward green-only
    /// luma where the two greens of a Bayer quad differ. Default 10 = the reference value.
    var rcam61_green_impact: Float = 10
    /// Wronski Merge (tuning "rcam61_hhsr_merge"): the merge alone becomes the Wronski kernel merge (k_detail 0.17,
    /// k_denoise 1.0 by default, k_stretch 3, k_shrink 1); alignment and robustness stay RCam 6.1's, its base merge and denoise passes
    /// are skipped. Default off.
    var rcam61_hhsr_merge: Bool = false
    /// SR Merge (tuning "rcam61_sr_merge"): the merge alone becomes a least-squares merge on the 2x grid, in place of the RCam
    /// 6.1 or the Wronski merge. 2x output only. Default off.
    var rcam61_sr_merge: Bool = false
    /// RCam 7.1 Merge (tuning "rcam71_merge"): the whole 7.1 merge (alignment, robustness, merge, resolve) instead of RCam
    /// 6.1's, for normal photos and imports; needs the imported 7.1 library. Default off.
    var rcam71_merge: Bool = false
    /// The same for Night mode and Astrophotography, independent of rcam71_merge (nightTuningDict). Default on; without the
    /// 7.1 library RCam 6.1 merges them.
    var rcam71_merge_night: Bool = true
    /// Rigid Flow for every RCam 7.1 merge (tuning "rcam71_rigid_flow"): each tile rotates as well as shifts. Default off
    /// = 7.1's own alignment.
    var rcam71_rigid_flow: Bool = false
    /// RCam 9.8 Resolve (tuning "rcam61_resolve"): 9.8's resolve after the merge (RCam 6.1 or Wronski), only where 3 frames
    /// or fewer were merged, blended out up to 4. Default off.
    var rcam61_resolve: Bool = false
    /// Few-Frame Clean-Up (tuning "rcam61_few_frame"): a small network over the final merged image, only where the reference
    /// alone or few frames were merged. Wronski Merge at 2x output only. Default off.
    var rcam61_few_frame: Bool = false
    /// Clean Up Whole Photo (tuning "rcam61_few_frame_all"): the Few-Frame Clean-Up works on every pixel, however many
    /// frames were merged there. Default off.
    var rcam61_few_frame_all: Bool = false
    /// Wronski Merge k_detail (tuning "rcam61_wr_k_detail", 0.05 ... 0.40, default 0.17) and k_denoise
    /// (tuning "rcam61_wr_k_denoise", 0 ... 4, default 1.0): the merge kernel size. Used only with Wronski Merge.
    var rcam61_wr_k_detail: Float = 0.17
    var rcam61_wr_k_denoise: Float = 1.0
    /// Wider Reference Kernel (tuning "rcam61_wr_ref_kernel"): where fewer than 4 frames were merged, the reference's kernel is
    /// about 1.8 times wider, as in RCam 6.1's own merge. Used only with Wronski Merge.
    var rcam61_wr_ref_kernel: Bool = false
    // JPG Look (core/photo_look.cpp), the render behind the JPG export and the DNG's Photos preview (Settings > JPG
    // Look). Exposure in stops, applied before the lifted shadows and pulled-down highlights.
    var look_exposure: Float = -1.0
    /// Correct Dark Corners: brighten the corners the lens leaves dark. iPhone 15 main camera only.
    var look_corners: Bool = true
    /// RCam 8.4 Finishing (Settings > RCam 8.4 Finishing): with the 8.4 library imported and JPG export, every JPEG is
    /// made by our reproduction of the 8.4 finishing (with its noise reduction) from the merged DNG instead of the JPG Look. Default off.
    var rcam84_finish: Bool = false
    /// RAISR Upscale (tuning "rcam84_raisr"): the 8.4 finishing's own upscaler makes its JPEG twice as wide and high,
    /// up to 48 MP. Default off.
    var rcam84_raisr: Bool = false
    /// RCam 7.1 Night Finishing (Settings): the same with the 7.1.015 library and its night finishing (own white balance,
    /// lifted shadows, sky treatment). Takes the place of the 8.4 finishing when both are on. Default off.
    var rcam71_finish: Bool = false
    /// Its look (1 = the finishing's own): vibrance (pale colours gain most), contrast around mid-grey, and the
    /// strength of its noise reduction.
    var night71_vibrance: Float = 1.0
    var night71_contrast: Float = 1.12
    var night71_nr: Float = 1.0
    /// Brightness of the mid-tones (1 = the finishing's own) and extra sharpening of fine detail (0 = none).
    var night71_brightness: Float = 1.15
    var night71_sharpness: Float = 0.8
    /// Pixel Colours: the finishing's own white balance and colour matrix, converted for this camera, instead of the
    /// camera's white balance and matrix. 0 = the camera's, 1 = fully.
    var night71_pixel_colours: Float = 0.6
    /// Stronger noise reduction only where few frames were merged (something moved); needs the 7.1 merge.
    var night71_area_nr: Bool = true
    /// Night mode and Astrophotography: hot pixels are taken out of the frames before the merge.
    var hot_pixels: Bool = true

    /// App defaults — also applied by the settings Reset button.
    static let appDefaults = TuningParams()

    enum CodingKeys: String, CodingKey {
        case rcam61_wr_ref_kernel
        case rcam61, rcam61_save_reference, rcam61_grid_offset, rcam61_grid_offset_fix3, rcam61_centred_lookup, rcam61_sharp_base, rcam61_sr_merge, rcam61_resolve, rcam61_few_frame, rcam61_few_frame_all, rcam61_prealign, rcam61_rigid_flow, rcam61_robustness_off, rcam61_learned_rob, rcam61_green_impact, rcam61_hhsr_merge, rcam61_wr_k_detail, rcam61_wr_k_denoise
        case robustness_save_mask
        case look_exposure, look_corners
        case rcam84_finish, rcam84_raisr, rcam71_finish, rcam71_merge, rcam71_merge_night, rcam71_rigid_flow
        case night71_vibrance, night71_contrast, night71_nr, night71_brightness, night71_sharpness, night71_pixel_colours, night71_area_nr, hot_pixels
    }

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rcam61 = try c.decodeIfPresent(Bool.self, forKey: .rcam61) ?? rcam61
        rcam61_save_reference = try c.decodeIfPresent(Bool.self, forKey: .rcam61_save_reference) ?? rcam61_save_reference
        rcam61_grid_offset = try c.decodeIfPresent(Bool.self, forKey: .rcam61_grid_offset) ?? rcam61_grid_offset
        rcam61_grid_offset_fix3 = try c.decodeIfPresent(Bool.self, forKey: .rcam61_grid_offset_fix3) ?? rcam61_grid_offset_fix3
        rcam61_centred_lookup = try c.decodeIfPresent(Bool.self, forKey: .rcam61_centred_lookup) ?? rcam61_centred_lookup
        rcam61_sharp_base = try c.decodeIfPresent(Bool.self, forKey: .rcam61_sharp_base) ?? rcam61_sharp_base
        rcam61_prealign = try c.decodeIfPresent(Bool.self, forKey: .rcam61_prealign) ?? rcam61_prealign
        rcam61_rigid_flow = try c.decodeIfPresent(Bool.self, forKey: .rcam61_rigid_flow) ?? rcam61_rigid_flow
        rcam61_robustness_off = try c.decodeIfPresent(Bool.self, forKey: .rcam61_robustness_off) ?? rcam61_robustness_off
        rcam61_learned_rob = try c.decodeIfPresent(Bool.self, forKey: .rcam61_learned_rob) ?? rcam61_learned_rob
        rcam61_green_impact = try c.decodeIfPresent(Float.self, forKey: .rcam61_green_impact) ?? rcam61_green_impact
        rcam61_sr_merge = try c.decodeIfPresent(Bool.self, forKey: .rcam61_sr_merge) ?? rcam61_sr_merge
        rcam61_resolve = try c.decodeIfPresent(Bool.self, forKey: .rcam61_resolve) ?? rcam61_resolve
        rcam61_few_frame = try c.decodeIfPresent(Bool.self, forKey: .rcam61_few_frame) ?? rcam61_few_frame
        rcam61_few_frame_all = try c.decodeIfPresent(Bool.self, forKey: .rcam61_few_frame_all) ?? rcam61_few_frame_all
        rcam61_hhsr_merge = try c.decodeIfPresent(Bool.self, forKey: .rcam61_hhsr_merge) ?? rcam61_hhsr_merge
        rcam61_wr_k_detail = try c.decodeIfPresent(Float.self, forKey: .rcam61_wr_k_detail) ?? rcam61_wr_k_detail
        rcam61_wr_ref_kernel = try c.decodeIfPresent(Bool.self, forKey: .rcam61_wr_ref_kernel) ?? rcam61_wr_ref_kernel
        rcam61_wr_k_denoise = try c.decodeIfPresent(Float.self, forKey: .rcam61_wr_k_denoise) ?? rcam61_wr_k_denoise
        robustness_save_mask = try c.decodeIfPresent(Bool.self, forKey: .robustness_save_mask) ?? robustness_save_mask
        look_exposure = try c.decodeIfPresent(Float.self, forKey: .look_exposure) ?? look_exposure
        look_corners = try c.decodeIfPresent(Bool.self, forKey: .look_corners) ?? look_corners
        rcam84_finish = try c.decodeIfPresent(Bool.self, forKey: .rcam84_finish) ?? rcam84_finish
        rcam84_raisr = try c.decodeIfPresent(Bool.self, forKey: .rcam84_raisr) ?? rcam84_raisr
        rcam71_finish = try c.decodeIfPresent(Bool.self, forKey: .rcam71_finish) ?? rcam71_finish
        rcam71_merge = try c.decodeIfPresent(Bool.self, forKey: .rcam71_merge) ?? rcam71_merge
        rcam71_merge_night = try c.decodeIfPresent(Bool.self, forKey: .rcam71_merge_night) ?? rcam71_merge_night
        rcam71_rigid_flow = try c.decodeIfPresent(Bool.self, forKey: .rcam71_rigid_flow) ?? rcam71_rigid_flow
        night71_vibrance = try c.decodeIfPresent(Float.self, forKey: .night71_vibrance) ?? night71_vibrance
        night71_contrast = try c.decodeIfPresent(Float.self, forKey: .night71_contrast) ?? night71_contrast
        night71_nr = try c.decodeIfPresent(Float.self, forKey: .night71_nr) ?? night71_nr
        night71_brightness = try c.decodeIfPresent(Float.self, forKey: .night71_brightness) ?? night71_brightness
        night71_sharpness = try c.decodeIfPresent(Float.self, forKey: .night71_sharpness) ?? night71_sharpness
        night71_pixel_colours = try c.decodeIfPresent(Float.self, forKey: .night71_pixel_colours) ?? night71_pixel_colours
        night71_area_nr = try c.decodeIfPresent(Bool.self, forKey: .night71_area_nr) ?? night71_area_nr
        hot_pixels = try c.decodeIfPresent(Bool.self, forKey: .hot_pixels) ?? hot_pixels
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
    /// Settings > RCam 8.4 Finishing: the imported 8.4 library's file is present, and its status line (md5 checked).
    @Published var rcam84LibraryInstalled: Bool = SRBridge.rcam84LibraryInstalled()
    @Published var rcam84LibraryStatus: String = ""
    @Published var rcam71LibraryInstalled: Bool = SRBridge.rcam71LibraryInstalled() {
        didSet { if oldValue != rcam71LibraryInstalled { updateAstroHint() } }
    }
    @Published var rcam71LibraryStatus: String = ""
    /// Zero Shutter Lag (Settings): while the viewfinder runs, RAW frames are taken continuously into a buffer in memory
    /// and the shutter merges the ones from just before the press, the newest as the reference. Persisted; default off.
    @Published var zslEnabled: Bool = UserDefaults.standard.bool(forKey: "ZSLEnabled") {
        didSet {
            UserDefaults.standard.set(zslEnabled, forKey: "ZSLEnabled")
            publishZSLMode()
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
    // MARK: Astrophotography

    /// Astrophotography mode: the shutter starts a long tripod capture (long exposures for up to `astroTotalSeconds`,
    /// at most SRBridge.maxMergeFrames() frames), merged by the burst engine when the capture ends; a second tap stops
    /// it early and saves what was captured.
    /// Persisted; default off.
    @Published var astroEnabled: Bool = UserDefaults.standard.bool(forKey: "AstroMode") {
        didSet {
            UserDefaults.standard.set(astroEnabled, forKey: "AstroMode")
            if astroEnabled && nightEnabled { nightEnabled = false }
            updateNightMotion()
            updateAstroHint()
            publishZSLMode()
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
    /// Astro shots the way RCam 7.1 takes them (captureAstro71): its planner decides everything, up to 15 frames of 16 s,
    /// each added up from exposures the phone can take. Needs the 7.1 library. Persisted; default on.
    @Published var astroLike71: Bool = UserDefaults.standard.object(forKey: "AstroLike71") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(astroLike71, forKey: "AstroLike71")
            updateAstroHint()
        }
    }
    /// What the shutter will do now in astro mode ("" = nothing to say).
    @Published var astroHint = ""
    private var astroHintTimer: Timer?
    /// The long frames of the running shot (nil: frames are taken as they are), only used under astroStackLock.
    private var astroStack: SRAstroStack?
    private var astroStackLong = 0          // long frames finished
    private let astroStackLock = NSLock()
    /// The running or last shot is one of captureAstro71: its JPEG is 7.1's own.
    private var astroShot71 = false
    private var astroPlanNote = ""
    /// Astrophotography: every frame at the camera's longest shutter (capped at the total time) and its highest ISO,
    /// instead of the metered exposure (Settings > Astrophotography, key "AstroMaxAll"). Default off.
    @Published var astroMaxAll: Bool = UserDefaults.standard.bool(forKey: "AstroMaxAll") {
        didSet { UserDefaults.standard.set(astroMaxAll, forKey: "AstroMaxAll") }
    }
    /// Optical image stabilization during astro shots (Settings). Persisted; default ON.
    @Published var astroOIS: Bool = UserDefaults.standard.object(forKey: "AstroOIS") as? Bool ?? true {
        didSet { UserDefaults.standard.set(astroOIS, forKey: "AstroOIS") }
    }
    /// Upper bound on the frames an astro / Night mode shot takes: the most the merge engine merges
    /// (SRBridge.maxMergeFrames(), the first frames of a burst); more would only fill the disk.
    static var streamMaxFrames: Int { max(2, SRBridge.maxMergeFrames()) }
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
    // Handed from the capture callbacks to the merge, which starts when the capture ends (guarded by astroCond).
    private let astroCond = NSCondition()
    private var astroFrames: [Int: [String: Any]] = [:]
    private var astroDelivered = 0
    private var astroEnded = false

    // MARK: Night mode

    /// Night mode: the shutter takes a night shot planned by the lowlight planner (core/night/night_plan.h: it picks
    /// the frame count, the exposure time and the ISO from the camera's metering and the gyro), captured with the astro
    /// capture machinery and merged by the burst engine when the capture ends. Persisted; default off. Night mode and
    /// Astrophotography exclude each other.
    @Published var nightEnabled: Bool = UserDefaults.standard.bool(forKey: "NightMode") {
        didSet {
            UserDefaults.standard.set(nightEnabled, forKey: "NightMode")
            if nightEnabled && astroEnabled { astroEnabled = false }
            updateNightMotion()
            publishZSLMode()
        }
    }
    /// Optical image stabilization during Night mode shots (Settings). Persisted; default ON.
    /// Focus once right before a Night mode shot (nightFocus).
    @Published var nightFocusRun: Bool = UserDefaults.standard.object(forKey: "NightFocusRun") as? Bool ?? true {
        didSet { UserDefaults.standard.set(nightFocusRun, forKey: "NightFocusRun") }
    }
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
    /// The running Night mode shot is a tripod shot (long frames): the shutter shows an X and a tap stops it.
    @Published var nightTripodShot = false
    /// The plan of the last Night mode shot, for the debug log. Set before its merge starts.
    private var nightPlanNote = ""
    /// The running metering photo's delegate (AVFoundation keeps none itself). sessionQueue only.
    private var nightMeterPhoto: AVCapturePhotoCaptureDelegate?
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
    // The last 2 s; x, y, z = the rotation rate, w = its size (rad/s).
    private var nightGyroSamples: [(t: TimeInterval, x: Double, y: Double, z: Double, w: Double)] = []

    @Published var zslBufferReady = 0
    /// Why the zero-shutter-lag buffer is not filling (empty = it is).
    @Published var zslNote = ""
    @Published var tuningParams: TuningParams = {
        // Bump when app defaults change so existing installs pick up the new preset once.
        let defaultsVersion = 13
        let verKey = "TuningParamsDefaultsVersion"
        if UserDefaults.standard.integer(forKey: verKey) < defaultsVersion {
            UserDefaults.standard.set(defaultsVersion, forKey: verKey)
            // A fresh preset already has Save Robustness Mask off: the one-time switch-off below must not undo a
            // choice made from here on.
            UserDefaults.standard.set(true, forKey: "TuningParamsSaveMaskOffOnce")
            UserDefaults.standard.set(true, forKey: "TuningParamsRcam84FinishOffOnce")
            let params = TuningParams.appDefaults
            if let data = try? JSONEncoder().encode(params) {
                UserDefaults.standard.set(data, forKey: "TuningParams")
            }
            return params
        }
        if let data = UserDefaults.standard.data(forKey: "TuningParams"),
           var params = try? JSONDecoder().decode(TuningParams.self, from: data) {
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
            // Pixel Colours are stronger by themselves: the old default vibrance (1.4) goes to 1 once; another value stays.
            let night71VibranceKey = "TuningParamsNight71VibranceOnce"
            if !UserDefaults.standard.bool(forKey: night71VibranceKey) {
                UserDefaults.standard.set(true, forKey: night71VibranceKey)
                if abs(params.night71_vibrance - 1.4) < 0.001 {
                    params.night71_vibrance = 1.0
                    if let repaired = try? JSONEncoder().encode(params) {
                        UserDefaults.standard.set(repaired, forKey: "TuningParams")
                    }
                }
            }
            // The 7.1 night finishing now knows how many frames were merged, so its own noise reduction is right again.
            // The old default (0.6) only made up for that: set it to 1 once; another value was chosen and stays.
            let night71NoiseKey = "TuningParamsNight71NoiseOnce"
            if !UserDefaults.standard.bool(forKey: night71NoiseKey) {
                UserDefaults.standard.set(true, forKey: night71NoiseKey)
                if abs(params.night71_nr - 0.6) < 0.001 {
                    params.night71_nr = 1.0
                    if let repaired = try? JSONEncoder().encode(params) {
                        UserDefaults.standard.set(repaired, forKey: "TuningParams")
                    }
                }
            }
            // RCam 8.4 Finishing used to be on by default, and it takes the place of the JPG Look. Switch it off once,
            // and only it; turning it on afterwards sticks.
            let finishOffKey = "TuningParamsRcam84FinishOffOnce"
            if !UserDefaults.standard.bool(forKey: finishOffKey) {
                UserDefaults.standard.set(true, forKey: finishOffKey)
                if params.rcam84_finish {
                    params.rcam84_finish = false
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

    /// Upper bound on the burst length (the frame-count control).
    var effectiveMaxFrameCount: Int { Self.maxFrameCount }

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
        var cropPlace: (sw: Int, sh: Int, x0: Int, y0: Int)?   // the crop on the sensor (RCam 8.4 Finishing's base frame)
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
            cropPlace = (width, height, x0, y0)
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
        if let p = cropPlace {
            frame["sensorWidth"] = NSNumber(value: p.sw)
            frame["sensorHeight"] = NSNumber(value: p.sh)
            frame["cropX0"] = NSNumber(value: p.x0)
            frame["cropY0"] = NSNumber(value: p.y0)
        }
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
        NotificationCenter.default.addObserver(
            self, selector: #selector(dropZSLOnMemoryWarning),
            name: UIApplication.didReceiveMemoryWarningNotification, object: nil)
        updateNightMotion()
        updateAstroHint()
        publishZSLMode()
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

    private enum CaptureKind { case none, burst, astro }
    private enum BurstInputMode { case undecided, directRaw, dngFallback }
    private var captureKind: CaptureKind = .none
    private var burstInputMode: BurstInputMode = .undecided
    // Zero Shutter Lag (session queue, except the request table).
    /// One buffered frame, in memory: the direct RAW dictionary, or the DNG file's bytes when that is unavailable.
    private struct ZSLFrame {
        var raw: [String: Any]?
        var dng: Data?
        var time: Double        // exposure time stamp, host clock seconds
        var exposure: Double    // shutter x ISO (0 = unknown)
        var crop: Int           // the 2x mode crop it was stored with
    }
    /// The oldest a frame may be at the shutter press, and the newest frame's limit (else a normal burst is taken).
    private static let zslWindow: Double = 3.0
    private static let zslNewestLimit: Double = 1.0
    private var zslWanted = false
    private var zslCapturing = false
    private var zslRequestedAt: Double = 0
    private var zslRetryPending = false
    /// True while a burst is capturing/processing: nothing is buffered.
    private var zslPausedForPipeline = false
    private var zslRing: [ZSLFrame] = []        // oldest first
    /// Raised when the buffer is dropped: a frame requested before that (another lens, ...) is not stored.
    private var zslGeneration = 0
    /// The buffer's own capture requests -> their generation. Photos are routed by request, so a buffer frame in flight
    /// at the shutter press never enters a burst.
    private var zslRequests: [Int64: Int] = [:]
    private let zslRequestLock = NSLock()
    /// How the running shot was captured, for the debug log.
    private var captureNote = ""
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
            if !active { self.dropZSLFrames() }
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
            if suspended { self.dropZSLFrames() }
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
    /// super-resolution output in DNG, and 8-frame bursts. The user can
    /// still switch any of them during the session; the next launch starts here again.
    func ensureCaptureDefaultsOnLaunch() {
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

    // MARK: - Zero Shutter Lag

    /// Host clock seconds, the clock of AVCapturePhoto.timestamp.
    private static func hostSeconds() -> Double {
        CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
    }

    /// Main thread: hands the mode to the session queue. Night mode and Astrophotography plan their own frames, so the
    /// buffer rests while one of them is on.
    private func publishZSLMode() {
        let on = zslEnabled && !astroEnabled && !nightEnabled
        sessionQueue.async {
            self.zslWanted = on
            self.applyZSLMode()
        }
    }

    private func applyZSLMode() {
        let run = zslWanted && !zslPausedForPipeline
        setSystemZSL(run)
        if !zslWanted { dropZSLFrames() }
        if run { scheduleNextZSL() }
    }

    private func setSystemZSL(_ on: Bool) {
        if #available(iOS 17.0, *) {
            guard photoOutput.isZeroShutterLagSupported, photoOutput.isZeroShutterLagEnabled != on else { return }
            photoOutput.isZeroShutterLagEnabled = on
        }
    }

    /// Stops the buffer for the whole capture + merge. What it holds stays for the shutter to take.
    private func pauseZSLForProcessing() {
        zslPausedForPipeline = true
        setSystemZSL(false)
    }

    /// Buffers again only after capture + merge (+ Photos save) fully finish.
    private func resumeZSLAfterProcessing() {
        zslPausedForPipeline = false
        pipelineBusy = false
        captureKind = .none
        applyZSLMode()
    }

    /// Empties the buffer; frames still in flight are not stored either.
    private func dropZSLFrames() {
        zslGeneration += 1
        zslRing.removeAll()
        publishZSLCount()
    }

    @objc private func dropZSLOnMemoryWarning() {
        sessionQueue.async { self.dropZSLFrames() }
    }

    private func publishZSLCount() {
        let n = zslRing.count
        DispatchQueue.main.async { if self.zslBufferReady != n { self.zslBufferReady = n } }
    }

    private func publishZSLNote(_ note: String) {
        DispatchQueue.main.async { if self.zslNote != note { self.zslNote = note } }
    }

    /// Every buffered frame is a photo request, and iOS plays the shutter sound for each unless it can be suppressed
    /// (iOS 18+, not in every region).
    private var zslIsSilent: Bool {
        if #available(iOS 18.0, *) { return photoOutput.isShutterSoundSuppressionSupported }
        return false
    }

    private func scheduleNextZSL(after delay: Double = 0) {
        guard zslWanted, !zslPausedForPipeline else { return }
        guard delay > 0 else {
            sessionQueue.async { self.pumpZSL() }
            return
        }
        guard !zslRetryPending else { return }
        zslRetryPending = true
        sessionQueue.asyncAfter(deadline: .now() + delay) {
            self.zslRetryPending = false
            self.pumpZSL()
        }
    }

    /// Requests the next buffer frame, one at a time (didFinishCaptureFor asks for the one after).
    private func pumpZSL() {
        guard zslWanted, isAppActive, !previewSuspended, session.isRunning,
              !pipelineBusy, !zslPausedForPipeline else { return }
        let now = Self.hostSeconds()
        // A request whose end never came (an interrupted session) must not stop the buffer for good.
        if zslCapturing && now - zslRequestedAt < 5 { return }
        guard zslIsSilent else {
            publishZSLNote("Not available: this iPhone (or region) would play the shutter sound for every buffered frame. Normal bursts are taken.")
            return
        }
        if ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue {
            dropZSLFrames()
            publishZSLNote("Paused: the iPhone is hot. Normal bursts are taken.")
            scheduleNextZSL(after: 5)
            return
        }
        guard let format = cachedRawPixelFormat ?? photoOutput.availableRawPhotoPixelFormatTypes.first else {
            scheduleNextZSL(after: 1)
            return
        }
        cachedRawPixelFormat = format
        let settings = makeRawSettings(format)
        zslRequestLock.lock()
        zslRequests[settings.uniqueID] = zslGeneration
        zslRequestLock.unlock()
        zslCapturing = true
        zslRequestedAt = now
        if let why = SRBridge.capturePhotoCatchingException(photoOutput, settings: settings, delegate: self) {
            _ = takeZSLRequest(settings.uniqueID)
            zslCapturing = false
            publishZSLNote("Paused: \(why)")
            scheduleNextZSL(after: 1)
            return
        }
        publishZSLNote("")
    }

    /// The generation of a buffer request; nil for any other photo.
    private func zslRequestGeneration(_ id: Int64) -> Int? {
        zslRequestLock.lock()
        defer { zslRequestLock.unlock() }
        return zslRequests[id]
    }

    /// Removes a finished request (didFinishCaptureFor); true if it was the buffer's.
    private func takeZSLRequest(_ id: Int64) -> Bool {
        zslRequestLock.lock()
        defer { zslRequestLock.unlock() }
        return zslRequests.removeValue(forKey: id) != nil
    }

    /// Photo delegate thread: stores one buffer frame in memory (writing every frame to flash would wear it).
    private func handleZSLPhoto(_ photo: AVCapturePhoto, error: Error?, generation: Int) {
        guard error == nil, photo.isRawPhoto else { return }
        // Leave the merge its memory: with little left nothing is buffered and the shutter takes normal bursts.
        guard os_proc_available_memory() > 900 << 20 else {
            sessionQueue.async { self.dropZSLFrames() }
            publishZSLNote("Paused: not enough free memory. Normal bursts are taken.")
            return
        }
        let crop = rawCaptureCrop()
        let raw = autoreleasepool { rawFrameDictionary(from: photo, writingTo: nil, centerCrop: crop) }
        let dng: Data? = raw == nil ? autoreleasepool { photo.fileDataRepresentation() } : nil
        guard raw != nil || dng != nil else { return }
        let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
        let shutter = (exif?[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue ?? 0
        let iso = (exif?[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber])?.first?.doubleValue ?? 0
        let frame = ZSLFrame(raw: raw, dng: dng, time: CMTimeGetSeconds(photo.timestamp), exposure: shutter * iso, crop: crop)
        sessionQueue.async {
            guard generation == self.zslGeneration, !self.pipelineBusy, !self.zslPausedForPipeline else { return }
            self.zslRing.append(frame)
            let oldest = frame.time - Self.zslWindow
            self.zslRing.removeAll { $0.time < oldest }
            let cap = max(self.activeFrameCount, 2)
            if self.zslRing.count > cap { self.zslRing.removeFirst(self.zslRing.count - cap) }
            self.publishZSLCount()
        }
    }

    /// The buffered frames for a shutter press at `pressed` (host seconds), newest first: the newest is the merge's
    /// reference, the moment of the press. Frames that do not fit it (too old, the other crop, an exposure more than
    /// 1.5x apart) are left out. nil when fewer than half of the wanted frames remain: a normal burst is taken then.
    private func zslBurst(pressed: Double) -> [ZSLFrame]? {
        let want = max(2, activeFrameCount)
        guard let newest = zslRing.last, pressed - newest.time <= Self.zslNewestLimit,
              newest.crop == rawCaptureCrop() else { return nil }
        var out: [ZSLFrame] = []
        for f in zslRing.reversed() where out.count < want {
            guard pressed - f.time <= Self.zslWindow, f.crop == newest.crop, (f.raw == nil) == (newest.raw == nil) else { continue }
            if f.exposure > 0, newest.exposure > 0 {
                let ratio = f.exposure / newest.exposure
                if ratio > 1.5 || ratio < 1 / 1.5 { continue }
            }
            out.append(f)
        }
        return out.count >= max(2, (want + 1) / 2) ? out : nil
    }

    /// Hands the buffered frames to the merge's inputs. DNG bytes become files (the importer reads files); a long burst
    /// goes to files as well, as in a normal burst, so the merge has the memory.
    private func adoptZSLBurst(_ frames: [ZSLFrame], in dir: URL) {
        let bytes = frames.reduce(0) { $0 + (($1.raw?["data"] as? Data)?.count ?? 0) }
        capturedRawFrames.removeAll()
        capturedDNGs.removeAll()
        for (i, f) in frames.enumerated() {
            if var raw = f.raw {
                if bytes > 250 << 20, let data = raw["data"] as? Data {
                    let url = dir.appendingPathComponent("zsl_\(i).raw16")
                    if (try? data.write(to: url)) != nil {
                        raw["data"] = nil
                        raw["path"] = url.path
                    }
                }
                capturedRawFrames.append(raw)
            } else if let dng = f.dng {
                let url = dir.appendingPathComponent("zsl_\(i).dng")
                if (try? dng.write(to: url)) != nil { capturedDNGs.append(url) }
            }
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
        dropZSLFrames()   // the old lens's frames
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
        scheduleNextZSL()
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
        astroShot71 = false
        let pressed = Self.hostSeconds()
        HHSRDebugLog.markShutter()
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

            // Zero Shutter Lag: merge what the buffer took just before the press. Too little there: a normal burst.
            let buffered = self.zslWanted ? self.zslBurst(pressed: pressed) : nil
            self.dropZSLFrames()
            self.captureNote = self.zslWanted ? "normal burst (the zero-shutter-lag buffer was not ready)" : "normal burst"
            if let buffered, let newest = buffered.first, let oldest = buffered.last {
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
                self.captureNote = String(format: "zero shutter lag: %d frames, reference %.2f s before the press, oldest %.2f s before",
                                          buffered.count, pressed - newest.time, pressed - oldest.time)
                DispatchQueue.main.async {
                    self.statusText = "ZSL \(buffered.count) frames · \(lens)"
                    self.progress = 0.12
                    self.isCapturing = false
                    self.isProcessing = true
                }
                // Two blocks: the first one's hold on the buffered frames ends before the merge starts.
                self.processingQueue.async { self.adoptZSLBurst(buffered, in: dir) }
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

            self.lockForBurst {
                self.captureNextRaw()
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

    /// Starts an astro shot: frames at one locked long exposure for `astroTotalSeconds` (at most streamMaxFrames of
    /// them, the most the merge engine takes), merged by the burst engine (SRBridge.processRawFrames) when the
    /// capture ends. `stopAstro` ends it early; the frames taken so far are merged and saved.
    func captureAstro() {
        guard !isBusy else { return }
        astroShot71 = false
        if astro71Available { captureAstro71(); return }
        HHSRDebugLog.markShutter()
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
            let planned = min(Self.streamMaxFrames, max(2, Int((total / e).rounded(.up)) + 1))
            self.streamCaptureBegin(device: d, dir: dir, exposure: e, iso: iso, planned: planned,
                                    timeLimit: total, ois: ois, tuning: tuning, saveMask: saveMask)
        }
    }

    /// sessionQueue: the start shared by astro and Night mode shots. Locks focus, white balance and the exposure
    /// (`exposure` s at `iso`), then requests `planned` frames one after the other (ending early once `timeLimit`
    /// seconds have passed, when given); the merge (runAstroMerge) starts when the capture ends.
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

    // MARK: Astro shots like 7.1

    var astro71Available: Bool { astroLike71 && rcam71LibraryInstalled }

    /// Twice a second while astro mode is on: is the phone still, and is it dark enough (7.1's two conditions)?
    private func updateAstroHint() {
        astroHintTimer?.invalidate()
        astroHintTimer = nil
        astroHint = ""
        guard astroEnabled, astro71Available else { return }
        astroHintTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            guard let self, !self.isBusy else { return }
            let still = self.nightTripodState().tripod
            self.sessionQueue.async {
                var dark = false
                if let d = self.device {
                    let off = min(4.0, max(-4.0, Double(d.exposureTargetOffset)))
                    let e = CMTimeGetSeconds(d.exposureDuration)
                    dark = e.isFinite && e * 1000.0 * Double(d.iso) * pow(2.0, -off) > 2.6654208e5
                }
                DispatchQueue.main.async {
                    guard self.astroEnabled, self.astro71Available, !self.isBusy else { return }
                    let hint = !dark ? "Too bright for astro: Night mode shot"
                        : (still ? "Astrophotography ready" : "Keep the phone still for astro")
                    if self.astroHint != hint { self.astroHint = hint }
                }
            }
        }
    }

    /// An astro shot as RCam 7.1 takes it: one RAW frame meters the scene, its planner chooses up to 15 frames of up to
    /// 16 s, and every one of them is added up from exposures of at most the phone's longest (SRAstroStack). Like there, a
    /// phone that moves or a scene that is not dark enough gets a Night mode shot instead. Main thread.
    private func captureAstro71() {
        guard nightTripodState().tripod else { captureNight(); return }
        HHSRDebugLog.markShutter()
        flushPendingLensSwitch()
        playShutterSound()
        isBusy = true
        isCapturing = true
        isProcessing = false
        progress = 0
        streamIsNight = false
        astroActive = true
        astroProgress = 0
        astroRemaining = 0
        astroFramesTaken = 0
        astroTotal = 0
        astroStartDate = nil
        statusText = ""
        UIApplication.shared.isIdleTimerDisabled = true
        // 7.1's steps with their own strength; none of this app's additions
        let tuning = nightTuningDict().merging([
            "rcam71_merge": NSNumber(value: true),
            "astro71": NSNumber(value: true),
            "hot_pixels": NSNumber(value: false),
            "rcam61_sharp_base": NSNumber(value: false),
            "night71_pixel_colours": NSNumber(value: Float(1)),
            "night71_brightness": NSNumber(value: Float(1)),
            "night71_sharpness": NSNumber(value: Float(0)),
            "night71_vibrance": NSNumber(value: Float(1)),
            "night71_contrast": NSNumber(value: Float(1)),
            "night71_nr": NSNumber(value: Float(1)),
            "night71_area_nr": NSNumber(value: false),
        ]) { $1 }
        let saveMask = tuningParams.robustness_save_mask
        let ois = astroOIS
        AstroCrashLog.beginSession("Astrophotography (7.1)", details: "OIS: " + (ois ? "on" : "off"))

        sessionQueue.async(qos: .userInteractive) {
            self.pipelineBusy = true
            self.pauseZSLForProcessing()
            self.captureKind = .astro
            if self.cachedRawPixelFormat == nil {
                self.cachedRawPixelFormat = self.photoOutput.availableRawPhotoPixelFormatTypes.first
            }
            guard let format = self.cachedRawPixelFormat, let d = self.device else {
                self.astroAbortBeforeStart("RAW capture not supported on this camera")
                return
            }
            let input: [String: NSNumber] = [
                "target_offset_ev": NSNumber(value: d.exposureTargetOffset),
                "min_exposure_s": NSNumber(value: CMTimeGetSeconds(d.activeFormat.minExposureDuration)),
                "max_exposure_s": NSNumber(value: CMTimeGetSeconds(d.activeFormat.maxExposureDuration)),
                "min_iso": NSNumber(value: d.activeFormat.minISO),
                "max_iso": NSNumber(value: d.activeFormat.maxISO),
            ]
            var finished = false
            let planned: ([String: Any]?, String) -> Void = { [weak self] plan, why in   // sessionQueue, once
                guard let self, !finished else { return }
                finished = true
                self.nightMeterPhoto = nil
                guard let plan else {
                    self.astroAbortBeforeStart("Astrophotography: \(why)")
                    return
                }
                self.startAstro71(device: d, plan: plan, ois: ois, tuning: tuning, saveMask: saveMask)
            }
            let meter = NightMeterPhoto { [weak self] photo in
                var plan: [String: Any]?
                var why: NSString? = "the metering frame failed"
                if let frame = photo.flatMap({ p in self?.rawFrameDictionary(from: p) }) {
                    plan = SRBridge.planAstroShot(frame, input: input, why: &why)
                }
                let reason = (why as String?) ?? "no plan"
                let result = plan
                self?.sessionQueue.async { planned(result, reason) }
            }
            self.nightMeterPhoto = meter
            if let why = SRBridge.capturePhotoCatchingException(self.photoOutput, settings: self.makeRawSettings(format),
                                                                delegate: meter) {
                planned(nil, "the metering frame was refused (\(why))")
                return
            }
            self.sessionQueue.asyncAfter(deadline: .now() + 6.0) { planned(nil, "the metering took too long") }
        }
    }

    /// sessionQueue: the rest of captureAstro71 once the plan is there.
    private func startAstro71(device d: AVCaptureDevice, plan: [String: Any], ois: Bool, tuning: [String: NSNumber],
                              saveMask: Bool) {
        let note = (plan["note"] as? String) ?? ""
        AstroCrashLog.note(note)
        guard let n = (plan["frames"] as? NSNumber)?.intValue, n >= 2,
              let parts = (plan["parts"] as? NSNumber)?.intValue, parts >= 1,
              let part = (plan["part_s"] as? NSNumber)?.doubleValue, part > 0,
              let iso = (plan["iso"] as? NSNumber)?.floatValue, iso > 0 else {
            astroAbortBeforeStart("Astrophotography: no plan")
            return
        }
        guard (plan["dark"] as? NSNumber)?.boolValue ?? false else {
            // not dark enough: 7.1 takes its normal night shot
            AstroCrashLog.endSession("too bright: Night mode shot")
            DispatchQueue.main.async {
                self.astroActive = false
                self.isBusy = false
                self.isCapturing = false
                self.captureNight()
            }
            return
        }
        ensureReadyBurstDir()
        guard let dir = readyBurstDir else {
            astroAbortBeforeStart("Could not create capture folder")
            return
        }
        burstDir = dir
        readyBurstDir = nil
        capturedRawFrames.removeAll()
        capturedDNGs.removeAll()
        astroStackLock.lock()
        astroStack = SRAstroStack(parts: parts)
        astroStackLong = 0
        astroStackLock.unlock()
        astroShot71 = true
        astroPlanNote = note
        let frames = min(Self.streamMaxFrames, n)
        let total = Double(frames * parts) * (part + 0.05)   // the camera needs a moment between exposures
        DispatchQueue.main.async {
            self.astroTotal = total
            self.astroRemaining = Int(total.rounded(.up))
        }
        streamCaptureBegin(device: d, dir: dir, exposure: part, iso: iso, planned: frames * parts, timeLimit: nil,
                           ois: ois, tuning: tuning, saveMask: saveMask)
    }

    /// The end of the capture of a captureAstro71 shot: a shot stopped before its second long frame still becomes a photo,
    /// from what the unfinished one has.
    private func finishAstroStack(in dir: URL) {
        astroStackLock.lock()
        defer { astroStackLock.unlock() }
        guard let stack = astroStack else { return }
        astroStack = nil
        guard astroStackLong < 2 else { return }
        let urls = (0..<2).map { dir.appendingPathComponent("astro_long_\(astroStackLong + $0).raw16").path }
        let rest = stack.finish(withPaths: urls, halves: astroStackLong == 0)
        astroCond.lock()
        for f in rest {
            astroFrames[astroStackLong] = f
            astroStackLong += 1
        }
        astroCond.unlock()
    }

    /// Starts a Night mode shot: the camera's metering (its auto exposure's exposure x ISO and target offset) and
    /// the gyro go to the lowlight planner (SRBridge.planNightShot), which returns the frame count and the
    /// per-frame exposure / ISO; the frames (at most streamMaxFrames) are captured at that locked exposure and
    /// merged by the burst engine when the capture ends.
    /// The viewfinder shows the progress ring and "Hold still" until the last frame is in.
    func captureNight() {
        guard !isBusy else { return }
        astroShot71 = false
        HHSRDebugLog.markShutter()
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
        // Night mode: the sharpest frame of the whole burst is the reference, whatever the Sharpest Reference Frame switch.
        let tuning = nightTuningDict().merging([
            "rcam61_sharp_base": NSNumber(value: true),
            "rcam61_sharp_base_frames": NSNumber(value: Self.streamMaxFrames),
        ]) { $1 }
        let saveMask = tuningParams.robustness_save_mask
        let gyro = nightGyroSpeed()
        let still = nightTripodState()
        nightTripodShot = still.tripod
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
            still.note,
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
            self.nightFocus(device: d) { focusNote in
            // Metering: what the auto exposure is doing right now (before the exposure is locked for the shot).
            let fov = Double(d.activeFormat.videoFieldOfView) * .pi / 180.0
            let focalPx = fov > 0.01 && fov < 3.1 ? 2016.0 / tan(fov / 2.0) : 0.0
            var input: [String: NSNumber] = [
                "exposure_s": NSNumber(value: CMTimeGetSeconds(d.exposureDuration)),
                "iso": NSNumber(value: d.iso),
                "target_offset_ev": NSNumber(value: d.exposureTargetOffset),
                "min_exposure_s": NSNumber(value: CMTimeGetSeconds(d.activeFormat.minExposureDuration)),
                "max_exposure_s": NSNumber(value: CMTimeGetSeconds(d.activeFormat.maxExposureDuration)),
                "min_iso": NSNumber(value: d.activeFormat.minISO),
                "max_iso": NSNumber(value: d.activeFormat.maxISO),
                "focal_px": NSNumber(value: focalPx),
                "gyro_rad_s": NSNumber(value: gyro),
                "tripod": NSNumber(value: still.tripod),
            ]
            self.meterNightHighlights(device: d) { short, motion, note in
                input["short_tet_ms"] = NSNumber(value: short)
                if let motion { input.merge(motion) { $1 } }
                self.nightCaptureMetered(device: d, input: input, meterNote: note + "; " + focusNote, gyro: gyro,
                                         stillNote: still.note, ois: ois, tuning: tuning, saveMask: saveMask,
                                         nightCrop: nightCrop, nightScale: nightScale)
            }
            }
        }
    }

    /// sessionQueue: one focus run right before a Night mode shot, whose frames all keep its result. The continuous
    /// autofocus often rests on an old distance in the dark. A focus the user has set by tapping is kept. `done` runs on
    /// sessionQueue, once, at the latest after 1.6 s.
    private func nightFocus(device d: AVCaptureDevice, done: @escaping (String) -> Void) {
        guard nightFocusRun else { done("focus: as it was (switch off)"); return }
        guard d.isFocusModeSupported(.autoFocus) else { done("focus: fixed lens"); return }
        guard d.focusMode == .continuousAutoFocus else {
            done(String(format: "focus: kept as tapped (lens %.2f)", d.lensPosition))
            return
        }
        guard (try? d.lockForConfiguration()) != nil else { done("focus: camera busy"); return }
        let from = d.lensPosition
        if d.isAutoFocusRangeRestrictionSupported { d.autoFocusRangeRestriction = .none }
        d.focusMode = .autoFocus
        d.unlockForConfiguration()
        let start = Date()
        var still = 0
        func check() {   // the run has ended once the lens rests at three looks in a row
            still = d.isAdjustingFocus ? 0 : still + 1
            let t = Date().timeIntervalSince(start)
            if (still >= 3 && t > 0.15) || t > 1.5 {
                done(String(format: "focus: lens %.2f -> %.2f in %.2f s%@", from, d.lensPosition, t,
                            still >= 3 ? "" : " (not finished)"))
                return
            }
            sessionQueue.asyncAfter(deadline: .now() + 0.04) { check() }
        }
        sessionQueue.asyncAfter(deadline: .now() + 0.06) { check() }
    }

    /// The Night mode metering photo's delegate: hands the RAW photo (nil = failed) to `done`, once.
    private final class NightMeterPhoto: NSObject, AVCapturePhotoCaptureDelegate {
        private let done: (AVCapturePhoto?) -> Void
        init(done: @escaping (AVCapturePhoto?) -> Void) { self.done = done }
        func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
            done(error == nil && photo.isRawPhoto ? photo : nil)
        }
    }

    /// sessionQueue: measures the bright lights before a Night mode shot. One RAW frame 3 stops below what the auto
    /// exposure asks for (same shutter where possible, a lower ISO) shows the lights unclipped; from it comes the
    /// exposure that keeps them, in ms at the lowest ISO. `done` runs on sessionQueue, once, with 0 when the frame could
    /// not be taken in time (the shot is then exposed for the metering, as without this step).
    /// A second frame like it, about 0.15 s later, shows how fast the picture itself moves (people, cars); `done` gets that
    /// as planNightShot inputs, nil when it was not measured.
    private func meterNightHighlights(device d: AVCaptureDevice,
                                      done: @escaping (Double, [String: NSNumber]?, String) -> Void) {
        let minISO = Double(d.activeFormat.minISO)
        let offset = min(4.0, max(-4.0, Double(d.exposureTargetOffset)))
        let expNow = CMTimeGetSeconds(d.exposureDuration), isoNow = Double(d.iso)
        guard minISO > 0, expNow.isFinite, expNow > 0, isoNow > 0, let format = cachedRawPixelFormat,
              d.isExposureModeSupported(.custom) else {
            done(0, nil, "highlights: not measured")
            return
        }
        let metered = expNow * isoNow / minISO * pow(2.0, -offset)   // seconds at the lowest ISO
        let want = metered / 8.0
        let maxS = CMTimeGetSeconds(d.activeFormat.maxExposureDuration)
        let e = CMTimeGetSeconds(clampedExposure(min(expNow, want, maxS), d))
        let iso = clampedISO(Float(want / max(e, 1e-6) * minISO), d)
        let frameExposure = e * Double(iso) / minISO

        var finished = false
        var measured: (short: Double, note: String)?   // of the first frame, kept should the second one fail
        let finish: (Double, [String: NSNumber]?, String) -> Void = { [weak self] short, motion, note in   // sessionQueue
            if finished { return }
            finished = true
            self?.nightMeterPhoto = nil
            done(short, motion, note)
        }
        // the second frame: the same settings, and the two compared
        let second: ([String: Any], Double) -> Void = { [weak self] first, firstTime in   // sessionQueue
            guard let self, let m = measured, !finished else { return }
            let meter = NightMeterPhoto { [weak self] photo in
                var motion: [String: NSNumber]?
                var note = "picture motion: not measured"
                if let self, let photo, let frame = self.rawFrameDictionary(from: photo) {
                    let dt = (CMTimeGetSeconds(photo.timestamp) - firstTime) * 1000.0
                    if let r = SRBridge.nightImageMotion(first, second: frame, milliseconds: dt) {
                        note = (r["note"] as? String) ?? note
                        if let ok = r["ok"] as? NSNumber, ok.boolValue, let s = r["subject"] as? NSNumber {
                            motion = ["subject_px_ms": s]
                        }
                    }
                }
                self?.sessionQueue.async { finish(m.short, motion, m.note + "; " + note) }
            }
            self.nightMeterPhoto = meter
            if let why = SRBridge.capturePhotoCatchingException(self.photoOutput, settings: self.makeRawSettings(format),
                                                                delegate: meter) {
                finish(m.short, nil, m.note + "; picture motion: not measured (\(why))")
            }
        }
        var requested = false
        let shoot: () -> Void = { [weak self] in   // sessionQueue
            guard let self, !requested, !finished else { return }
            requested = true
            let meter = NightMeterPhoto { [weak self] photo in
                var short = 0.0
                var note = "highlights: the metering frame failed"
                let frame = photo.flatMap { p in self?.rawFrameDictionary(from: p) }
                if let frame {
                    var level: Float = -1
                    if let v = SRBridge.nightProtectedExposure(frame, metered: metered, frameExposure: frameExposure,
                                                               level: &level)?.doubleValue {
                        short = v * 1000.0
                        note = String(format: "highlights: level %.2f in a %.1f ms ISO %.0f frame", level, e * 1000.0, iso)
                    }
                }
                let time = photo.map { CMTimeGetSeconds($0.timestamp) } ?? .nan
                self?.sessionQueue.async {
                    guard let self, short > 0, time.isFinite, let frame, !finished else { finish(short, nil, note); return }
                    measured = (short, note)
                    self.sessionQueue.asyncAfter(deadline: .now() + 0.05) { second(frame, time) }
                    self.sessionQueue.asyncAfter(deadline: .now() + 1.0 + 2.0 * e) {
                        finish(short, nil, note + "; picture motion: not measured (timeout)")
                    }
                }
            }
            self.nightMeterPhoto = meter
            if let why = SRBridge.capturePhotoCatchingException(self.photoOutput, settings: self.makeRawSettings(format),
                                                                delegate: meter) {
                finish(0, nil, "highlights: not measured (\(why))")
            }
        }
        guard (try? d.lockForConfiguration()) != nil else {
            finish(0, nil, "highlights: not measured (camera busy)")
            return
        }
        d.setExposureModeCustom(duration: clampedExposure(e, d), iso: iso) { [weak self] _ in
            self?.sessionQueue.async { shoot() }
        }
        d.unlockForConfiguration()
        sessionQueue.asyncAfter(deadline: .now() + 2.0) {
            if measured == nil { finish(0, nil, "highlights: not measured (timeout)") }
        }
    }

    /// sessionQueue: the rest of captureNight once the metering is complete: plan, then capture.
    private func nightCaptureMetered(device d: AVCaptureDevice, input: [String: NSNumber], meterNote: String,
                                     gyro: Float, stillNote: String, ois: Bool, tuning baseTuning: [String: NSNumber],
                                     saveMask: Bool, nightCrop: Int, nightScale: Float) {
        var why: NSString?
        guard let plan = SRBridge.planNightShot(input, why: &why),
              let n = (plan["frames"] as? NSNumber)?.intValue, n >= 1,
              let e = (plan["exposure_s"] as? NSNumber)?.doubleValue, e > 0,
              let iso = (plan["iso"] as? NSNumber)?.floatValue, iso > 0 else {
            self.unlockAfterBurst()
            self.astroAbortBeforeStart("Night mode: " + ((why as String?) ?? "no plan"))
            return
        }
        if let note = plan["note"] as? String {
            NSLog("%@", note)
            AstroCrashLog.note(note)
            AstroCrashLog.note(meterNote)
            self.nightPlanNote = note + String(format: "; gyro %.4f rad/s; ", gyro) + stillNote + "; " + meterNote
        }
        // The frames are this much darker than the metering: the DNG and the JPG look make up for it.
        let tuning = baseTuning.merging(["night_ev": (plan["under_ev"] as? NSNumber) ?? NSNumber(value: 0)]) { $1 }
        self.ensureReadyBurstDir()
        guard let dir = self.readyBurstDir else {
            self.unlockAfterBurst()
            self.astroAbortBeforeStart("Could not create capture folder")
            return
        }
        self.burstDir = dir
        self.readyBurstDir = nil
        self.capturedRawFrames.removeAll()
        self.capturedDNGs.removeAll()
        // The merge needs 2 frames (the planner asks for at least 6) and takes at most streamMaxFrames.
        let planned = min(Self.streamMaxFrames, max(2, n))
        DispatchQueue.main.async {
            self.nightPlannedUI = planned
            self.nightFrameSecondsUI = max(0.05, e + 0.1)
        }
        self.streamCaptureBegin(device: d, dir: dir, exposure: e, iso: iso, planned: planned,
                                timeLimit: nil, ois: ois, tuning: tuning, saveMask: saveMask,
                                frameCrop: nightCrop, mergeScale: nightScale)
    }

    /// Starts / stops the gyro with the Night mode toggle.
    private func updateNightMotion() {
        if nightEnabled || astroEnabled {
            guard nightMotion.isDeviceMotionAvailable, !nightMotion.isDeviceMotionActive else { return }
            nightMotion.deviceMotionUpdateInterval = 1.0 / 50.0
            nightMotion.startDeviceMotionUpdates(to: nightMotionQueue) { [weak self] m, _ in
                guard let self, let m else { return }
                let r = m.rotationRate
                let w = (r.x * r.x + r.y * r.y + r.z * r.z).squareRoot()
                self.nightMotionLock.lock()
                self.nightGyroSamples.append((t: m.timestamp, x: r.x, y: r.y, z: r.z, w: w))
                let cutoff = m.timestamp - 2.0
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
        let recent = nightGyroSamples.filter { $0.t >= last.t - 0.5 }
        let sum = recent.reduce(0.0) { $0 + $1.w }
        return Float(sum / Double(recent.count))
    }

    /// Whether the phone stands on a tripod or another firm support: over the last 2 s it neither shook (mean angular
    /// speed; a resting gyro still reads a little noise) nor turned steadily (size of the mean rotation rate).
    /// False until 2 s of samples are there.
    private func nightTripodState() -> (tripod: Bool, note: String) {
        let maxShake = 0.006, maxDrift = 0.0025   // rad/s
        nightMotionLock.lock()
        defer { nightMotionLock.unlock() }
        guard let first = nightGyroSamples.first, let last = nightGyroSamples.last, nightGyroSamples.count >= 50,
              last.t - first.t >= 1.8, ProcessInfo.processInfo.systemUptime - last.t < 0.5 else {
            return (false, "tripod: no (not enough gyro samples)")
        }
        let n = Double(nightGyroSamples.count)
        var x = 0.0, y = 0.0, z = 0.0, w = 0.0
        for s in nightGyroSamples { x += s.x; y += s.y; z += s.z; w += s.w }
        let shake = w / n
        let drift = (x * x + y * y + z * z).squareRoot() / n
        let tripod = shake < maxShake && drift < maxDrift
        let numbers = String(format: " (2 s: shake %.4f, drift %.4f rad/s)", shake, drift)
        return (tripod, "tripod: " + (tripod ? "yes" : "no") + numbers)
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
    /// delivered so far.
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
        if ended { return }   // a frame after a forced end: the merge already has its frames
        astroStackLock.lock()
        if let stack = astroStack {
            // one exposure of a long frame: added up, only the finished long frame goes to the disk
            let longURL = dir.appendingPathComponent("astro_long_\(astroStackLong).raw16")
            var long: [String: Any]?
            var problem = ""
            autoreleasepool {
                if let part = rawFrameDictionary(from: photo, centerCrop: crop) {
                    long = stack.addFrame(part, toPath: longURL.path)
                    problem = stack.failed
                } else {
                    problem = "a RAW frame could not be read"
                }
            }
            astroCond.lock()
            if let long {
                astroFrames[astroStackLong] = long
                astroStackLong += 1
            }
            astroDelivered = idx + 1
            astroCond.broadcast()
            astroCond.unlock()
            let done = astroStackLong
            astroStackLock.unlock()
            if !problem.isEmpty { sessionQueue.async { self.astroBadFrame(problem) } }
            if long != nil { AstroCrashLog.note("long frame \(done) complete (\(idx + 1) exposures)") }
            DispatchQueue.main.async { self.astroFramesTaken = done }
            return
        }
        astroStackLock.unlock()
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

    /// processingQueue: the merge of one astro / Night mode shot. Waits for the end of the capture, then merges the
    /// frames taken (capture order, at most streamMaxFrames; the first = the base frame) with the burst engine.
    private func runAstroMerge(planned: Int, outURL: URL, scale: Float, cropZoom: Float,
                               tuning: [String: NSNumber], saveMask: Bool, burstDir: URL) {
        lastPipelineError = ""
        astroCond.lock()
        while !astroEnded { astroCond.wait() }
        astroCond.unlock()
        finishAstroStack(in: burstDir)
        astroCond.lock()
        let taken = astroDelivered
        let frames: [[String: Any]] = astroFrames.keys.sorted().prefix(Self.streamMaxFrames).compactMap { astroFrames[$0] }
        astroCond.unlock()

        let captured = (frames.first?["captureCrop"] as? NSNumber)?.floatValue ?? 1
        jpegFullSize = zoomedJPEGSize(frame: frames.first, zoom: captured * cropZoom)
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
                if stage.hasPrefix("Error") || stage.contains(" failed: ") { self.lastPipelineError = stage }
            }
        }
        var ok = false
        if frames.count >= 2 {
            beginDebugLog(streamIsNight ? "Night mode" : "Astrophotography", frames: frames.count, scale: scale,
                          cropZoom: cropZoom, tuning: tuning, note: streamIsNight ? nightPlanNote : (astroShot71 ? astroPlanNote : "planned long capture"))
            AstroCrashLog.note("merge started (\(frames.count) of \(taken) frames captured, \(planned) planned)")
            SRBridge.setRcam84JPEGRequested(jpegFinishing != .look)
            ok = SRBridge.processRawFrames(
                frames,
                toPath: outURL.path,
                scale: scale,
                cropZoom: cropZoom,
                tuningParams: tuning,
                progress: progressBlock,
                previewImage: &preview
            )
        }
        astroCond.lock()
        for f in astroFrames.values {
            if let p = f["path"] as? String { try? FileManager.default.removeItem(atPath: p) }
        }
        astroFrames.removeAll()
        astroCond.unlock()
        let mergeResult = ok ? "ok" : "failure"
        AstroCrashLog.note("merge returned \(mergeResult) with \(taken) frames captured; saving")

        if ok {
            let masks = saveMask ? Self.robustnessImageURLs(for: outURL) : []
            saveToPhotos(url: outURL, robustnessMasks: masks, extraDNGs: referenceDNGURLs(for: outURL),
                         preview: preview, burstDir: burstDir)
        } else {
            removeBurstDir(burstDir)
            self.burstDir = nil
            let mode = streamIsNight ? "Night mode" : "Astrophotography"
            astroCond.lock()
            let reason = astroFailReason
            astroCond.unlock()
            let message: String
            if frames.count < 2 {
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
    private func captureNextRaw() -> Bool {
        if capturesRequested >= currentBurstTotal { return false }
        guard let rawFormat = cachedRawPixelFormat
                ?? photoOutput.availableRawPhotoPixelFormatTypes.first else {
            abortBurst("RAW capture unavailable")
            return false
        }
        cachedRawPixelFormat = rawFormat
        capturesRequested += 1
        photoOutput.capturePhoto(with: makeRawSettings(rawFormat), delegate: self)
        return true
    }

    /// The settings of every burst and buffer frame.
    private func makeRawSettings(_ rawFormat: OSType) -> AVCapturePhotoSettings {
        let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFormat)
        settings.flashMode = .off
        settings.photoQualityPrioritization = .speed
        // RAW must stay unprocessed — forcing SIS on Bayer RAW aborts capturePhoto.
        settings.isAutoStillImageStabilizationEnabled = false
        applyRawCaptureLimits(to: settings)
        applyShutterSoundSuppression(to: settings)
        return settings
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
        HHSRDebugLog.markShutter()
        astroShot71 = false
        importedDNGs = Array(dngs.prefix(effectiveMaxFrameCount))
        // Honour the user's 12MP/48MP selection (the resolution control) for
        // imports too, instead of forcing 48MP and silently overwriting it.
        isBusy = true
        isCapturing = false
        isProcessing = true
        progress = 0
        statusText = "Processing \(importedDNGs.count) imported DNGs"
        processingQueue.async { [weak self] in
            self?.captureNote = "import"
            self?.processBurst()
        }
        return true
    }

    /// makeTuningDict for Night mode and Astrophotography, which have their own RCam 7.1 Merge switch.
    private func nightTuningDict() -> [String: NSNumber] {
        var d = makeTuningDict()
        d["rcam71_merge"] = NSNumber(value: tuningParams.rcam71_merge_night && rcam71LibraryInstalled)
        d["hot_pixels"] = NSNumber(value: tuningParams.hot_pixels)
        return d
    }

    /// The tuning dictionary every merge sends to the bridge (bursts, Night mode, astrophotography and imports).
    private func makeTuningDict() -> [String: NSNumber] {
        return [
            "rcam61": NSNumber(value: tuningParams.rcam61),
            "rcam61_save_reference": NSNumber(value: tuningParams.rcam61_save_reference),
            "rcam61_grid_offset": NSNumber(value: tuningParams.rcam61_grid_offset),
            "rcam61_grid_offset_fix3": NSNumber(value: tuningParams.rcam61_grid_offset_fix3),
            "rcam61_centred_lookup": NSNumber(value: tuningParams.rcam61_centred_lookup),
            "rcam61_sharp_base": NSNumber(value: tuningParams.rcam61_sharp_base),
            "rcam61_prealign": NSNumber(value: tuningParams.rcam61_prealign),
            "rcam61_rigid_flow": NSNumber(value: tuningParams.rcam61_rigid_flow),
            "rcam61_robustness_off": NSNumber(value: tuningParams.rcam61_robustness_off),
            "rcam61_learned_rob": NSNumber(value: tuningParams.rcam61_learned_rob),
            "rcam61_green_impact": NSNumber(value: tuningParams.rcam61_green_impact),
            "rcam61_sr_merge": NSNumber(value: tuningParams.rcam61_sr_merge),
            "rcam71_merge": NSNumber(value: tuningParams.rcam71_merge),
            "rcam61_resolve": NSNumber(value: tuningParams.rcam61_resolve),
            "rcam61_few_frame": NSNumber(value: tuningParams.rcam61_few_frame),
            "rcam61_few_frame_all": NSNumber(value: tuningParams.rcam61_few_frame_all),
            "rcam61_hhsr_merge": NSNumber(value: tuningParams.rcam61_hhsr_merge),
            "rcam61_wr_k_detail": NSNumber(value: tuningParams.rcam61_wr_k_detail),
            "rcam61_wr_ref_kernel": NSNumber(value: tuningParams.rcam61_wr_ref_kernel),
            "rcam61_wr_k_denoise": NSNumber(value: tuningParams.rcam61_wr_k_denoise),
            "robustness_save_mask": NSNumber(value: tuningParams.robustness_save_mask),
            "look_exposure": NSNumber(value: tuningParams.look_exposure),
            "rcam84_raisr": NSNumber(value: tuningParams.rcam84_raisr),
            "night71_vibrance": NSNumber(value: tuningParams.night71_vibrance),
            "night71_contrast": NSNumber(value: tuningParams.night71_contrast),
            "night71_brightness": NSNumber(value: tuningParams.night71_brightness),
            "night71_sharpness": NSNumber(value: tuningParams.night71_sharpness),
            "night71_pixel_colours": NSNumber(value: tuningParams.night71_pixel_colours),
            "night71_area_nr": NSNumber(value: tuningParams.night71_area_nr),
            "night71_nr": NSNumber(value: tuningParams.night71_nr),
            "rcam71_rigid_flow": NSNumber(value: tuningParams.rcam71_rigid_flow),
            "look_corners": NSNumber(value: tuningParams.look_corners),
        ]
    }

    /// The robustness image the merge wrote next to `outURL` (Save Robustness Mask): only the accumulated mask,
    /// <stem>_robustness_fraction_of_frames_merged.png, whichever merge ran. Matched by its exact name, so no other
    /// PNG in the folder (e.g. per-frame masks an older build left there) is ever saved with this shot.
    private static func robustnessImageURLs(for outURL: URL) -> [URL] {
        let url = outURL.deletingLastPathComponent().appendingPathComponent(
            outURL.deletingPathExtension().lastPathComponent + "_robustness_fraction_of_frames_merged.png")
        return FileManager.default.fileExists(atPath: url.path) ? [url] : []
    }

    /// The reference frame alone through the merge (<stem>_reference.dng; Save Reference Frame), when written.
    private func referenceDNGURLs(for outURL: URL) -> [URL] {
        guard tuningParams.rcam61_save_reference else { return [] }
        let refURL = URL(fileURLWithPath: outURL.deletingPathExtension().path + "_reference.dng")
        return FileManager.default.fileExists(atPath: refURL.path) ? [refURL] : []
    }

    /// Opens this run's debug log (HHSRDebugLog: a text file in Documents/HHSR Debug Logs, saved when `finish` runs).
    private func beginDebugLog(_ mode: String, frames: Int, scale: Float, cropZoom: Float, tuning: [String: NSNumber],
                               note: String) {
        var lines = [
            "Frames: \(frames)",
            "Capture: \(note)",
            "Output scale: \(scale)",
            "Merge crop zoom: \(cropZoom)",
            "Export: \(exportFormat == .jpg ? "JPG" : "DNG")",
        ]
        for key in tuning.keys.sorted() {
            if let value = tuning[key] { lines.append("\(key): \(value)") }
        }
        NESpeedTest.cancel()   // a speed test under way gives way to this run
        HHSRDebugLog.begin(mode, details: lines.joined(separator: "\n"))
    }

    private func processBurst() {
        var rawFrames = capturedRawFrames
        // 2x mode: the frames were cropped to the centre 3 MP as they arrived ("captureCrop" 2). The mode can change
        // during a burst; only frames with the newest frame's crop go into one merge.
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
        // 48MP: always the 2x grid. 12MP with JPG: always the 1x grid, zoomed, imported or not (a zoomed picture is
        // merged at the crop's own size, 3 MP at 2x, and its JPEG enlarged to 12 MP: jpegFullSize). 12MP with DNG: 1x when nothing is cropped away; a zoom or an
        // import is merged at 2x (2x mode: the 3 MP burst becomes a 12 MP picture).
        let useSelectedOutputScale = exportFormat == .jpg
            || (!usingDocDNGs && viewCrop <= 1.0001 && capturedCrop <= 1.0001)
        let algorithmScale: Float = useSelectedOutputScale ? outputResolutionMode.algorithmScale : 2.0
        jpegFullSize = usingDocDNGs ? (0, 0) : zoomedJPEGSize(frame: rawFrames.last, zoom: viewCrop)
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

        var tuningDict = makeTuningDict()
        // A 12 MP JPEG through the 7.1 night finishing is merged by the 7.1 merge as well: the finishing expects a merge
        // that averages the frames' noise away. The Wronski merge's narrow kernels are made for the 2x grid; on the 1x grid
        // they leave most of one frame's noise in, which showed as grain and colour speckles.
        if algorithmScale < 1.5 && jpegFinishing == .night71 { tuningDict["rcam71_merge"] = NSNumber(value: true) }
        beginDebugLog(usingDocDNGs ? "Imported DNGs" : "Photo",
                      frames: (!usingDocDNGs && rawFrames.count >= 2) ? rawFrames.count : paths.count,
                      scale: algorithmScale, cropZoom: cropZoomForCapture, tuning: tuningDict, note: captureNote)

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
                if stage.hasPrefix("Error") || stage.contains(" failed: ") { self?.lastPipelineError = stage }
            }
        }
        let ok: Bool
        SRBridge.setRcam84JPEGRequested(jpegFinishing != .look)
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
        rawFrames.removeAll()   // a zero-shutter-lag burst holds its frames in memory
        // Free the inputs as soon as the merge is done; removeBurstDir later is then cheaper.
        for u in inputURLs {
            try? FileManager.default.removeItem(at: u)
        }
        for p in rawInputPaths {
            try? FileManager.default.removeItem(atPath: p)
        }

        if ok {
            // Save Robustness Mask: the merge's PNGs; Save Reference Frame: the reference alone through the same
            // merge (<stem>_reference.dng), its own Photos asset.
            saveToPhotos(url: outURL, robustnessMasks: Self.robustnessImageURLs(for: outURL),
                         extraDNGs: referenceDNGURLs(for: outURL), preview: preview, burstDir: burstDir)
        } else {
            removeBurstDir(burstDir)
            self.burstDir = nil
            finish(success: false,
                   message: lastPipelineError.isEmpty ? "Processing failed" : lastPipelineError)
        }
    }

    /// JPG Look from the SR DNG (core/photo_look): shadows lifted, highlights
    /// compressed, sensor-clipped highlights rendered neutral instead of pink,
    /// no sharpening. Uses our own Deflate
    /// LinearRaw decoder (ImageIO cannot read these DNGs).
    private static func renderExportJPEG(fromDNG dngURL: URL, fullSize: JPEGSize) -> URL? {
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("handheld_sr_\(UUID().uuidString).jpg")
        let ok = SRBridge.exportHDRJPEG(fromLinearDNG: dngURL.path, toPath: outURL.path,
                                        fullWidth: fullSize.w, fullHeight: fullSize.h)
        if ok { return outURL }
        try? FileManager.default.removeItem(at: outURL)
        return nil
    }

    /// The size a shot's JPEGs are enlarged to when the merge is smaller; 0 x 0 = as merged.
    private typealias JPEGSize = (w: Int, h: Int)

    /// Set for every shot before its merge and read when it is saved: with 12MP and JPG selected, a zoomed photo
    /// merges only the crop, on the 1x grid (3 MP at 2x), and its finished JPEG is enlarged to the sensor's size.
    private var jpegFullSize: JPEGSize = (0, 0)

    private func zoomedJPEGSize(frame: [String: Any]?, zoom: Float) -> JPEGSize {
        guard exportFormat == .jpg, outputResolutionMode == .native12mp, zoom > 1.0001, let f = frame,
              let w = (f["sensorWidth"] ?? f["width"]) as? NSNumber,
              let h = (f["sensorHeight"] ?? f["height"]) as? NSNumber else { return (0, 0) }
        return (w.intValue, h.intValue)
    }

    /// What makes a shot's JPEGs: the JPG Look, or one of the finishings that read an imported library.
    private enum JPEGFinishing: String {
        case look = "JPG Look"
        case rcam84 = "RCam 8.4 Finishing"
        case night71 = "RCam 7.1 Night Finishing"
    }

    /// The finishing of this shot's JPEGs: JPG export, its Settings toggle on and its library imported.
    /// Asked before every merge (SRBridge.setRcam84JPEGRequested), so the bridge keeps the burst's base frame.
    private var jpegFinishing: JPEGFinishing {
        guard exportFormat == .jpg else { return .look }
        if astroShot71 && SRBridge.rcam71LibraryInstalled() { return .night71 }   // 7.1's astro shot, 7.1's finishing
        if tuningParams.rcam71_finish && SRBridge.rcam71LibraryInstalled() { return .night71 }
        if tuningParams.rcam84_finish && SRBridge.rcam84LibraryInstalled() { return .rcam84 }
        return .look
    }

    /// The JPEG of one merged DNG through `finishing`; the standard JPG render when that cannot run on this shot.
    /// `note`: why the finishing was not used, or that RAISR was skipped (else empty).
    private static func exportJPEG(fromDNG dngURL: URL, finishing: JPEGFinishing,
                                   fullSize: JPEGSize) -> (url: URL?, note: String) {
        guard finishing != .look else { return (renderExportJPEG(fromDNG: dngURL, fullSize: fullSize), "") }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("handheld_sr_\(UUID().uuidString).jpg")
        let ok = finishing == .night71
            ? SRBridge.exportRcam71JPEG(fromLinearDNG: dngURL.path, toPath: outURL.path,
                                        fullWidth: fullSize.w, fullHeight: fullSize.h)
            : SRBridge.exportRcam84JPEG(fromLinearDNG: dngURL.path, toPath: outURL.path,
                                        fullWidth: fullSize.w, fullHeight: fullSize.h)
        let why = SRBridge.rcam84LastJPEGNote()
        if ok { return (outURL, why.hasPrefix("RAISR skipped") ? why : "") }
        try? FileManager.default.removeItem(at: outURL)
        return (renderExportJPEG(fromDNG: dngURL, fullSize: fullSize), "\(finishing.rawValue) not used (\(why)): standard JPG")
    }

    /// Settings > RCam 8.4 Finishing > Import: the picked .so / APK / .apkm, md5-checked and installed.
    func importRcam84Library(from url: URL) {
        DispatchQueue.global(qos: .userInitiated).async {
            let scoped = url.startAccessingSecurityScopedResource()
            let status = SRBridge.importRcam84Library(fromPath: url.path)
            if scoped { url.stopAccessingSecurityScopedResource() }
            let installed = SRBridge.rcam84LibraryInstalled()
            DispatchQueue.main.async {
                self.rcam84LibraryStatus = status
                self.rcam84LibraryInstalled = installed
            }
        }
    }

    /// The installed library's status line (reads and md5-checks the whole file, so off the main thread).
    func refreshRcam84LibraryStatus() {
        DispatchQueue.global(qos: .utility).async {
            let status = SRBridge.rcam84LibraryStatus()
            let installed = SRBridge.rcam84LibraryInstalled()
            DispatchQueue.main.async {
                self.rcam84LibraryStatus = status
                self.rcam84LibraryInstalled = installed
            }
        }
    }

    /// Settings > RCam 7.1 Night Finishing > Import, as for the 8.4 library.
    func importRcam71Library(from url: URL) {
        DispatchQueue.global(qos: .userInitiated).async {
            let scoped = url.startAccessingSecurityScopedResource()
            let status = SRBridge.importRcam71Library(fromPath: url.path)
            if scoped { url.stopAccessingSecurityScopedResource() }
            let installed = SRBridge.rcam71LibraryInstalled()
            DispatchQueue.main.async {
                self.rcam71LibraryStatus = status
                self.rcam71LibraryInstalled = installed
            }
        }
    }

    func refreshRcam71LibraryStatus() {
        DispatchQueue.global(qos: .utility).async {
            let status = SRBridge.rcam71LibraryStatus()
            let installed = SRBridge.rcam71LibraryInstalled()
            DispatchQueue.main.async {
                self.rcam71LibraryStatus = status
                self.rcam71LibraryInstalled = installed
            }
        }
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

    /// The uniform type identifier of a DNG file (RAW image), for the Photos resources.
    private static let dngTypeIdentifier: String? = UTType(filenameExtension: "dng")?.identifier

    private func saveToPhotos(url: URL, robustnessMasks: [URL], extraDNGs: [URL] = [], preview: UIImage?,
                              burstDir: URL?) {
        let format = exportFormat
        let finishing = jpegFinishing
        let fullSize = jpegFullSize
        HHSRDebugLog.stage("waiting for Photos access")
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
            var jpegNote = ""   // why the chosen finishing was not used (shown in the status line)
            // The tone-mapped image shown in-app. Rendered from the SAME ISP
            // path Apple Photos (the embedded preview) and the exported JPEG
            // use, so the in-app preview, the Photos preview and the JPEG all
            // match -- and a shutter capture and a storage-import look identical,
            // because both render the finished merged DNG the same way (the old
            // in-app `preview` was a flatter, non-tone-mapped pipeline render).
            var ispThumb: UIImage? = preview
            HHSRDebugLog.stage(format == .dng ? "embedding the JPG preview in the DNG"
                               : (finishing != .look ? "JPG export (\(finishing.rawValue))" : "JPG export"))
            if format == .dng {
                // DNG-only asset: embed tone-mapped JPEG SubIFD so Photos can
                // thumbnail (ImageIO cannot decode Deflate LinearRaw IFD0), and
                // reuse that exact render as the in-app thumbnail.
                ispThumb = SRBridge.embedJPEGPreview(inDNG: url.path, maxSide: 4096) ?? preview
            } else if format == .jpg {
                let exported = Self.exportJPEG(fromDNG: url, finishing: finishing, fullSize: fullSize)
                jpegNote = exported.note
                if let jpg = exported.url {
                    saveURL = jpg
                    tempJPEG = jpg
                    // Decoded back from the JPEG that was actually written, so
                    // the thumbnail cannot drift from the saved file.
                    ispThumb = Self.thumbnailImage(fromFile: jpg, maxSide: 1600) ?? preview
                } else {
                    SRBridge.releaseRcam84BaseFrame()
                    DispatchQueue.main.async {
                        self.lastThumbnail = preview
                        self.finish(success: false,
                                    message: jpegNote.isEmpty ? "JPG export failed" : "JPG export failed; " + jpegNote)
                    }
                    self.removeBurstDir(burstDir)
                    self.burstDir = nil
                    return
                }
            }

            // Each robustness image (a PNG written by the merge) becomes its own JPEG,
            // named after the source file so they are distinguishable in Photos.
            if !robustnessMasks.isEmpty || !extraDNGs.isEmpty {
                HHSRDebugLog.stage("robustness mask + reference frame export")
            }
            var maskJPEGs: [URL] = []
            for rob in robustnessMasks {
                guard FileManager.default.fileExists(atPath: rob.path),
                      let img = UIImage(contentsOfFile: rob.path),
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
                } else if format == .jpg {
                    let exported = Self.exportJPEG(fromDNG: dng, finishing: finishing, fullSize: fullSize)
                    if jpegNote.isEmpty { jpegNote = exported.note }
                    if let jpg = exported.url { extraFiles.append((jpg, false)) }
                }
            }
            SRBridge.releaseRcam84BaseFrame()   // every JPEG of this shot is written
            HHSRDebugLog.stage("saving to Photos")
            PHPhotoLibrary.shared().performChanges({
                let req = PHAssetCreationRequest.forAsset()
                let opts = PHAssetResourceCreationOptions()
                // Move rather than copy. These sources are our own temporary
                // files -- the burst directory is deleted immediately after --
                // so copying meant writing the whole export a second time,
                // which at ~290MB for a DNG is most of the wait at the end.
                opts.shouldMoveFile = true
                if format == .dng {
                    opts.uniformTypeIdentifier = Self.dngTypeIdentifier
                }
                req.addResource(with: .photo, fileURL: saveURL, options: opts)
                for maskJPEG in maskJPEGs {
                    // Its own options, one fresh request per mask. Reusing
                    // `opts` tagged the JPEG with the DNG uniformTypeIdentifier
                    // whenever the export format was DNG,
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
                    if extra.isDNG { eopts.uniformTypeIdentifier = Self.dngTypeIdentifier }
                    let ereq = PHAssetCreationRequest.forAsset()
                    ereq.addResource(with: .photo, fileURL: extra.url, options: eopts)
                }
            }, completionHandler: { success, _ in
                for maskJPEG in maskJPEGs { try? FileManager.default.removeItem(at: maskJPEG) }
                for extra in extraFiles where !extra.isDNG { try? FileManager.default.removeItem(at: extra.url) }
                if let tempJPEG { try? FileManager.default.removeItem(at: tempJPEG) }
                DispatchQueue.main.async {
                    self.lastThumbnail = ispThumb
                    // No success banner above the shutter; only report failures (and why a JPEG did not get the
                    // RCam 8.4 finishing).
                    self.finish(success: success,
                                message: success ? jpegNote : "Could not save to Photos")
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
        // This run's debug log is complete (nothing happens when no merge was started).
        HHSRDebugLog.finish(success, message: message)
        // Speed test of the learned robustness network, once per app start (its own text file; no photo is changed).
        if success { NESpeedTest.runOnce() }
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
        // The zero-shutter-lag buffer's frames, by request too: one still in flight at the shutter press never enters a
        // burst.
        if let generation = zslRequestGeneration(photo.resolvedSettings.uniqueID) {
            handleZSLPhoto(photo, error: error, generation: generation)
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

    func photoOutput(_ output: AVCapturePhotoOutput,
                     didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
                     error: Error?) {
        sessionQueue.async {
            if self.takeAstroRequest(resolvedSettings.uniqueID) {
                if let error { self.astroBadFrame("capture error: \(error.localizedDescription)") }
                self.astroScheduleNext()
                return
            }
            if self.takeZSLRequest(resolvedSettings.uniqueID) {
                self.zslCapturing = false
                self.scheduleNextZSL(after: error == nil ? 0 : 0.5)
                return
            }
            if self.captureKind == .astro { return }   // a stray request (see didFinishProcessingPhoto)
            if self.captureKind == .burst, error == nil, self.capturesRequested < self.currentBurstTotal {
                self.captureNextRaw()
            }
        }
    }
}
