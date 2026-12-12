#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>

NS_ASSUME_NONNULL_BEGIN

// Thin Objective-C facade over the portable C++ Handheld MFSR core.
@interface SRBridge : NSObject

// Decodes the given DNG burst paths from disk (first == reference), runs the
// low-memory pipeline and writes a 2x (e.g. 48 MP) DNG to `outPath`.
// `progress` is invoked on an arbitrary thread with (stageName, 0..1).
// On success, optionally returns a small sRGB preview UIImage (not the full DNG).
+ (BOOL)processDNGs:(NSArray<NSString *> *)paths
             toPath:(NSString *)outPath
              scale:(float)scale
           cropZoom:(float)cropZoom
       tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
           progress:(nullable void (^)(NSString *stage, float fraction))progress
        previewImage:(UIImage * _Nullable * _Nullable)previewOut;

// Same pipeline/output as processDNGs, but frames are already captured RAW Bayer
// buffers. Each frame dictionary contains: data or path, width, height,
// bytesPerRow, cfa ([R,G,G,B] color indices), and metadata.
+ (BOOL)processRawFrames:(NSArray<NSDictionary<NSString *, id> *> *)frames
                  toPath:(NSString *)outPath
                   scale:(float)scale
                cropZoom:(float)cropZoom
            tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
                progress:(nullable void (^)(NSString *stage, float fraction))progress
             previewImage:(UIImage * _Nullable * _Nullable)previewOut;

/// Decode our LinearRaw Deflate DNG and write a calibrated sRGB JPEG.
/// Uses the same renderer as the embedded DNG preview. No CI sharpen or NR.
+ (BOOL)exportJPEGFromLinearDNG:(NSString *)dngPath
                         toPath:(NSString *)jpgPath;

/// HDR finish (core/finish_hdr): decode the LinearRaw DNG in its own camera
/// space and write a tone-mapped sRGB JPEG -- shadows lifted, highlights
/// compressed, sensor-clipped highlights rendered neutral rather than pink, and
/// no sharpening of any kind. Independent of exportJPEGFromLinearDNG, which
/// keeps the older calibrated look. The JPEG is tagged with the DNG's own
/// orientation.
+ (BOOL)exportHDRJPEGFromLinearDNG:(NSString *)dngPath
                            toPath:(NSString *)jpgPath;

/// RCam 8.4 JPEG (core/rcam84_jpeg.h): our clean-room reproduction of Google Camera 8.4.167's finishing applied to
/// the merged DNG, RCam's luma / chroma denoisers off, finished at the merge size (12 MP at 1x, 48 MP at 2x).
/// Google's libgcastartup.so is never bundled: the user imports it once (the .so, the RCam 8.4.167 APK or the
/// APKMirror .apkm bundle). Checked by md5 (f5e5c600084a1f5cbd2214ad9884e179) and installed to
/// Application Support/rcam84/ (excluded from backup). Returns the status line ("Library: installed (md5 OK)", ...).
+ (NSString *)importRcam84LibraryFromPath:(NSString *)path;
/// "Library: installed (md5 OK)" / "Library: not installed" / "Library: wrong file (md5 ...)" (reads the file).
+ (NSString *)rcam84LibraryStatus;
/// Cheap check: an imported library file exists (the finishing md5-checks it when it loads it).
+ (BOOL)rcam84LibraryInstalled;
/// RCam 7.1.015's Low Light / Astrophotography finishing (core/rcam71_jpeg.h): Google Camera 7.1.015's
/// libgcastartup.so, imported once like the 8.4 library (the .so, the 7.1.015 APK or an .apkm), checked by md5
/// (7c27ee64010d96106f4673ebcb68b5b1) and installed to Application Support/rcam71/ (excluded from backup). Used by the
/// Low Light and Astrophotography modes when Settings > Low Light > Finishing is "RCam 7.1" (UserDefaults
/// "lowlight_finishing" "v71", the default; "v84" = RCam 8.4's finishing); without it they finish with RCam 8.4.
+ (NSString *)importRcam71LibraryFromPath:(NSString *)path;
+ (NSString *)rcam71LibraryStatus;
+ (BOOL)rcam71LibraryInstalled;
/// Settings > Noise Model (core/devnoise.h): the per-camera noise tables of Adobe's Project Indigo app (its .ipa, the
/// decrypted main binary, or its camera JSON), converted once to Application Support/devnoise/ (excluded from backup,
/// never bundled). With UserDefaults "device_noise_model" on (default), every merge (FuzeFrame, RCam 6.3 / 7.1 / 8.4
/// robustness, Low Light, Astrophotography) uses the phone's calibrated per-channel model at the frame's ISO instead
/// of the DNG NoiseProfile; cameras not in the tables keep the NoiseProfile. Returns the status line.
+ (NSString *)importDeviceNoiseFromPath:(NSString *)path;
/// "Noise tables: N cameras (M devices); this phone: ..." / "Noise tables: not installed".
+ (NSString *)deviceNoiseStatus;
/// Before processDNGs / processRawFrames: keep the merge's reference frame (its metadata + raw) for the RCam JPEG.
/// Consumed by the next process call; the base frame is freed by +releaseRcam84BaseFrame or the next process call.
+ (void)setRcam84JPEGRequested:(BOOL)requested;
/// Which finishing +exportRcam84JPEGFromLinearDNG: runs: YES = the FuzeFrame finishing (built in, no library; also
/// used whenever the library is not imported), NO = the RCam 8.4 finishing from the imported library.
+ (void)setJPEGFinishingBuiltin:(BOOL)builtin;
/// YES = "RCam 8.4 Low Light" JPEG finishing (RCam's FFCC AWB + Low Light AE + its colour look, RCam's own
/// denoisers on); needs the library like "RCam 8.4": without it the FuzeFrame finishing runs and
/// +rcam84LastJPEGLabel says why. Falls back to the normal RCam 8.4 finishing (and says so) when RCam's AWB cannot
/// run on the shot's base frame.
+ (void)setJPEGFinishingLowLight:(BOOL)night;
/// The RCam 8.4 JPEG of the merged DNG `dngPath` (the last processed output, or its <stem>_reference.dng) to
/// `jpgPath`. NO when it cannot run (no library, no base frame, unsupported zoom, ...); +rcam84LastJPEGNote says why.
/// Peak memory at 48 MP ~1.8 GB (PC): call it after the merge has returned.
+ (BOOL)exportRcam84JPEGFromLinearDNG:(NSString *)dngPath
                               toPath:(NSString *)jpgPath;
/// Result of the last +exportRcam84JPEGFromLinearDNG: call (success summary or the reason it did not run).
+ (NSString *)rcam84LastJPEGNote;
/// Short label of what made the last JPEG ("FuzeFrame finishing", "RCam 8.4 Low Light finishing", ... with the
/// reason when a requested finishing could not run), for the save message.
+ (NSString *)rcam84LastJPEGLabel;

/// Low Light mode (core/lowlight84_app.h): RCam 8.4.167's shot planner on a metering RAW frame (a
/// rawFrameDictionary from CameraModel), with the device's exposure limits and the gyro's mean angular speed (rad/s,
/// < 0 = unknown). Returns @{ok, why | note, tripod, frames: [@{exposure (s), iso, clamped}]}. Needs the library.
+ (NSDictionary<NSString *, id> *)planLowLightWithMeteringFrame:(NSDictionary<NSString *, id> *)frame
                                    gyroRadPerSec:(double)gyro
                                      minExposure:(double)minExposure
                                      maxExposure:(double)maxExposure
                                           minISO:(float)minISO
                                           maxISO:(float)maxISO
                                          focalPx:(double)focalPx
                                            astro:(BOOL)astro;
/// The Low Light shot: frame selection (ux_mode 4), RCam AWB, hot pixels, RCam 8.4 MFM merge (Metal), Night
/// Sight finishing. Captured frames (rawFrameDictionary) or, when fewer than 2 are given, DNG paths. Writes the merge
/// to `outPath` (linear DNG) and the Low Light JPEG to `jpegPath`. NO on failure; +lowLightLastNote says why.
/// gridScale: the camera's 12MP | 48MP pill (1 / 2). 2 = with the GCam 7.1 pipeline, the SABRE merge on a 2x output
/// grid over the whole frame (48 MP from 12 MP frames; core/lowlight71_app.h LowLight71Options::grid_scale) and the
/// finishing at that size; the GCam 8.4 pipeline, the Wiener merge (< 6 frames) and Astrophotography stay 1x.
+ (BOOL)processLowLightRawFrames:(NSArray<NSDictionary<NSString *, id> *> *)frames
                          dngPaths:(NSArray<NSString *> *)dngPaths
                            toPath:(NSString *)outPath
                          jpegPath:(NSString *)jpegPath
                         gridScale:(NSInteger)gridScale
                          progress:(nullable void (^)(NSString *stage, float fraction))progress
                      previewImage:(UIImage * _Nullable * _Nullable)previewOut;
/// Astrophotography (core/lowlight84_app.h LowLightStream): the frames are merged as they arrive. Begin with the
/// number of frames the capture will deliver and the output paths; returns "" or the reason it cannot run (library /
/// resources). Then +astroAddFrame: for every captured frame (rawFrameDictionary with a "path"; the bridge deletes the
/// file when it is done with it; the first prefixFrames are kept until the merge starts), on ONE serial queue; then
/// +finishAstroWithProgress: (Cancel = finish early: the frames merged so far). RCam's sky processing is on.
+ (NSString *)beginAstroWithPlannedFrames:(NSInteger)planned
                             prefixFrames:(NSInteger)prefix
                                   toPath:(NSString *)outPath
                                 jpegPath:(NSString *)jpegPath;
+ (BOOL)astroAddFrame:(NSDictionary<NSString *, id> *)frame;
+ (NSInteger)astroFramesMerged;
/// The merge so far -> DNG (outPath) + the Low Light JPEG with sky processing (jpegPath). +lowLightLastNote says why
/// when NO.
+ (BOOL)finishAstroWithProgress:(nullable void (^)(NSString *stage, float fraction))progress
                   previewImage:(UIImage * _Nullable * _Nullable)previewOut;
/// Drops an Astrophotography capture (its pending files are deleted).
+ (void)abortAstro;
/// RCam 8.4.167's Java side of the astro decision (core/lowlight84_app.h AstroJava, exact): call once per viewfinder
/// frame (monotonic time in seconds, the frame's gyro speed, the viewfinder exposure / ISO, front camera, zoom ratio,
/// Low Light mode, Astrophotography allowed). Returns @{ready (library read), tripod (RCam's flag), dark (eam.g), braced}.
+ (NSDictionary<NSString *, id> *)astroViewfinderFrameAtTime:(double)seconds
                                                gyroRadPerSec:(float)gyro
                                              exposureSeconds:(double)exposure
                                                          iso:(float)iso
                                                        front:(BOOL)front
                                                         zoom:(float)zoom
                                                   lowLight:(BOOL)lowLight
                                                 astroAllowed:(BOOL)astroAllowed;
/// eam.k: no viewfinder updates during a capture.
+ (void)astroFreeze:(BOOL)frozen;
/// gzy.d: the stability detectors restart (camera / mode change).
+ (void)astroResetDetectors;
/// eam.m(): RCam's tripod flag now (an Astrophotography shot when YES).
+ (BOOL)astroTripodFlag;
/// Low Light Pipeline (Settings > Low Light, UserDefaults "lowlight_pipeline": "v71" / "v84", absent =
/// automatic: RCam 7.1 when its library is imported, else RCam 8.4): with RCam 7.1 the planner, frame selection, hot
/// pixels, merge (core/rcam71: MFM on the CPU, or the Wiener merge for < 6 frames) and finishing of Low Light and
/// Astrophotography are Google Camera 7.1.015's (core/lowlight71_app.h); if the 7.1 library is missing or the 7.1
/// chain fails, RCam 8.4 runs instead and the log says why. With RCam 8.4 everything is as before.
/// The exposure (s) and ISO the app requests for each planned frame, after the device clamps and the astro options
/// (RCam 7.1's frame validity check compares every frame with it). Call before the capture; empty arrays = none.
+ (void)setLowLightRequestedExposures:(NSArray<NSNumber *> *)exposures isos:(NSArray<NSNumber *> *)isos;
/// "v71" / "v84": the pipeline that made the last Low Light / Astrophotography photo (or plan).
+ (NSString *)lowLightLastPipeline;
/// Summary of the last Low Light shot, or the reason it failed.
+ (NSString *)lowLightLastNote;
/// Its stage log (selection, AWB, hot pixels, merge, timings).
+ (NSString *)lowLightLastLog;
/// Frees the kept base frame (~25 MB at 12 MP sensors).
+ (void)releaseRcam84BaseFrame;

/// Render the LinearRaw DNG (same look as export JPEG), encode a JPEG preview
/// (longest side ≤ maxSide), and embed it as a DNG SubIFD so Photos can thumbnail
/// a DNG-only asset. Lightroom still reads the LinearRaw IFD0.
// Build the MPSGraph FFT plan for this sensor size ahead of the shutter.
// MPSGraph compiles on first use (~1100ms at 12MP) and that would otherwise land
// on the reference frame of the first burst. Safe to call repeatedly.
+ (void)prewarmFFTWidth:(NSInteger)width height:(NSInteger)height;

/// Create the Metal device, library and every compute pipeline state ahead of
/// the first capture. Idempotent; safe from any thread.
+ (void)prewarmGPU;

// Renders the tone-mapped (ISP) preview and embeds it as the DNG's JPEG SubIFD
// so Apple Photos can thumbnail. Returns the rendered preview as a UIImage (nil
// on failure) so the app can show the EXACT same tone-mapped image in-app that
// Photos and the exported JPEG use -- the three then always match.
+ (UIImage *)embedJPEGPreviewInDNG:(NSString *)dngPath
                           maxSide:(NSInteger)maxSide;

// Gyro-seeded global pre-alignment (IMU sensor fusion). Set the per-frame
// image-plane rigid seed before the next processDNGs/processRawFrames call; it is
// consumed by that call and then cleared. The array is 4 floats per burst frame
// -- {dx, dy, rot_radians, valid(0|1)} -- indexed by the absolute frame index, in
// reference-grey pixels. Pass nil or an empty array to clear. Only used when
// tuningParams["gyro_prealign_enabled"] is true; see Config::gyro_seed.
+ (void)setGyroSeed:(nullable NSArray<NSNumber *> *)seed;

@end

NS_ASSUME_NONNULL_END
