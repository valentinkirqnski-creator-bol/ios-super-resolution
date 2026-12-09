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

/// GCam 8.4 JPEG (core/gcam84_jpeg.h): our clean-room reproduction of Google Camera 8.4.167's finishing applied to
/// the merged DNG, GCam's luma / chroma denoisers off, finished at the merge size (12 MP at 1x, 48 MP at 2x).
/// Google's libgcastartup.so is never bundled: the user imports it once (the .so, the GCam 8.4.167 APK or the
/// APKMirror .apkm bundle). Checked by md5 (f5e5c600084a1f5cbd2214ad9884e179) and installed to
/// Application Support/gcam84/ (excluded from backup). Returns the status line ("Library: installed (md5 OK)", ...).
+ (NSString *)importGcam84LibraryFromPath:(NSString *)path;
/// "Library: installed (md5 OK)" / "Library: not installed" / "Library: wrong file (md5 ...)" (reads the file).
+ (NSString *)gcam84LibraryStatus;
/// Cheap check: an imported library file exists (the finishing md5-checks it when it loads it).
+ (BOOL)gcam84LibraryInstalled;
/// Before processDNGs / processRawFrames: keep the merge's reference frame (its metadata + raw) for the GCam JPEG.
/// Consumed by the next process call; the base frame is freed by +releaseGcam84BaseFrame or the next process call.
+ (void)setGcam84JPEGRequested:(BOOL)requested;
/// Which finishing +exportGcam84JPEGFromLinearDNG: runs: YES = the FuzeFrame finishing (built in, no library; also
/// used whenever the library is not imported), NO = the GCam 8.4 finishing from the imported library.
+ (void)setJPEGFinishingBuiltin:(BOOL)builtin;
/// YES = "GCam 8.4 Night Sight" JPEG finishing (GCam's FFCC AWB + Night Sight AE + its colour look, GCam's own
/// denoisers on); needs the library like "GCam 8.4": without it the FuzeFrame finishing runs and
/// +gcam84LastJPEGLabel says why. Falls back to the normal GCam 8.4 finishing (and says so) when GCam's AWB cannot
/// run on the shot's base frame.
+ (void)setJPEGFinishingNightSight:(BOOL)night;
/// The GCam 8.4 JPEG of the merged DNG `dngPath` (the last processed output, or its <stem>_reference.dng) to
/// `jpgPath`. NO when it cannot run (no library, no base frame, unsupported zoom, ...); +gcam84LastJPEGNote says why.
/// Peak memory at 48 MP ~1.8 GB (PC): call it after the merge has returned.
+ (BOOL)exportGcam84JPEGFromLinearDNG:(NSString *)dngPath
                               toPath:(NSString *)jpgPath;
/// Result of the last +exportGcam84JPEGFromLinearDNG: call (success summary or the reason it did not run).
+ (NSString *)gcam84LastJPEGNote;
/// Short label of what made the last JPEG ("FuzeFrame finishing", "GCam 8.4 Night Sight finishing", ... with the
/// reason when a requested finishing could not run), for the save message.
+ (NSString *)gcam84LastJPEGLabel;

/// Night Sight mode (core/nightsight84_app.h): GCam 8.4.167's shot planner on a metering RAW frame (a
/// rawFrameDictionary from CameraModel), with the device's exposure limits and the gyro's mean angular speed (rad/s,
/// < 0 = unknown). Returns @{ok, why | note, tripod, frames: [@{exposure (s), iso, clamped}]}. Needs the library.
+ (NSDictionary<NSString *, id> *)planNightSightWithMeteringFrame:(NSDictionary<NSString *, id> *)frame
                                    gyroRadPerSec:(double)gyro
                                      minExposure:(double)minExposure
                                      maxExposure:(double)maxExposure
                                           minISO:(float)minISO
                                           maxISO:(float)maxISO
                                          focalPx:(double)focalPx
                                            astro:(BOOL)astro;
/// The Night Sight shot: frame selection (ux_mode 4), GCam AWB, hot pixels, GCam 8.4 SABRE merge (Metal), Night
/// Sight finishing. Captured frames (rawFrameDictionary) or, when fewer than 2 are given, DNG paths. Writes the merge
/// to `outPath` (linear DNG) and the Night Sight JPEG to `jpegPath`. NO on failure; +nightSightLastNote says why.
+ (BOOL)processNightSightRawFrames:(NSArray<NSDictionary<NSString *, id> *> *)frames
                          dngPaths:(NSArray<NSString *> *)dngPaths
                            toPath:(NSString *)outPath
                          jpegPath:(NSString *)jpegPath
                          progress:(nullable void (^)(NSString *stage, float fraction))progress
                      previewImage:(UIImage * _Nullable * _Nullable)previewOut;
/// Astrophotography (core/nightsight84_app.h NightSightStream): the frames are merged as they arrive. Begin with the
/// number of frames the capture will deliver and the output paths; returns "" or the reason it cannot run (library /
/// resources). Then +astroAddFrame: for every captured frame (rawFrameDictionary with a "path"; the bridge deletes the
/// file when it is done with it; the first prefixFrames are kept until the merge starts), on ONE serial queue; then
/// +finishAstroWithProgress: (Cancel = finish early: the frames merged so far). GCam's sky processing is on.
+ (NSString *)beginAstroWithPlannedFrames:(NSInteger)planned
                             prefixFrames:(NSInteger)prefix
                                   toPath:(NSString *)outPath
                                 jpegPath:(NSString *)jpegPath;
+ (BOOL)astroAddFrame:(NSDictionary<NSString *, id> *)frame;
+ (NSInteger)astroFramesMerged;
/// The merge so far -> DNG (outPath) + the Night Sight JPEG with sky processing (jpegPath). +nightSightLastNote says why
/// when NO.
+ (BOOL)finishAstroWithProgress:(nullable void (^)(NSString *stage, float fraction))progress
                   previewImage:(UIImage * _Nullable * _Nullable)previewOut;
/// Drops an Astrophotography capture (its pending files are deleted).
+ (void)abortAstro;
/// GCam 8.4.167's Java side of the astro decision (core/nightsight84_app.h AstroJava, exact): call once per viewfinder
/// frame (monotonic time in seconds, the frame's gyro speed, the viewfinder exposure / ISO, front camera, zoom ratio,
/// Night Sight mode, Astrophotography allowed). Returns @{ready (library read), tripod (GCam's flag), dark (eam.g), braced}.
+ (NSDictionary<NSString *, id> *)astroViewfinderFrameAtTime:(double)seconds
                                                gyroRadPerSec:(float)gyro
                                              exposureSeconds:(double)exposure
                                                          iso:(float)iso
                                                        front:(BOOL)front
                                                         zoom:(float)zoom
                                                   nightSight:(BOOL)nightSight
                                                 astroAllowed:(BOOL)astroAllowed;
/// eam.k: no viewfinder updates during a capture.
+ (void)astroFreeze:(BOOL)frozen;
/// gzy.d: the stability detectors restart (camera / mode change).
+ (void)astroResetDetectors;
/// eam.m(): GCam's tripod flag now (an Astrophotography shot when YES).
+ (BOOL)astroTripodFlag;
/// Summary of the last Night Sight shot, or the reason it failed.
+ (NSString *)nightSightLastNote;
/// Its stage log (selection, AWB, hot pixels, merge, timings).
+ (NSString *)nightSightLastLog;
/// Frees the kept base frame (~25 MB at 12 MP sensors).
+ (void)releaseGcam84BaseFrame;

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
