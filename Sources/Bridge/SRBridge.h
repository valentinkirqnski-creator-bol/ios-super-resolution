#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <AVFoundation/AVFoundation.h>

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

// Calls -[AVCapturePhotoOutput capturePhotoWithSettings:delegate:] and catches an Objective-C exception (AVFoundation
// raises one for a settings combination the camera refuses; Swift cannot catch it and the app would end).
// Returns nil when the request was submitted, else the exception's reason.
+ (nullable NSString *)capturePhotoCatchingException:(AVCapturePhotoOutput *)output
                                            settings:(AVCapturePhotoSettings *)settings
                                            delegate:(id<AVCapturePhotoCaptureDelegate>)delegate;

// Night mode: how many frames to take and at which exposure time / ISO (Google Camera's Low Light planner,
// core/night/night_plan.h). Input keys: exposure_s, iso, target_offset_ev (the camera's auto exposure),
// min_exposure_s, max_exposure_s, min_iso, max_iso, focal_px (a 4032-wide frame), gyro_rad_s (< 0 = unknown).
// Returns frames (NSNumber int), exposure_s, iso, tet_ms, clamped (BOOL), note (NSString); nil + *why on failure.
+ (nullable NSDictionary<NSString *, id> *)planNightShot:(NSDictionary<NSString *, NSNumber *> *)input
                                                     why:(NSString * _Nullable * _Nullable)why;

// Astrophotography: the processRawFrames algorithm, merging while the capture runs. `provider(index)` is called on
// worker threads, in increasing index order (frame 0 first, on the calling thread); it blocks until that frame
// dictionary exists and returns nil once the capture has ended without it (those frames are skipped). Runs until
// every planned index has been asked for, so return nil promptly once the capture is over.
+ (BOOL)processRawFrameStream:(NSInteger)plannedFrames
                     provider:(NSDictionary<NSString *, id> * _Nullable (^)(NSInteger index))provider
                       toPath:(NSString *)outPath
                        scale:(float)scale
                     cropZoom:(float)cropZoom
                 tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
                     progress:(nullable void (^)(NSString *stage, float fraction))progress
                 previewImage:(UIImage * _Nullable * _Nullable)previewOut;

/// Decode our LinearRaw Deflate DNG and write a calibrated sRGB JPEG.
/// Uses the same renderer as the embedded DNG preview. No CI sharpen or NR.
/// RCam 8.4 finishing for JPEG output: when the tuning has "rcam84_finish_jpeg" = YES, processDNGs / processRawFrames
/// also write <outPath without .dng>.rcam84.jpg (the RCam 8.4.167 finishing reproduction, as the FuzeFrame MFM
/// replica; "rcam84_lowlight" = Low Light finishing). Google's library is imported by the user (never bundled).
+ (NSString *)importRcam84LibraryFromPath:(NSString *)path;
+ (NSString *)rcam84LibraryStatus;
/// Why the last requested RCam 8.4 finishing did not run (empty when it ran or was not requested).
+ (NSString *)rcam84LastFinishNote;
/// Settings > Learned Robustness (core/learned_rob.h): the user's compiled Core ML model (a .zip of its .mlmodelc
/// folder, or the folder), kept in Application Support/learned_robustness/ (excluded from backup, never bundled). With
/// the tuning key "learned_rob" on, its weight replaces the 6.3 robustness mask per frame; without a usable model the
/// burst fails. Returns the status line.
+ (NSString *)importLearnedRobustnessModelFromPath:(NSString *)path;
/// "Learned model: installed" / "not imported" / "cannot load (...)".
+ (NSString *)learnedRobustnessStatus;
/// Settings > Calibrated Noise Model (core/devnoise.h): the user's device noise table (text, core/devnoise.h format),
/// copied to Application Support/devnoise/ (excluded from backup, never bundled). With the tuning key
/// "device_noise_model" on, the phone's calibrated per-site model at the frame's ISO replaces the DNG NoiseProfile;
/// cameras not in the table keep the NoiseProfile. Returns the status line.
+ (NSString *)importDeviceNoiseFromPath:(NSString *)path;
/// "Noise table: installed, N cameras of M devices; this phone: ..." / "Noise table: not installed".
+ (NSString *)deviceNoiseStatus;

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
