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

/// GCam 8.4 robustness ("GCam SABRE Robustness" toggle): Google Camera 8.4.167's libgcastartup.so is never bundled;
/// the user imports it once (the .so, the GCam 8.4.167 APK or the APKMirror .apkm), it is md5-checked and installed to
/// Application Support/gcam84 (excluded from backup). Slow for an .apkm (inflated in memory): call off the main thread.
/// Returns the status line ("Library: installed (md5 OK)", "Library: wrong file (md5 ...)", ...).
+ (NSString *)importGcam84LibraryFromPath:(NSString *)path;
/// "Library: installed (md5 OK)" / "Library: not installed" / "Library: wrong file (md5 ...)".
+ (NSString *)gcam84LibraryStatus;
/// The last shot's notice of the GCam 8.4 robustness toggle ("" = none): e.g. the library is not imported and the
/// photo was processed with the toggle OFF, or a comparison frame could not be processed.
+ (NSString *)gcam84RobustnessNotice;
/// The last shot's GCam 8.4 robustness diagnostics (device, values used, fraction of frames merged, GPU self-check).
+ (NSString *)gcam84RobustnessDiagnostics;

@end

NS_ASSUME_NONNULL_END
