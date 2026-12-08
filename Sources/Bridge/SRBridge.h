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
/// The GCam 8.4 JPEG of the merged DNG `dngPath` (the last processed output, or its <stem>_reference.dng) to
/// `jpgPath`. NO when it cannot run (no library, no base frame, unsupported zoom, ...); +gcam84LastJPEGNote says why.
/// Peak memory at 48 MP ~1.8 GB (PC): call it after the merge has returned.
+ (BOOL)exportGcam84JPEGFromLinearDNG:(NSString *)dngPath
                               toPath:(NSString *)jpgPath;
/// Result of the last +exportGcam84JPEGFromLinearDNG: call (success summary or the reason it did not run).
+ (NSString *)gcam84LastJPEGNote;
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
