#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <AVFoundation/AVFoundation.h>

NS_ASSUME_NONNULL_BEGIN

// Thin Objective-C facade over the portable C++ core. Every burst is merged by the app's one engine, RCam 6.1 MFM
// (core/rcam61/rcam61_pipeline.h), into a linear DNG.
@interface SRBridge : NSObject

// The most frames the merge engine merges (the first ones of a burst); captures need not take more.
+ (NSInteger)maxMergeFrames;

// Merges the given DNG burst (capture order; the first = the base frame) and writes the linear DNG to `outPath`
// (scale >= 1.5: the 2x grid; cropZoom > 1: the centred digital-zoom crop). `progress` is invoked on an arbitrary
// thread with (stageName, 0..1); a failure ends with the stage "RCam 6.1 MFM failed: <why>".
// On success, optionally returns a small sRGB preview UIImage (not the full DNG).
+ (BOOL)processDNGs:(NSArray<NSString *> *)paths
             toPath:(NSString *)outPath
              scale:(float)scale
           cropZoom:(float)cropZoom
       tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
           progress:(nullable void (^)(NSString *stage, float fraction))progress
        previewImage:(UIImage * _Nullable * _Nullable)previewOut;

// Same engine and output as processDNGs, but frames are already captured RAW Bayer buffers (normal photos, night
// mode, astrophotography). Each frame dictionary contains: data or path, width, height, bytesPerRow, cfa
// ([R,G,G,B] color indices), and metadata.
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

// Night mode: how many frames to take and at which exposure time / ISO (the lowlight shot planner,
// core/night/night_plan.h). Input keys: exposure_s, iso, target_offset_ev (the camera's auto exposure),
// min_exposure_s, max_exposure_s, min_iso, max_iso, focal_px (a 4032-wide frame), gyro_rad_s (< 0 = unknown).
// Also: tripod (BOOL), short_tet_ms (the exposure that keeps the bright lights, ms at min_iso; 0 = not measured).
// Returns frames (NSNumber int), exposure_s, iso, tet_ms, under_ev, clamped (BOOL), note (NSString); nil + *why on failure.
+ (nullable NSDictionary<NSString *, id> *)planNightShot:(NSDictionary<NSString *, NSNumber *> *)input
                                                     why:(NSString * _Nullable * _Nullable)why;

// Night mode: the level (0 .. 1) of the bright lights in a RAW frame dictionary (as processRawFrames takes them), and
// the exposure that keeps them, given the metered one and the frame's own (all exposures in the same unit). nil: the
// frame cannot be read.
+ (nullable NSNumber *)nightProtectedExposure:(NSDictionary<NSString *, id> *)frame
                                      metered:(double)metered
                                frameExposure:(double)frameExposure
                                        level:(nullable float *)level;

// Night mode: how fast the picture moves, from two RAW frame dictionaries like the above taken `ms` apart (nightmode::
// image_motion). ok (BOOL), subject / hand (px / ms of the full frame), note (NSString); nil: the frames cannot be read.
// `subject` goes to planNightShot as subject_px_ms when ok.
+ (nullable NSDictionary<NSString *, id> *)nightImageMotion:(NSDictionary<NSString *, id> *)first
                                                     second:(NSDictionary<NSString *, id> *)second
                                               milliseconds:(double)ms;

// Astrophotography like 7.1 (core/rcam71/night/astro71.h): the shot planned from one RAW frame at the auto exposure's
// setting. Input: target_offset_ev, min / max_exposure_s, min / max_iso. Returns frames, parts, part_s, iso, frame_s, dark
// (BOOL: dark enough) and note; nil + *why on failure. Needs the imported 7.1 library.
+ (nullable NSDictionary<NSString *, id> *)planAstroShot:(NSDictionary<NSString *, id> *)frame
                                                   input:(NSDictionary<NSString *, NSNumber *> *)input
                                                     why:(NSString * _Nullable * _Nullable)why;

/// JPG look (core/photo_look): decode the LinearRaw DNG in its own camera space and write a tone-mapped sRGB JPEG
/// -- shadows lifted, highlights compressed, sensor-clipped highlights rendered neutral rather than pink, and no
/// sharpening of any kind. The JPEG is tagged with the DNG's own orientation.
/// fullWidth x fullHeight (all three JPEG exports; 0 = off): a smaller picture (a zoomed 12 MP photo) is enlarged to
/// this size after the finishing: with RAISR from 2x on (the 8.4 finishing, and the 7.1 one when the 8.4 library is
/// imported), else with Lanczos-3.
+ (BOOL)exportHDRJPEGFromLinearDNG:(NSString *)dngPath
                            toPath:(NSString *)jpgPath
                         fullWidth:(NSInteger)fullWidth
                        fullHeight:(NSInteger)fullHeight;

// ---- RCam 8.4 Finishing (core/rcam84_jpeg.h): JPG export through our reproduction of the 8.4 finishing, with
// its own noise reduction, reading its tables from the user-imported 8.4 library (never bundled).
// Imports the library from a .so, the 8.4.167 APK or an .apkm bundle (md5-checked; kept in Application Support,
// excluded from backup). Returns the status line ("Library: installed (md5 OK)" / "Library: wrong file ..." / ...).
+ (NSString *)importRcam84LibraryFromPath:(NSString *)path;
// "Library: installed (md5 OK)" / "Library: not installed" / "Library: wrong file (md5 ...)" (reads the whole file).
+ (NSString *)rcam84LibraryStatus;
// The library file is present (no md5 check).
+ (BOOL)rcam84LibraryInstalled;
// Set right before processDNGs / processRawFrames: keep that burst's base frame (frame 0) for
// exportRcam84JPEGFromLinearDNG. Consumed by the next process call.
+ (void)setRcam84JPEGRequested:(BOOL)requested;
// The JPEG of the merged DNG (or its <stem>_reference.dng) through the 8.4 finishing. NO = not written:
// rcam84LastJPEGNote says why (the caller then uses its own JPG render and shows the reason). On success the note
// describes what ran, or says "RAISR skipped: ...".
+ (BOOL)exportRcam84JPEGFromLinearDNG:(NSString *)dngPath
                               toPath:(NSString *)jpgPath
                            fullWidth:(NSInteger)fullWidth
                           fullHeight:(NSInteger)fullHeight;
+ (NSString *)rcam84LastJPEGNote;

// ---- RCam 7.1 Night Finishing (core/rcam71_jpeg.h): JPG export through our reproduction of the 7.1.015 night
// finishing, reading its tables from the user-imported 7.1.015 library (never bundled). The same base frame
// (setRcam84JPEGRequested, releaseRcam84BaseFrame) and note (rcam84LastJPEGNote) as the 8.4 finishing.
+ (NSString *)importRcam71LibraryFromPath:(NSString *)path;
+ (NSString *)rcam71LibraryStatus;
+ (BOOL)rcam71LibraryInstalled;
+ (BOOL)exportRcam71JPEGFromLinearDNG:(NSString *)dngPath
                               toPath:(NSString *)jpgPath
                            fullWidth:(NSInteger)fullWidth
                           fullHeight:(NSInteger)fullHeight;
// Frees the kept base frame (once the shot's JPEGs are written).
+ (void)releaseRcam84BaseFrame;

// Renders the same JPG finish (downscaled, longest side <= maxSide) and embeds it as the DNG's JPEG SubIFD so Apple
// Photos can thumbnail a DNG-only asset; raw editors still read the LinearRaw IFD0. Returns the rendered preview as a
// UIImage (nil on failure) so the app shows the EXACT same image in-app that Photos and the exported JPEG use.
+ (nullable UIImage *)embedJPEGPreviewInDNG:(NSString *)dngPath
                           maxSide:(NSInteger)maxSide;

@end

/// Adds up the exposures of an astro shot's long frames as they arrive (FrameStack): `parts` RAW frame dictionaries (with
/// their pixels under "data") become one, written to a file, whose metadata is that of the one long exposure: the exposure
/// times added, the ISO and the noise profile divided. Not thread-safe.
@interface SRAstroStack : NSObject
- (instancetype)initWithParts:(NSInteger)parts;
/// nil: the long frame is not complete yet, or `failed` is set.
- (nullable NSDictionary<NSString *, id> *)addFrame:(NSDictionary<NSString *, id> *)frame toPath:(NSString *)path;
/// The unfinished frame of a stopped shot: as one frame (halves NO) or as two of half the exposures. Empty when there is
/// too little.
- (NSArray<NSDictionary<NSString *, id> *> *)finishWithPaths:(NSArray<NSString *> *)paths halves:(BOOL)halves;
@property (nonatomic, readonly, copy) NSString *failed;   // empty = no problem
@end

NS_ASSUME_NONNULL_END
