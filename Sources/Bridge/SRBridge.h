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
// Returns frames (NSNumber int), exposure_s, iso, tet_ms, clamped (BOOL), note (NSString); nil + *why on failure.
+ (nullable NSDictionary<NSString *, id> *)planNightShot:(NSDictionary<NSString *, NSNumber *> *)input
                                                     why:(NSString * _Nullable * _Nullable)why;

/// JPG finish (core/finish_hdr): decode the LinearRaw DNG in its own camera space and write a tone-mapped sRGB JPEG
/// -- shadows lifted, highlights compressed, sensor-clipped highlights rendered neutral rather than pink, and no
/// sharpening of any kind. The JPEG is tagged with the DNG's own orientation.
+ (BOOL)exportHDRJPEGFromLinearDNG:(NSString *)dngPath
                            toPath:(NSString *)jpgPath;

// Renders the same JPG finish (downscaled, longest side <= maxSide) and embeds it as the DNG's JPEG SubIFD so Apple
// Photos can thumbnail a DNG-only asset; raw editors still read the LinearRaw IFD0. Returns the rendered preview as a
// UIImage (nil on failure) so the app shows the EXACT same image in-app that Photos and the exported JPEG use.
+ (nullable UIImage *)embedJPEGPreviewInDNG:(NSString *)dngPath
                           maxSide:(NSInteger)maxSide;

@end

NS_ASSUME_NONNULL_END
