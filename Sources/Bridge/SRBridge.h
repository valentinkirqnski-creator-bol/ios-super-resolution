#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>

NS_ASSUME_NONNULL_BEGIN

// Thin Objective-C facade over FuzeFrame's only processing engine: our reproduction of Google Camera 8.4.167's SABRE
// merge (core/gcam84/sabre) and its GCam 8.4 finishing (core/gcam84/finish). There is no fallback engine: when SABRE
// cannot run for a shot, nothing is written and +gcam84LastFailure says why.
@interface SRBridge : NSObject

// Decodes the given DNG burst paths (the first 8, in order; GCam 8.4's own frame selection then picks the base frame
// and the merge order, tuning "gcam84_frame_selection", default on) and runs SABRE. Writes the SABRE
// Adobe-layout DNG to `outPath` (stress test: <stem>_stress_robustON.dng / _robustOFF.dng instead), the mask PNGs
// beside it when requested, and in JPEG mode (tuning "gcam84_sabre_jpeg") <stem>.gcam84.jpg through the GCam 8.4
// finishing. scale <= 1.5 -> 1x (12 MP merge), else 2x (48 MP). `progress` is invoked on an arbitrary thread with
// (stageName, 0..1). On success, optionally returns the small preview (the DNG's preview) as a UIImage.
+ (BOOL)processDNGs:(NSArray<NSString *> *)paths
             toPath:(NSString *)outPath
              scale:(float)scale
       tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
           progress:(nullable void (^)(NSString *stage, float fraction))progress
        previewImage:(UIImage * _Nullable * _Nullable)previewOut;

// Same engine and outputs as processDNGs, but frames are already captured RAW Bayer buffers. Each frame dictionary
// contains: data or path, width, height, bytesPerRow, cfa ([R,G,G,B] color indices), and metadata.
+ (BOOL)processRawFrames:(NSArray<NSDictionary<NSString *, id> *> *)frames
                  toPath:(NSString *)outPath
                   scale:(float)scale
            tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
                progress:(nullable void (^)(NSString *stage, float fraction))progress
             previewImage:(UIImage * _Nullable * _Nullable)previewOut;

/// GCam 8.4 SABRE: Google Camera 8.4.167's libgcastartup.so is never bundled; the user imports it once (the .so, the
/// GCam 8.4.167 APK or the APKMirror .apkm bundle, whose base.apk holds lib/arm64-v8a/libgcastartup.so). Checked by
/// md5 (f5e5c600084a1f5cbd2214ad9884e179) and installed to Application Support/gcam84/ (excluded from backup).
/// Returns the status line ("Library: installed (md5 OK)", "Library: wrong file (md5 ...)", ...).
+ (NSString *)importGcam84LibraryFromPath:(NSString *)path;
/// "Library: installed (md5 OK)" / "Library: not installed" / "Library: wrong file (md5 ...)".
+ (NSString *)gcam84LibraryStatus;
/// Why GCam 8.4 SABRE could not run for the last processed burst (empty if it ran).
+ (NSString *)gcam84LastFailure;
/// Why the GCam 8.4 finishing (JPEG) failed for the last processed burst although SABRE ran (empty if the JPEG was
/// written or not requested). The SABRE DNG exists in that case.
+ (NSString *)gcam84LastFinishError;
/// File name of the failure report written for the last processed burst (<yyyyMMdd-HHmmss>_gcam84_error.txt in the
/// app's Documents folder, visible in the Files app), or empty if none was written. Written when SABRE could not run
/// (the full reason, incl. a Metal compile log, the device, the library status and the frames) or when its JPEG
/// finishing failed. When an empty-output guard fired (the GPU returned zeros: the finishing was re-run on the CPU,
/// or SABRE refused to save a black DNG) a diagnostics file <yyyyMMdd-HHmmss>_gcam84_diag.txt is written as well; its
/// name is returned here when no failure report was written.
+ (NSString *)gcam84LastReportName;

@end

NS_ASSUME_NONNULL_END
