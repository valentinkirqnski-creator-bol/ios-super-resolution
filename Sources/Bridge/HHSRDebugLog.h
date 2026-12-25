#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// The per-run debug log: one text file for every merge the app runs (photos, Night mode, astrophotography, imported
/// DNGs), written automatically to Documents/HHSR Debug Logs/ ("HHSR debug 2026-12-25 16-20-33.txt"; Files app > On My
/// iPhone > FuzeFrame). It holds the settings, the time, RAM and CPU of every stage, the merge engine's own report
/// (steps, alignment, GPU time per shader) and a RAM / CPU timeline.
/// The file is also written while the run is going (about once a second), so a run iOS ends for memory leaves its log.
@interface HHSRDebugLog : NSObject

/// The shutter was pressed (the capture time in the log counts from here).
+ (void)markShutter;
/// Processing starts. mode: "Photo", "Night mode", ...; details: settings, one per line. Closes a run left open.
+ (void)begin:(NSString *)mode details:(NSString *)details;
/// The next stage starts (the running one ends). The merge engine's progress texts are accepted as they are. No-op
/// without a run.
+ (void)stage:(NSString *)name;
/// Text appended to the log as its own section.
+ (void)addSection:(NSString *)title text:(NSString *)text;
/// The run ended: the final file is written. No-op without a run.
+ (void)finish:(BOOL)success message:(NSString *)message;

/// Documents/HHSR Debug Logs
+ (NSString *)directoryPath;

@end

NS_ASSUME_NONNULL_END
