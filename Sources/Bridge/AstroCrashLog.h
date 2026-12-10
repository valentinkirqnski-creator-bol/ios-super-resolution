#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Crash reports for Astrophotography / Night mode shots.
///
/// While a shot runs (beginSession ... endSession) everything about it is written to a session log: the settings,
/// timestamped events with the app's memory use, and the process's stderr (the Swift runtime's "Fatal error: ..."
/// message and libc++'s "terminating due to uncaught exception ..." land there). If the app crashes meanwhile:
///  - a signal (bad memory access, Swift trap, abort, ...) or an Objective-C exception appends the error and the
///    crashed thread's backtrace to the session log;
///  - a kill without a signal (iOS ending the app for memory, the watchdog) leaves the session log as it was.
/// On the next launch (install) a leftover session log becomes one report file in
/// Documents/Astro Crash Logs/ ("Astro crash 2026-12-10 21-04-33.txt", visible in the Files app) with the crash time,
/// the error message and the crash log. iOS's own crash diagnostic (MetricKit) is appended to the matching report
/// when iOS delivers it.
@interface AstroCrashLog : NSObject

/// At app start: turns a leftover session log into a report, installs the crash handlers, subscribes to MetricKit.
+ (void)install;
/// A shot starts. mode: "Astrophotography" / "Night mode"; details: its settings (one or more lines).
+ (void)beginSession:(NSString *)mode details:(NSString *)details;
/// A timestamped event of the running shot (with the app's memory use). No-op without a session.
+ (void)note:(NSString *)line;
/// The shot ended without a crash: its session log is deleted. No-op without a session.
+ (void)endSession:(NSString *)outcome;
/// True while a session is open.
+ (BOOL)isSessionActive;

/// Documents/Astro Crash Logs
+ (NSString *)directoryPath;
/// The report files, newest first.
+ (NSArray<NSString *> *)reportPaths;

@end

NS_ASSUME_NONNULL_END
