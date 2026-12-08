// CrashLog: on-device crash / kill diagnostics written to Documents/CrashLogs (visible in the Files app under
// On My iPhone > FuzeFrame > CrashLogs).
//
//  crash-<launch time>.txt      a crash of this session: signal (SIGSEGV / SIGBUS / SIGABRT / SIGTRAP = Swift fatal
//                               error / ...), fault address, backtrace, the main binary's load address + UUID, the
//                               last activity lines and the tail of the console (Swift's "Fatal error: ..." text).
//                               Also uncaught Objective-C exceptions (name, reason, stack) and C++ exceptions (what()).
//  crash-<launch time>-killed.txt  the previous session ended in the foreground with no crash (iOS kills apps silently
//                               for memory (jetsam) or watchdog): written at the next launch from that session's log.
//  session-<launch time>.log    activity lines (time, memory footprint, memory left before the iOS limit, text).
//  console-<launch time>.log    stdout + stderr of the session (the C++ pipeline's prints, Swift runtime messages);
//                               not redirected while a debugger is attached.
//  metrickit-*.json             Apple's own crash / hang / exit diagnostics (MetricKit), delivered on a later launch.
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface CrashLog : NSObject
/// Call once, first thing at launch (App.init): installs the handlers, checks how the previous session ended.
+ (void)install;
/// Appends one activity line (with time and memory) to the session log and the in-memory ring the crash report
/// prints. Thread-safe; repeated identical text is written once.
+ (void)breadcrumb:(NSString *)text;
/// The app left (YES) or returned to (NO) the foreground: a kill while not active is not reported as a crash.
+ (void)markBackground:(BOOL)background;
/// A one-time message about a report written for the PREVIOUS session (crash or kill), or nil.
+ (nullable NSString *)pendingReportMessage;
/// Documents/CrashLogs.
+ (NSString *)folderPath;
@end

NS_ASSUME_NONNULL_END
