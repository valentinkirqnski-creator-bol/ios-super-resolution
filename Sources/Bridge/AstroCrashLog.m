// AstroCrashLog.m - see AstroCrashLog.h.
//
// The crash handlers only touch pre-opened file descriptors with write() / backtrace_symbols_fd(), the usual
// async-signal-safe subset; everything that needs Foundation (formatting the report) happens on the next launch.
#import "AstroCrashLog.h"

#import <MetricKit/MetricKit.h>
#import <UIKit/UIKit.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <os/proc.h>
#include <signal.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

// ------------------------------------------------------------------------------------------------ crash-time state
static volatile sig_atomic_t g_active = 0;      // a session is open
static volatile int g_fd = -1;                  // the session log (O_APPEND)
static volatile int g_saved_stderr = -1;        // stderr before the session redirected it
static volatile sig_atomic_t g_in_crash = 0;
static double g_start_time = 0;                 // CFAbsoluteTime of beginSession
static NSLock *g_lock;
static NSUncaughtExceptionHandler *g_prev_exception_handler = NULL;

static const int kSignals[] = {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE, SIGSYS};
#define kSignalCount ((int)(sizeof(kSignals) / sizeof(kSignals[0])))
static struct sigaction g_prev_actions[kSignalCount];

static void put_str(int fd, const char *s) {
    if (fd < 0 || !s) return;
    size_t n = strlen(s);
    while (n > 0) {
        ssize_t w = write(fd, s, n);
        if (w <= 0) return;
        s += w;
        n -= (size_t)w;
    }
}

static void put_u64(int fd, unsigned long long v, int base) {
    char buf[32];
    int i = (int)sizeof(buf) - 1;
    buf[i] = 0;
    if (v == 0) buf[--i] = '0';
    while (v > 0 && i > 0) {
        unsigned d = (unsigned)(v % (unsigned)base);
        buf[--i] = (char)(d < 10 ? '0' + d : 'a' + d - 10);
        v /= (unsigned)base;
    }
    if (base == 16) put_str(fd, "0x");
    put_str(fd, buf + i);
}

static const char *signal_name(int sig) {
    switch (sig) {
        case SIGABRT: return "SIGABRT (abort: a fatal error or an uncaught C++ exception)";
        case SIGSEGV: return "SIGSEGV (bad memory access)";
        case SIGBUS:  return "SIGBUS (bad memory access)";
        case SIGILL:  return "SIGILL (illegal instruction)";
        case SIGTRAP: return "SIGTRAP (Swift runtime error / trap, e.g. a failed conversion or a nil unwrap)";
        case SIGFPE:  return "SIGFPE (arithmetic error)";
        case SIGSYS:  return "SIGSYS (bad system call)";
        default:      return "signal";
    }
}

static void crash_signal_handler(int sig, siginfo_t *info, void *uap) {
    (void)uap;
    if (!g_in_crash && g_active && g_fd >= 0) {
        g_in_crash = 1;
        const int fd = g_fd;
        struct timeval tv;
        gettimeofday(&tv, NULL);
        put_str(fd, "\n=== CRASH ===\n");
        put_str(fd, "Crash unix time: ");
        put_u64(fd, (unsigned long long)tv.tv_sec, 10);
        put_str(fd, "\nError: ");
        put_str(fd, signal_name(sig));
        put_str(fd, "\nSignal: ");
        put_u64(fd, (unsigned long long)sig, 10);
        if (info) {
            put_str(fd, ", code ");
            put_u64(fd, (unsigned long long)(unsigned)info->si_code, 10);
            put_str(fd, ", fault address ");
            put_u64(fd, (unsigned long long)(uintptr_t)info->si_addr, 16);
        }
        put_str(fd, "\n--- Crash log: backtrace of the crashed thread ---\n");
        void *frames[128];
        const int n = backtrace(frames, 128);
        backtrace_symbols_fd(frames, n, fd);
        put_str(fd, "=== END ===\n");
        fsync(fd);
    }
    // Hand the signal to the previous handler / the default action, so iOS still writes its own crash report.
    for (int i = 0; i < kSignalCount; ++i) {
        if (kSignals[i] == sig) {
            sigaction(sig, &g_prev_actions[i], NULL);
            break;
        }
    }
    raise(sig);
}

static void crash_exception_handler(NSException *e) {
    if (!g_in_crash && g_active && g_fd >= 0) {
        g_in_crash = 1;
        const int fd = g_fd;
        NSMutableString *s = [NSMutableString string];
        [s appendFormat:@"\n=== CRASH ===\nCrash unix time: %lld\n", (long long)time(NULL)];
        [s appendFormat:@"Error: Objective-C exception %@: %@\n", e.name, e.reason ?: @"(no reason)"];
        [s appendString:@"--- Crash log: call stack of the exception ---\n"];
        for (NSString *line in e.callStackSymbols) [s appendFormat:@"%@\n", line];
        [s appendString:@"=== END ===\n"];
        put_str(fd, s.UTF8String);
        fsync(fd);
        g_in_crash = 0;   // the abort that follows adds its own backtrace
    }
    if (g_prev_exception_handler) g_prev_exception_handler(e);
}

// ------------------------------------------------------------------------------------------------ helpers
static NSString *SessionDir(void) {
    NSString *base = NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES).firstObject;
    return [base stringByAppendingPathComponent:@"AstroCrashSession"];
}
static NSString *SessionPath(void) { return [SessionDir() stringByAppendingPathComponent:@"session.log"]; }

static NSString *TimestampString(NSDate *d, NSString *format) {
    NSDateFormatter *f = [[NSDateFormatter alloc] init];
    f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.dateFormat = format;
    return [f stringFromDate:d];
}

static NSString *MachineModel(void) {
    struct utsname u;
    if (uname(&u) != 0) return @"?";
    return [NSString stringWithUTF8String:u.machine] ?: @"?";
}

static double FootprintMB(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return -1;
    return (double)info.phys_footprint / 1048576.0;
}

static double AvailableMB(void) {
    if (@available(iOS 13.0, *)) return (double)os_proc_available_memory() / 1048576.0;
    return -1;
}

/// Main executable load address + UUID (what a symbolicator needs to turn the backtrace into function names).
static NSString *ImageInfo(void) {
    const struct mach_header *h = _dyld_get_image_header(0);
    if (!h) return @"";
    NSMutableString *s = [NSMutableString stringWithFormat:@"Main binary: %s load address %p slide 0x%lx",
                          _dyld_get_image_name(0), (const void *)h, (unsigned long)_dyld_get_image_vmaddr_slide(0)];
    const uint8_t *p = (const uint8_t *)h + (h->magic == MH_MAGIC_64 ? sizeof(struct mach_header_64) : sizeof(struct mach_header));
    for (uint32_t i = 0; i < h->ncmds; ++i) {
        const struct load_command *lc = (const struct load_command *)p;
        if (lc->cmd == LC_UUID) {
            const uint8_t *u = ((const struct uuid_command *)lc)->uuid;
            [s appendFormat:@" UUID %02X%02X%02X%02X-%02X%02X-%02X%02X-%02X%02X-%02X%02X%02X%02X%02X%02X",
             u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]];
            break;
        }
        p += lc->cmdsize;
    }
    return s;
}

static NSString *FirstLineContaining(NSString *text, NSArray<NSString *> *needles) {
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
        for (NSString *n in needles) {
            if ([line rangeOfString:n].location != NSNotFound) {
                return [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
            }
        }
    }
    return nil;
}

static NSString *LastLineContaining(NSString *text, NSArray<NSString *> *needles) {
    NSArray<NSString *> *lines = [text componentsSeparatedByString:@"\n"];
    // Only the tail: an old message far before the crash is not its cause.
    const NSInteger from = MAX((NSInteger)0, (NSInteger)lines.count - 60);
    for (NSInteger i = (NSInteger)lines.count - 1; i >= from; --i) {
        for (NSString *n in needles) {
            if ([lines[(NSUInteger)i] rangeOfString:n].location != NSNotFound) {
                return [lines[(NSUInteger)i] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
            }
        }
    }
    return nil;
}

// ------------------------------------------------------------------------------------------------ MetricKit
API_AVAILABLE(ios(14.0))
@interface AstroCrashMetricSubscriber : NSObject <MXMetricManagerSubscriber>
@end

@implementation AstroCrashMetricSubscriber
- (void)didReceiveDiagnosticPayloads:(NSArray<MXDiagnosticPayload *> *)payloads API_AVAILABLE(ios(14.0)) {
    for (MXDiagnosticPayload *p in payloads) {
        if (p.crashDiagnostics.count == 0) continue;
        const double begin = p.timeStampBegin.timeIntervalSince1970 - 120.0;
        const double end = p.timeStampEnd.timeIntervalSince1970 + 120.0;
        for (NSString *path in [AstroCrashLog reportPaths]) {
            NSString *text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
            if (!text || [text rangeOfString:@"=== iOS crash diagnostic (MetricKit) ==="].location != NSNotFound) continue;
            NSString *t = FirstLineContaining(text, @[ @"Crash unix time:" ]);
            const double ct = t ? [[t substringFromIndex:[t rangeOfString:@":"].location + 1] doubleValue] : 0;
            if (ct < begin || ct > end) continue;
            NSMutableString *add = [NSMutableString stringWithString:@"\n\n=== iOS crash diagnostic (MetricKit) ===\n"];
            for (MXCrashDiagnostic *c in p.crashDiagnostics) {
                NSString *json = [[NSString alloc] initWithData:c.JSONRepresentation encoding:NSUTF8StringEncoding];
                [add appendFormat:@"%@\n", json ?: @""];
            }
            NSFileHandle *fh = [NSFileHandle fileHandleForWritingAtPath:path];
            [fh seekToEndOfFile];
            [fh writeData:[add dataUsingEncoding:NSUTF8StringEncoding]];
            [fh closeFile];
        }
    }
}
@end

static id g_metric_subscriber = nil;

// ------------------------------------------------------------------------------------------------ AstroCrashLog
@implementation AstroCrashLog

+ (NSString *)directoryPath {
    NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
    return [docs stringByAppendingPathComponent:@"Astro Crash Logs"];
}

+ (NSArray<NSString *> *)reportPaths {
    NSString *dir = [self directoryPath];
    NSArray<NSString *> *names = [NSFileManager.defaultManager contentsOfDirectoryAtPath:dir error:nil] ?: @[];
    NSMutableArray<NSString *> *out = [NSMutableArray array];
    for (NSString *n in names) {
        if ([n hasSuffix:@".txt"]) [out addObject:[dir stringByAppendingPathComponent:n]];
    }
    // Names carry the timestamp (yyyy-MM-dd HH-mm-ss): newest first by name.
    [out sortUsingComparator:^NSComparisonResult(NSString *a, NSString *b) { return [b compare:a]; }];
    return out;
}

+ (BOOL)isSessionActive { return g_active != 0; }

/// A leftover session log = the app ended during a shot: write the report.
+ (void)finalizeLeftoverSession {
    NSString *path = SessionPath();
    if (![NSFileManager.defaultManager fileExistsAtPath:path]) return;
    NSString *log = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil] ?: @"";
    NSDictionary *attrs = [NSFileManager.defaultManager attributesOfItemAtPath:path error:nil];
    NSDate *when = attrs.fileModificationDate ?: [NSDate date];
    // The crash block(s) the handlers appended (an exception writes one, the abort after it a second).
    const NSRange cr = [log rangeOfString:@"\n=== CRASH ===\n"];
    NSString *crashPart = cr.location == NSNotFound ? @"" : [log substringFromIndex:cr.location];
    NSString *beforeCrash = cr.location == NSNotFound ? log : [log substringToIndex:cr.location];
    NSString *crashTimeLine = FirstLineContaining(crashPart, @[ @"Crash unix time:" ]);
    if (crashTimeLine) {
        const double t = [[crashTimeLine substringFromIndex:[crashTimeLine rangeOfString:@":"].location + 1] doubleValue];
        if (t > 0) when = [NSDate dateWithTimeIntervalSince1970:t];
    }
    NSString *mode = FirstLineContaining(log, @[ @"Mode: " ]);
    mode = mode ? [mode substringFromIndex:6] : @"Astrophotography";

    // The error message: the runtime's own message when it printed one, else the signal / exception, else a kill.
    NSString *error = nil;
    // The runtime's message is the last one printed before the crash (the Swift runtime / libc++ write it to stderr).
    NSString *runtime = crashPart.length == 0 ? nil
        : LastLineContaining(beforeCrash, @[ @"Fatal error", @"fatal error", @"libc++abi", @"Terminating app",
                                             @"Assertion failed", @"Precondition failed" ]);
    NSString *signalLine = FirstLineContaining(crashPart, @[ @"Error: " ]);
    if (signalLine && [signalLine hasPrefix:@"Error: "]) signalLine = [signalLine substringFromIndex:7];
    if (runtime && signalLine) error = [NSString stringWithFormat:@"%@\n       %@", runtime, signalLine];
    else if (runtime) error = runtime;
    else if (signalLine) error = signalLine;
    else {
        error = @"The app ended without a catchable error: most likely iOS ended it for using too much memory (jetsam) "
                @"or the watchdog stopped it (or it was swiped away in the app switcher during the shot). The last "
                @"events and memory readings before the end are in the log below; the crash time is the time of the "
                @"last log entry.";
    }

    NSString *dir = [self directoryPath];
    [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    NSString *name = [NSString stringWithFormat:@"%@ crash %@.txt",
                      [mode hasPrefix:@"Night"] ? @"Night" : @"Astro", TimestampString(when, @"yyyy-MM-dd HH-mm-ss")];
    NSString *out = [dir stringByAppendingPathComponent:name];
    NSMutableString *r = [NSMutableString string];
    [r appendFormat:@"FuzeFrame %@ crash report\n", mode];
    [r appendFormat:@"Crash time: %@ (%@)\n", TimestampString(when, @"yyyy-MM-dd HH:mm:ss"),
                    NSTimeZone.localTimeZone.abbreviation ?: @"local time"];
    [r appendFormat:@"Error: %@\n", error];
    [r appendFormat:@"Report written: %@ (next app launch)\n\n", TimestampString([NSDate date], @"yyyy-MM-dd HH:mm:ss")];
    [r appendString:@"=== Session log (settings, events, stderr) and crash log ===\n"];
    [r appendString:log];
    [r writeToFile:out atomically:YES encoding:NSUTF8StringEncoding error:nil];
    [NSFileManager.defaultManager removeItemAtPath:path error:nil];
}

+ (void)install {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_lock = [[NSLock alloc] init];
        [self finalizeLeftoverSession];

        // An alternate stack, so a stack overflow can still be reported.
        static uint8_t altstack[64 * 1024];
        stack_t ss;
        ss.ss_sp = altstack;
        ss.ss_size = sizeof(altstack);
        ss.ss_flags = 0;
        sigaltstack(&ss, NULL);
        for (int i = 0; i < kSignalCount; ++i) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_sigaction = crash_signal_handler;
            sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
            sigemptyset(&sa.sa_mask);
            sigaction(kSignals[i], &sa, &g_prev_actions[i]);
        }
        g_prev_exception_handler = NSGetUncaughtExceptionHandler();
        NSSetUncaughtExceptionHandler(&crash_exception_handler);

        // Memory warnings during a shot: the usual warning sign before iOS ends the app for memory.
        [NSNotificationCenter.defaultCenter addObserverForName:UIApplicationDidReceiveMemoryWarningNotification
                                                        object:nil
                                                         queue:nil
                                                    usingBlock:^(NSNotification *n) {
            (void)n;
            [AstroCrashLog note:@"iOS memory warning"];
        }];

        if (@available(iOS 14.0, *)) {
            g_metric_subscriber = [[AstroCrashMetricSubscriber alloc] init];
            [MXMetricManager.sharedManager addSubscriber:g_metric_subscriber];
        }
    });
}

+ (void)beginSession:(NSString *)mode details:(NSString *)details {
    [self install];
    [g_lock lock];
    if (g_active) [self closeSessionLocked:YES];
    [NSFileManager.defaultManager createDirectoryAtPath:SessionDir() withIntermediateDirectories:YES attributes:nil error:nil];
    const int fd = open(SessionPath().fileSystemRepresentation, O_CREAT | O_TRUNC | O_WRONLY | O_APPEND, 0644);
    if (fd < 0) { [g_lock unlock]; return; }
    g_start_time = CFAbsoluteTimeGetCurrent();
    NSDictionary *info = NSBundle.mainBundle.infoDictionary;
    NSMutableString *h = [NSMutableString string];
    [h appendFormat:@"Mode: %@\n", mode];
    [h appendFormat:@"Session started: %@ (%@)\n", TimestampString([NSDate date], @"yyyy-MM-dd HH:mm:ss.SSS"),
                    NSTimeZone.localTimeZone.abbreviation ?: @"local time"];
    [h appendFormat:@"App: %@ %@ (build %@)\n", info[@"CFBundleName"] ?: @"FuzeFrame",
                    info[@"CFBundleShortVersionString"] ?: @"?", info[@"CFBundleVersion"] ?: @"?"];
    [h appendFormat:@"Device: %@, iOS %@, RAM %.1f GB\n", MachineModel(), UIDevice.currentDevice.systemVersion,
                    (double)NSProcessInfo.processInfo.physicalMemory / 1073741824.0];
    [h appendFormat:@"%@\n", ImageInfo()];
    [h appendFormat:@"Settings:\n%@\n", details];
    [h appendString:@"--- Events (time since start, app memory footprint / memory still available) ---\n"];
    put_str(fd, h.UTF8String);
    g_fd = fd;
    // stderr into the log: the Swift runtime's and libc++'s fatal messages, and the merge's own log lines.
    fflush(stderr);
    g_saved_stderr = dup(STDERR_FILENO);
    dup2(fd, STDERR_FILENO);
    g_active = 1;
    [g_lock unlock];
}

+ (void)note:(NSString *)line {
    if (!g_active) return;
    const double t = CFAbsoluteTimeGetCurrent() - g_start_time;
    NSString *s = [NSString stringWithFormat:@"[%@ +%8.3fs] mem %.0f MB / avail %.0f MB | %@\n",
                   TimestampString([NSDate date], @"HH:mm:ss.SSS"), t, FootprintMB(), AvailableMB(), line];
    [g_lock lock];
    if (g_active && g_fd >= 0) put_str(g_fd, s.UTF8String);
    [g_lock unlock];
}

+ (void)endSession:(NSString *)outcome {
    if (!g_active) return;
    [self note:[NSString stringWithFormat:@"session ended: %@", outcome]];
    [g_lock lock];
    [self closeSessionLocked:NO];
    [g_lock unlock];
}

/// g_lock held. keepFile: leave the log (a new session replaces an unfinished one: nothing crashed, so delete).
+ (void)closeSessionLocked:(BOOL)keepFile {
    g_active = 0;
    fflush(stderr);
    if (g_saved_stderr >= 0) {
        dup2(g_saved_stderr, STDERR_FILENO);
        close(g_saved_stderr);
        g_saved_stderr = -1;
    }
    if (g_fd >= 0) {
        close(g_fd);
        g_fd = -1;
    }
    (void)keepFile;
    [NSFileManager.defaultManager removeItemAtPath:SessionPath() error:nil];
}

@end
