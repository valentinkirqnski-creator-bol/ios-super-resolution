// CrashLog.mm - see CrashLog.h.
//
// The signal handler only uses async-signal-safe calls (open / write / read / lseek / close / raise / sigaction) plus
// backtrace() / backtrace_symbols_fd(), which write straight to the file descriptor without allocating on Apple's
// libc. Everything it prints that needs formatting (versions, paths, UUID) is formatted at install time.
#import "CrashLog.h"
#import <MetricKit/MetricKit.h>
#import <UIKit/UIKit.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include <execinfo.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach/mach.h>
#include <os/lock.h>
#include <os/proc.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#ifndef P_TRACED
#define P_TRACED 0x00000800   // sys/proc.h: the process is being traced (a debugger is attached)
#endif

namespace {

// ---- precomputed state (formatted at install, read by the handlers) ------------------------------------------------
char g_dir[1024];
char g_crash_path[1200];      // crash-<stamp>.txt of THIS session
char g_state_path[1200];      // session.state: "running <stamp>" / "background <stamp>" / "crashed <crash path>"
char g_console_path[1200];    // console-<stamp>.log (empty when stdout / stderr were not redirected)
char g_header[3072];          // app / device / binary lines
std::atomic<int> g_report_started{0};   // a handler already wrote the crash file: later handlers append
std::atomic<int> g_in_handler{0};

// in-memory ring of the latest activity lines (printed by the handler; no allocation there)
constexpr int kRing = 48;
constexpr int kLine = 240;
char g_ring[kRing][kLine];
std::atomic<int> g_ring_count{0};
os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;
int g_session_fd = -1;
char g_last_text[kLine];

char g_tail[8192];            // console tail buffer for the handler
uint8_t g_altstack[64 * 1024];

NSString *g_pending = nil;
NSString *g_stamp = nil;
id g_metric_subscriber = nil;
NSUncaughtExceptionHandler *g_prev_objc_handler = nullptr;

// ---- async-signal-safe writers -------------------------------------------------------------------------------------
void wr(int fd, const char *s) {
    if (fd < 0 || !s) return;
    size_t n = strlen(s);
    while (n > 0) {
        ssize_t w = write(fd, s, n);
        if (w <= 0) return;
        s += w;
        n -= (size_t)w;
    }
}
void wr_dec(int fd, long long v) {
    char b[32];
    int i = 31;
    b[i] = 0;
    bool neg = v < 0;
    unsigned long long u = neg ? (unsigned long long)(-v) : (unsigned long long)v;
    do { b[--i] = (char)('0' + u % 10); u /= 10; } while (u && i > 1);
    if (neg) b[--i] = '-';
    wr(fd, b + i);
}
void wr_hex(int fd, unsigned long long v) {
    char b[24];
    int i = 23;
    b[i] = 0;
    do { b[--i] = "0123456789abcdef"[v & 15]; v >>= 4; } while (v && i > 3);
    b[--i] = 'x';
    b[--i] = '0';
    wr(fd, b + i);
}
const char *sig_name(int s) {
    switch (s) {
    case SIGSEGV: return "SIGSEGV (bad memory access)";
    case SIGBUS: return "SIGBUS (bad memory access / alignment)";
    case SIGILL: return "SIGILL (illegal instruction)";
    case SIGFPE: return "SIGFPE (arithmetic error)";
    case SIGABRT: return "SIGABRT (abort: failed assertion, uncaught exception, Metal validation, ...)";
    case SIGTRAP: return "SIGTRAP (trap: Swift fatal error / precondition / force-unwrap of nil / duplicate key ...)";
    case SIGSYS: return "SIGSYS (bad system call)";
    default: return "signal";
    }
}

int open_report(bool append) {
    return open(g_crash_path, O_CREAT | O_WRONLY | (append ? O_APPEND : O_TRUNC), 0644);
}
void write_state(const char *word, const char *arg) {
    int fd = open(g_state_path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) return;
    wr(fd, word);
    wr(fd, " ");
    wr(fd, arg);
    wr(fd, "\n");
    close(fd);
}
void write_ring(int fd) {
    wr(fd, "\nLast activity (oldest first; time, memory footprint, memory left before the iOS limit):\n");
    const int n = g_ring_count.load();
    const int first = n > kRing ? n - kRing : 0;
    for (int i = first; i < n; ++i) {
        wr(fd, "  ");
        wr(fd, g_ring[i % kRing]);
        wr(fd, "\n");
    }
}
void write_console_tail(int fd) {
    if (!g_console_path[0]) return;
    int cfd = open(g_console_path, O_RDONLY);
    if (cfd < 0) return;
    off_t size = lseek(cfd, 0, SEEK_END);
    off_t from = size > (off_t)sizeof(g_tail) ? size - (off_t)sizeof(g_tail) : 0;
    lseek(cfd, from, SEEK_SET);
    ssize_t r = read(cfd, g_tail, sizeof(g_tail) - 1);
    close(cfd);
    if (r <= 0) return;
    g_tail[r] = 0;
    wr(fd, "\nConsole tail (last 8 KB of stdout / stderr; Swift prints its fatal-error message here):\n");
    wr(fd, g_tail);
    wr(fd, "\n");
}

// ---- handlers ------------------------------------------------------------------------------------------------------
void on_signal(int sig, siginfo_t *info, void *) {
    if (g_in_handler.fetch_add(1) == 0) {
        const bool append = g_report_started.load() != 0;
        int fd = open_report(append);
        if (fd >= 0) {
            if (!append) wr(fd, g_header);
            wr(fd, "\n=== CRASH: ");
            wr(fd, sig_name(sig));
            wr(fd, " ===\nsignal ");
            wr_dec(fd, sig);
            wr(fd, ", code ");
            wr_dec(fd, info ? info->si_code : 0);
            wr(fd, ", fault address ");
            wr_hex(fd, info ? (unsigned long long)(uintptr_t)info->si_addr : 0ull);
            wr(fd, pthread_main_np() ? ", on the main thread\n" : ", on a background thread\n");
            wr(fd, "\nBacktrace of the crashing thread (frames 0-2 are this handler):\n");
            void *frames[128];
            const int n = backtrace(frames, 128);
            backtrace_symbols_fd(frames, n, fd);
            write_ring(fd);
            write_console_tail(fd);
            close(fd);
        }
        write_state("crashed", g_crash_path);
    }
    // default action (the system crash report is still produced)
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = SIG_DFL;
    sigemptyset(&sa.sa_mask);
    sigaction(sig, &sa, nullptr);
    raise(sig);
}

void on_objc_exception(NSException *e) {
    NSMutableString *s = [NSMutableString string];
    [s appendFormat:@"%s\n=== CRASH: uncaught Objective-C exception ===\nname: %@\nreason: %@\nuser info: %@\n\nStack:\n%@\n",
                    g_header, e.name, e.reason, e.userInfo, [e.callStackSymbols componentsJoinedByString:@"\n"]];
    [s writeToFile:@(g_crash_path) atomically:NO encoding:NSUTF8StringEncoding error:nil];
    g_report_started.store(1);
    write_state("crashed", g_crash_path);
    if (g_prev_objc_handler) g_prev_objc_handler(e);
}

std::terminate_handler g_prev_terminate = nullptr;
void on_terminate() {
    std::string what = "no active exception";
    if (std::exception_ptr ep = std::current_exception()) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception &ex) {
            what = std::string("std::exception: ") + ex.what();
        } catch (...) {
            what = "non-standard exception (e.g. an Objective-C exception)";
        }
    }
    const bool append = g_report_started.load() != 0;
    int fd = open_report(append);
    if (fd >= 0) {
        if (!append) wr(fd, g_header);
        wr(fd, "\n=== CRASH: std::terminate (uncaught C++ exception) ===\n");
        wr(fd, what.c_str());
        wr(fd, "\n");
        close(fd);
    }
    g_report_started.store(1);
    write_state("crashed", g_crash_path);
    if (g_prev_terminate) g_prev_terminate();
    abort();
}

// ---- helpers -------------------------------------------------------------------------------------------------------
std::string sysctl_str(const char *name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "?";
    std::string s(len, '\0');
    if (sysctlbyname(name, &s[0], &len, nullptr, 0) != 0) return "?";
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}
bool debugger_attached() {
    struct kinfo_proc info;
    memset(&info, 0, sizeof(info));
    size_t size = sizeof(info);
    int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()};
    if (sysctl(mib, 4, &info, &size, nullptr, 0) != 0) return false;
    return (info.kp_proc.p_flag & P_TRACED) != 0;
}
std::string main_uuid() {
    const struct mach_header *mh = _dyld_get_image_header(0);
    if (!mh || mh->magic != MH_MAGIC_64) return "?";
    const uint8_t *p = (const uint8_t *)mh + sizeof(struct mach_header_64);
    for (uint32_t i = 0; i < mh->ncmds; ++i) {
        const struct load_command *lc = (const struct load_command *)p;
        if (lc->cmd == LC_UUID) {
            const uint8_t *u = ((const struct uuid_command *)lc)->uuid;
            char b[40];
            snprintf(b, sizeof b, "%02X%02X%02X%02X-%02X%02X-%02X%02X-%02X%02X-%02X%02X%02X%02X%02X%02X", u[0], u[1],
                     u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
            return b;
        }
        p += lc->cmdsize;
    }
    return "?";
}
uint64_t footprint_mb() {
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) != KERN_SUCCESS) return 0;
    return vm.phys_footprint >> 20;
}
NSString *read_tail(NSString *path, NSUInteger bytes) {
    NSFileHandle *h = [NSFileHandle fileHandleForReadingAtPath:path];
    if (!h) return @"(no log)";
    unsigned long long size = [h seekToEndOfFile];
    [h seekToFileOffset:size > bytes ? size - bytes : 0];
    NSData *d = [h readDataToEndOfFile];
    [h closeFile];
    NSString *s = [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding];
    return s ?: @"(unreadable log)";
}
void prune(NSString *dir, NSString *prefix, NSUInteger keep) {
    NSArray<NSString *> *all = [[NSFileManager.defaultManager contentsOfDirectoryAtPath:dir error:nil]
        sortedArrayUsingSelector:@selector(compare:)];
    NSMutableArray<NSString *> *mine = [NSMutableArray array];
    for (NSString *f in all) if ([f hasPrefix:prefix]) [mine addObject:f];
    while (mine.count > keep) {
        [NSFileManager.defaultManager removeItemAtPath:[dir stringByAppendingPathComponent:mine.firstObject] error:nil];
        [mine removeObjectAtIndex:0];
    }
}
NSString *now_stamp(NSString *fmt) {
    NSDateFormatter *f = [NSDateFormatter new];
    f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.dateFormat = fmt;
    return [f stringFromDate:[NSDate date]];
}

}  // namespace

// ---- MetricKit: Apple's own diagnostics, delivered on a later launch ----------------------------------------------
API_AVAILABLE(ios(14.0))
@interface FFMetricSubscriber : NSObject <MXMetricManagerSubscriber>
@end

@implementation FFMetricSubscriber
- (void)save:(NSData *)json kind:(NSString *)kind index:(NSUInteger)i {
    if (!json) return;
    NSString *name = [NSString stringWithFormat:@"metrickit-%@-%@-%lu.json", kind, now_stamp(@"yyyy-MM-dd_HH-mm-ss"),
                                                (unsigned long)i];
    [json writeToFile:[@(g_dir) stringByAppendingPathComponent:name] atomically:YES];
}
- (void)didReceiveMetricPayloads:(NSArray<MXMetricPayload *> *)payloads {
    NSUInteger i = 0;
    for (MXMetricPayload *p in payloads) [self save:[p JSONRepresentation] kind:@"metrics" index:i++];
}
- (void)didReceiveDiagnosticPayloads:(NSArray<MXDiagnosticPayload *> *)payloads {
    NSUInteger i = 0;
    for (MXDiagnosticPayload *p in payloads) [self save:[p JSONRepresentation] kind:@"diagnostics" index:i++];
}
@end

@implementation CrashLog

+ (NSString *)folderPath {
    NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
    return [docs stringByAppendingPathComponent:@"CrashLogs"];
}

+ (void)install {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *dir = [self folderPath];
        [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
        strlcpy(g_dir, dir.fileSystemRepresentation, sizeof(g_dir));
        g_stamp = now_stamp(@"yyyy-MM-dd_HH-mm-ss");
        NSString *statePath = [dir stringByAppendingPathComponent:@"session.state"];
        strlcpy(g_state_path, statePath.fileSystemRepresentation, sizeof(g_state_path));

        // ---- how did the previous session end?
        NSString *prev = [NSString stringWithContentsOfFile:statePath encoding:NSUTF8StringEncoding error:nil];
        prev = [prev stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
        if ([prev hasPrefix:@"crashed "]) {
            NSString *file = [[prev substringFromIndex:8] lastPathComponent];
            g_pending = [NSString stringWithFormat:@"FuzeFrame crashed last time. The report is in Files > On My iPhone > "
                                                   @"FuzeFrame > CrashLogs > %@", file];
        } else if ([prev hasPrefix:@"running "]) {
            NSString *pstamp = [prev substringFromIndex:8];
            NSString *log = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"session-%@.log", pstamp]];
            NSString *console = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"console-%@.log", pstamp]];
            NSString *name = [NSString stringWithFormat:@"crash-%@-killed.txt", pstamp];
            NSString *report = [NSString stringWithFormat:
                @"=== The session started %@ ended while the app was in the foreground, without a crash report ===\n"
                @"iOS ends an app silently (SIGKILL, which no app can catch) when it uses too much memory (jetsam) or "
                @"blocks for too long (watchdog), so one of those is the most likely cause. A memory kill shows as the "
                @"\"left\" column below running out. iOS's own record: Settings > Privacy & Security > Analytics & "
                @"Improvements > Analytics Data > JetsamEvent-... (memory) or FuzeFrame-... (other).\n\n"
                @"Last activity of that session:\n%@\n\nConsole tail of that session:\n%@\n",
                pstamp, read_tail(log, 12000), read_tail(console, 8000)];
            [report writeToFile:[dir stringByAppendingPathComponent:name] atomically:YES encoding:NSUTF8StringEncoding
                          error:nil];
            g_pending = [NSString stringWithFormat:@"FuzeFrame was closed by iOS during the last session (most likely out "
                                                   @"of memory). The report is in Files > On My iPhone > FuzeFrame > "
                                                   @"CrashLogs > %@", name];
        }
        prune(dir, @"session-", 9);
        prune(dir, @"console-", 9);
        prune(dir, @"crash-", 30);

        // ---- this session's files
        NSString *crashPath = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"crash-%@.txt", g_stamp]];
        strlcpy(g_crash_path, crashPath.fileSystemRepresentation, sizeof(g_crash_path));
        NSString *sessionPath = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"session-%@.log", g_stamp]];
        g_session_fd = open(sessionPath.fileSystemRepresentation, O_CREAT | O_WRONLY | O_APPEND, 0644);
        if (!debugger_attached()) {
            NSString *consolePath =
                [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"console-%@.log", g_stamp]];
            int cfd = open(consolePath.fileSystemRepresentation, O_CREAT | O_WRONLY | O_APPEND, 0644);
            if (cfd >= 0) {
                fflush(stdout);
                fflush(stderr);
                dup2(cfd, STDOUT_FILENO);
                dup2(cfd, STDERR_FILENO);
                close(cfd);
                setvbuf(stdout, nullptr, _IOLBF, 0);   // line-buffered: lines reach the file before a crash
                setvbuf(stderr, nullptr, _IONBF, 0);
                strlcpy(g_console_path, consolePath.fileSystemRepresentation, sizeof(g_console_path));
            }
        }

        // ---- header printed at the top of a crash report
        NSDictionary *info = NSBundle.mainBundle.infoDictionary;
        const struct mach_header *mh = _dyld_get_image_header(0);
        snprintf(g_header, sizeof(g_header),
                 "FuzeFrame crash report\nsession started: %s\napp: %s (build %s), CrashLog compiled %s %s\n"
                 "device: %s, %s %s, %llu MB RAM\nmain binary: load address %p, slide 0x%lx, UUID %s\n",
                 g_stamp.UTF8String, [info[@"CFBundleShortVersionString"] description].UTF8String ?: "?",
                 [info[@"CFBundleVersion"] description].UTF8String ?: "?", __DATE__, __TIME__,
                 sysctl_str("hw.machine").c_str(), UIDevice.currentDevice.systemName.UTF8String,
                 UIDevice.currentDevice.systemVersion.UTF8String,
                 (unsigned long long)(NSProcessInfo.processInfo.physicalMemory >> 20), (const void *)mh,
                 (unsigned long)_dyld_get_image_vmaddr_slide(0), main_uuid().c_str());

        // ---- handlers
        stack_t ss;
        memset(&ss, 0, sizeof(ss));
        ss.ss_sp = g_altstack;
        ss.ss_size = sizeof(g_altstack);
        sigaltstack(&ss, nullptr);   // so a stack overflow can still be reported
        const int sigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGTRAP, SIGSYS};
        for (int s : sigs) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_sigaction = on_signal;
            sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
            sigemptyset(&sa.sa_mask);
            sigaction(s, &sa, nullptr);
        }
        g_prev_objc_handler = NSGetUncaughtExceptionHandler();
        NSSetUncaughtExceptionHandler(&on_objc_exception);
        g_prev_terminate = std::set_terminate(on_terminate);

        if (@available(iOS 14.0, *)) {
            g_metric_subscriber = [FFMetricSubscriber new];
            [[MXMetricManager sharedManager] addSubscriber:g_metric_subscriber];
        }

        write_state("running", g_stamp.UTF8String);
        [self breadcrumb:[NSString stringWithFormat:@"launch: %s", g_header]];
    });
}

+ (void)breadcrumb:(NSString *)text {
    if (!text.length) return;
    const char *t = text.UTF8String;
    if (!t) return;
    // repeated identical text (progress updates re-sending the same status) is skipped before any formatting
    os_unfair_lock_lock(&g_lock);
    const bool same = strncmp(g_last_text, t, kLine - 1) == 0;
    if (!same) strlcpy(g_last_text, t, sizeof(g_last_text));
    os_unfair_lock_unlock(&g_lock);
    if (same) return;
    static NSDateFormatter *clock = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        clock = [NSDateFormatter new];
        clock.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
        clock.dateFormat = @"HH:mm:ss.SSS";
    });
    NSString *time = [clock stringFromDate:[NSDate date]];
    char line[kLine];
    snprintf(line, sizeof line, "%s  mem %llu MB  left %llu MB  %s", time.UTF8String,
             (unsigned long long)footprint_mb(), (unsigned long long)(os_proc_available_memory() >> 20), t);
    for (char *c = line; *c; ++c) if (*c == '\n' || *c == '\r') *c = ' ';
    os_unfair_lock_lock(&g_lock);
    const int i = g_ring_count.load();
    strlcpy(g_ring[i % kRing], line, kLine);
    g_ring_count.store(i + 1);
    if (g_session_fd >= 0) {
        wr(g_session_fd, line);
        wr(g_session_fd, "\n");
    }
    os_unfair_lock_unlock(&g_lock);
}

+ (void)markBackground:(BOOL)background {
    if (!g_stamp || !g_state_path[0]) return;
    // never overwrite a crash marker
    NSString *cur = [NSString stringWithContentsOfFile:@(g_state_path) encoding:NSUTF8StringEncoding error:nil];
    if ([cur hasPrefix:@"crashed "]) return;
    write_state(background ? "background" : "running", g_stamp.UTF8String);
    [self breadcrumb:background ? @"app left the foreground" : @"app in the foreground"];
}

+ (nullable NSString *)pendingReportMessage {
    NSString *m = g_pending;
    g_pending = nil;
    return m;
}

@end
