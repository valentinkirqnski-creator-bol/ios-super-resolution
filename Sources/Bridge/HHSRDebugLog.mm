// HHSRDebugLog.mm - see HHSRDebugLog.h.
//
// g_mu guards the state; the file is only ever written on g_queue (never while g_mu is held there), so partial and
// final writes keep their order. The sampler is a timer on that queue: every 50 ms the memory footprint, twice a second
// a timeline row, once a second the file.
#import "HHSRDebugLog.h"

#import <UIKit/UIKit.h>
#include <mach/mach.h>
#include <os/proc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct Stage {
    std::string name;
    double wall = 0, cpu = 0;        // s
    double start_mb = 0, end_mb = 0, peak_mb = 0;
    long n = 0;
};
struct Sample {
    double t, mb, avail, cores;      // s since begin, MB, MB, CPU cores in use
    std::string stage;
};
struct Run {
    std::string path, head;
    double t0 = 0, cpu0 = 0, capture = -1;
    double start_mb = 0, peak_mb = 0, peak_t = 0, min_avail = -1;
    std::string peak_stage;
    int thermal0 = 0, thermal_max = 0;
    std::vector<Stage> stages;
    size_t cur = 0;
    double cur_t = 0, cur_cpu = 0;
    std::vector<Sample> line;
    double line_step = 0.5, line_t = 0, line_cpu = 0, write_t = 0;
    std::string sections;
};

std::mutex g_mu;
std::unique_ptr<Run> g_run;
double g_shutter = -1;
dispatch_source_t g_timer = nil;

dispatch_queue_t log_queue() {
    static dispatch_queue_t q;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        // high priority: the merge keeps every core busy and the samples must still be taken on time
        q = dispatch_queue_create("hhsr.debuglog",
                                  dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    });
    return q;
}

double now_s() { return NSProcessInfo.processInfo.systemUptime; }

double cpu_s() {
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u) != 0) return 0;
    return (double)u.ru_utime.tv_sec + (double)u.ru_stime.tv_sec +
           ((double)u.ru_utime.tv_usec + (double)u.ru_stime.tv_usec) * 1e-6;
}

// what iOS counts against the app's memory limit (GPU buffers included)
double footprint_mb() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return 0;
    return (double)info.phys_footprint / 1048576.0;
}

double available_mb() { return (double)os_proc_available_memory() / 1048576.0; }

const char *thermal_name(int s) {
    switch (s) {
        case 0: return "nominal";
        case 1: return "fair";
        case 2: return "serious";
        case 3: return "critical";
        default: return "?";
    }
}

std::string str(NSString *s) {
    const char *u = s ? s.UTF8String : nullptr;
    return u ? std::string(u) : std::string();
}

NSString *stamp(NSString *format) {
    NSDateFormatter *f = [[NSDateFormatter alloc] init];
    f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.dateFormat = format;
    return [f stringFromDate:[NSDate date]];
}

bool starts(const std::string &s, const char *p) { return s.rfind(p, 0) == 0; }

// a progress text -> the stage it belongs to ("" = not a stage: messages and results)
std::string stage_name(std::string s) {
    const std::string pre = "RCam 6.1 MFM: ";
    std::string ref;
    if (starts(s, "Reference frame: ")) {
        ref = "reference frame: ";
        s = s.substr(17);
    } else if (starts(s, pre.c_str())) {
        s = s.substr(pre.size());
    }
    if (starts(s, "reading frame")) s = "reading frames";
    else if (starts(s, "frame ")) s = "per-frame passes + alignment";
    else if (s == "merging") s = "merging bands + writing the DNG";
    else if (s == "done") s = "after the merge";
    else if (s == "Done" || starts(s, "Wrote ") || starts(s, "Robustness mask:") || starts(s, "Reference frame DNG failed") ||
             s.find(" failed: ") != std::string::npos || s.find(" -> ") != std::string::npos)
        return std::string();
    return ref + s;
}

// g_mu held
void close_stage(Run &r, double t, double cpu, double mb) {
    if (r.stages.empty()) return;
    Stage &s = r.stages[r.cur];
    s.wall += t - r.cur_t;
    s.cpu += cpu - r.cur_cpu;
    s.end_mb = mb;
    s.peak_mb = std::max(s.peak_mb, mb);
}

// g_mu held
void open_stage(Run &r, const std::string &name, double t, double cpu, double mb) {
    size_t i = 0;
    while (i < r.stages.size() && r.stages[i].name != name) ++i;
    if (i == r.stages.size()) {
        Stage s;
        s.name = name;
        s.start_mb = mb;
        r.stages.push_back(s);
    }
    r.cur = i;
    r.cur_t = t;
    r.cur_cpu = cpu;
    r.stages[i].n += 1;
    r.stages[i].peak_mb = std::max(r.stages[i].peak_mb, mb);
}

// g_mu held
void note_memory(Run &r, double t, double mb, double avail) {
    if (mb > r.peak_mb) {
        r.peak_mb = mb;
        r.peak_t = t - r.t0;
        r.peak_stage = r.stages.empty() ? std::string() : r.stages[r.cur].name;
    }
    if (r.min_avail < 0 || avail < r.min_avail) r.min_avail = avail;
    if (!r.stages.empty()) r.stages[r.cur].peak_mb = std::max(r.stages[r.cur].peak_mb, mb);
    r.thermal_max = std::max(r.thermal_max, (int)NSProcessInfo.processInfo.thermalState);
}

// g_mu held; the running stage counted up to now
std::string compose(const Run &r, const std::string &status) {
    const double t = now_s(), cpu = cpu_s(), wall = t - r.t0;
    char b[400];
    std::string s = "HHSR debug log\nStatus: " + status + "\n" + r.head;
    s += "\n=== Summary ===\n";
    if (r.capture >= 0) {
        std::snprintf(b, sizeof b, "Shutter to processing: %.2f s\n", r.capture);
        s += b;
    }
    std::snprintf(b, sizeof b, "Processing time: %.2f s\nCPU time: %.2f s (%.1f cores busy on average)\n", wall, cpu - r.cpu0,
                  wall > 0 ? (cpu - r.cpu0) / wall : 0.0);
    s += b;
    std::snprintf(b, sizeof b, "RAM at the start: %.0f MB\nPeak RAM: %.0f MB, %.1f s in, during \"%s\"\n"
                  "Least RAM iOS still allowed: %.0f MB\n", r.start_mb, r.peak_mb, r.peak_t, r.peak_stage.c_str(), r.min_avail);
    s += b;
    std::snprintf(b, sizeof b, "Thermal state: %s at the start, %s at most\n", thermal_name(r.thermal0), thermal_name(r.thermal_max));
    s += b;
    s += "\n=== Stages ===\n";
    std::snprintf(b, sizeof b, "%-44s %9s %6s %6s %9s %9s %9s\n", "stage", "time ms", "%", "cores", "start MB", "peak MB", "end MB");
    s += b;
    for (size_t i = 0; i < r.stages.size(); ++i) {
        Stage g = r.stages[i];
        if (i == r.cur) {
            g.wall += t - r.cur_t;
            g.cpu += cpu - r.cur_cpu;
            g.end_mb = footprint_mb();
        }
        std::snprintf(b, sizeof b, "%-44s %9.0f %6.1f %6.1f %9.0f %9.0f %9.0f\n", g.name.c_str(), g.wall * 1000.0,
                      wall > 0 ? 100.0 * g.wall / wall : 0.0, g.wall > 0 ? g.cpu / g.wall : 0.0, g.start_mb, g.peak_mb, g.end_mb);
        s += b;
    }
    s += r.sections;
    s += "\n=== Timeline ===\n";
    std::snprintf(b, sizeof b, "%8s %8s %10s %6s  %s\n", "time s", "RAM MB", "free MB", "cores", "stage");
    s += b;
    for (const Sample &x : r.line) {
        std::snprintf(b, sizeof b, "%8.1f %8.0f %10.0f %6.1f  %s\n", x.t, x.mb, x.avail, x.cores, x.stage.c_str());
        s += b;
    }
    s += "\nRAM = the footprint iOS counts against the app's limit, GPU buffers included. free = what iOS still allows the "
         "app. cores = CPU time / time.\n";
    return s;
}

// on log_queue, g_mu not held
void write_file(const std::string &path, const std::string &text) {
    @autoreleasepool {
        NSData *d = [NSData dataWithBytes:text.data() length:text.size()];
        [d writeToFile:[NSString stringWithUTF8String:path.c_str()] options:NSDataWritingAtomic error:nil];
    }
}

// the timer, on log_queue
void sample() {
    std::string path, text;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_run) return;
        Run &r = *g_run;
        const double t = now_s(), mb = footprint_mb(), avail = available_mb();
        note_memory(r, t, mb, avail);
        if (t - r.line_t >= r.line_step) {
            const double cpu = cpu_s();
            Sample x;
            x.t = t - r.t0;
            x.mb = mb;
            x.avail = avail;
            x.cores = (cpu - r.line_cpu) / (t - r.line_t);
            x.stage = r.stages.empty() ? std::string() : r.stages[r.cur].name;
            r.line.push_back(x);
            r.line_t = t;
            r.line_cpu = cpu;
            if (r.line.size() >= 240) {   // a long run: every second row, half as often from now on
                std::vector<Sample> half;
                for (size_t i = 1; i < r.line.size(); i += 2) half.push_back(r.line[i]);
                r.line.swap(half);
                r.line_step *= 2;
            }
        }
        if (t - r.write_t >= 1.0) {
            r.write_t = t;
            path = r.path;
            text = compose(r, "RUNNING (when this line stays, the app was closed or ended by iOS during this run)");
        }
    }
    if (!path.empty()) write_file(path, text);
}

}  // namespace

@implementation HHSRDebugLog

+ (NSString *)directoryPath {
    NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
    return [docs stringByAppendingPathComponent:@"HHSR Debug Logs"];
}

+ (void)markShutter {
    std::lock_guard<std::mutex> lk(g_mu);
    g_shutter = now_s();
}

+ (void)begin:(NSString *)mode details:(NSString *)details {
    [self finish:NO message:@"never finished (the next run started)"];

    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *dir = [self directoryPath];
    [fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    NSString *base = [dir stringByAppendingPathComponent:
        [NSString stringWithFormat:@"HHSR debug %@", stamp(@"yyyy-MM-dd HH-mm-ss")]];
    NSString *path = [base stringByAppendingString:@".txt"];
    for (int i = 2; [fm fileExistsAtPath:path]; ++i) path = [NSString stringWithFormat:@"%@ (%d).txt", base, i];

    struct utsname u;
    NSString *machine = uname(&u) == 0 ? [NSString stringWithUTF8String:u.machine] : @"?";
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    NSDictionary *info = NSBundle.mainBundle.infoDictionary;
    NSString *head = [NSString stringWithFormat:
        @"Date: %@\nMode: %@\nApp: %@ (%@)\nDevice: %@, %@, %ld CPU cores, %.0f MB RAM\nLow Power Mode: %@\n\n=== Settings ===\n%@\n",
        stamp(@"yyyy-MM-dd HH:mm:ss"), mode, info[@"CFBundleShortVersionString"] ?: @"?", info[@"CFBundleVersion"] ?: @"?",
        machine, pi.operatingSystemVersionString, (long)pi.activeProcessorCount, (double)pi.physicalMemory / 1048576.0,
        pi.lowPowerModeEnabled ? @"on" : @"off", details];

    std::lock_guard<std::mutex> lk(g_mu);
    g_run.reset(new Run());
    Run &r = *g_run;
    const double t = now_s(), cpu = cpu_s(), mb = footprint_mb();
    r.path = str(path);
    r.head = str(head);
    r.t0 = r.line_t = r.write_t = t;
    r.cpu0 = r.line_cpu = cpu;
    if (g_shutter >= 0) r.capture = t - g_shutter;
    g_shutter = -1;
    r.start_mb = mb;
    r.thermal0 = (int)pi.thermalState;
    open_stage(r, "preparing", t, cpu, mb);
    note_memory(r, t, mb, available_mb());
    if (!g_timer) {
        g_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, log_queue());
        dispatch_source_set_timer(g_timer, dispatch_time(DISPATCH_TIME_NOW, 0), 50 * NSEC_PER_MSEC, 10 * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(g_timer, ^{ sample(); });
        dispatch_resume(g_timer);
    }
}

+ (void)stage:(NSString *)name {
    const std::string n = stage_name(str(name));
    if (n.empty()) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_run) return;
    Run &r = *g_run;
    if (!r.stages.empty() && r.stages[r.cur].name == n) return;
    const double t = now_s(), cpu = cpu_s(), mb = footprint_mb();
    note_memory(r, t, mb, available_mb());
    close_stage(r, t, cpu, mb);
    open_stage(r, n, t, cpu, mb);
}

+ (void)addSection:(NSString *)title text:(NSString *)text {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_run) return;
    g_run->sections += "\n=== " + str(title) + " ===\n" + str(text);
    if (g_run->sections.back() != '\n') g_run->sections += '\n';
}

+ (void)finish:(BOOL)success message:(NSString *)message {
    std::string path, text;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_run) return;
        note_memory(*g_run, now_s(), footprint_mb(), available_mb());
        std::string status = success ? "finished" : "FAILED";
        if (message.length > 0) status += ": " + str(message);
        path = g_run->path;
        text = compose(*g_run, status);
        g_run.reset();
        if (g_timer) {
            dispatch_source_cancel(g_timer);
            g_timer = nil;
        }
    }
    dispatch_async(log_queue(), ^{ write_file(path, text); });
}

@end
