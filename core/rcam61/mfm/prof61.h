// prof61.h - named wall-clock timers of the RCam 6.1 MFM engine, for the per-run debug log. Measuring only: no result
// depends on it.
#pragma once
#include <chrono>
#include <string>
#include <vector>

namespace mfm61 {

inline double prof_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Prof61 {
    struct Row {
        std::string name;
        double s = 0;
        long n = 0;
    };
    std::vector<Row> rows;   // in order of first use
    void add(const std::string &name, double s, long n = 1) {
        for (Row &r : rows)
            if (r.name == name) { r.s += s; r.n += n; return; }
        Row r;
        r.name = name; r.s = s; r.n = n;
        rows.push_back(r);
    }
    void add(const Prof61 &o) { for (const Row &r : o.rows) add(r.name, r.s, r.n); }
    double total() const {
        double t = 0;
        for (const Row &r : rows) t += r.s;
        return t;
    }
};

// consecutive steps: step(name) books the time since the previous call; a null profile measures nothing
struct Steps61 {
    Prof61 *p;
    double t;
    explicit Steps61(Prof61 *prof) : p(prof), t(prof ? prof_now() : 0) {}
    void step(const char *name) {
        if (!p) return;
        const double n = prof_now();
        p->add(name, n - t);
        t = n;
    }
};

struct Timer61 {
    Prof61 &p;
    const char *name;
    double t = prof_now();
    Timer61(Prof61 &prof, const char *n) : p(prof), name(n) {}
    ~Timer61() { p.add(name, prof_now() - t); }
};

}  // namespace mfm61
