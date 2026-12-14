// devnoise.cpp - see devnoise.h
#include "devnoise.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>

namespace hhsr {
namespace devnoise {

namespace {

// ------------------------------------------------------------------------------------------------ the table
enum Pos { kBack = 0, kFront = 1 };
enum Lens { kWide = 0, kUltraWide = 1, kTele = 2 };

struct Camera {
    std::string ident;   // "iPhone15,4"
    std::string name;    // "iPhone 15"
    int pos = kBack, lens = kWide;
    std::vector<float> iso;                    // ascending
    std::vector<std::array<float, 8>> m;       // per ISO: scale0, offset0, .. scale3, offset3 (raster CFA sites)
};

std::mutex g_mu;
std::vector<Camera> g_cams;
std::atomic<bool> g_enabled{false};

const char *kHeader = "# FuzeFrame device noise table v1";

std::string lower(std::string s) {
    for (char &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}


bool read_all(const std::string &path, std::vector<uint8_t> &b) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    b.resize(n > 0 ? (size_t)n : 0);
    const bool ok = n > 0 && std::fread(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    return ok;
}

bool write_table(const std::string &dst, const std::vector<Camera> &cams) {
    const std::string tmp = dst + ".tmp";
    FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "%s\n", kHeader);
    for (const Camera &c : cams) {
        std::fprintf(f, "camera\t%s\t%s\t%d\t%d\t%zu\n", c.ident.c_str(), c.name.c_str(), c.pos, c.lens, c.iso.size());
        for (size_t i = 0; i < c.iso.size(); ++i) {
            std::fprintf(f, "%.9g", (double)c.iso[i]);
            for (int k = 0; k < 8; ++k) std::fprintf(f, " %.9g", (double)c.m[i][(size_t)k]);
            std::fprintf(f, "\n");
        }
    }
    const bool ok = std::fclose(f) == 0;
    if (!ok) { std::remove(tmp.c_str()); return false; }
    std::remove(dst.c_str());
    return std::rename(tmp.c_str(), dst.c_str()) == 0;
}

bool parse_table(const std::string &text, std::vector<Camera> &cams, std::string *why) {
    std::istringstream in(text);
    std::string line;
    if (!std::getline(in, line) || line.compare(0, std::strlen(kHeader), kHeader) != 0) {
        if (why) *why = "not a device noise table";
        return false;
    }
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        std::stringstream ls(line);
        std::string t;
        while (std::getline(ls, t, '\t')) f.push_back(t);
        if (f.size() != 6 || f[0] != "camera") { if (why) *why = "bad line"; return false; }
        Camera c;
        c.ident = f[1];
        c.name = f[2];
        c.pos = std::atoi(f[3].c_str());
        c.lens = std::atoi(f[4].c_str());
        const int n = std::atoi(f[5].c_str());
        for (int i = 0; i < n; ++i) {
            if (!std::getline(in, line)) { if (why) *why = "truncated"; return false; }
            std::istringstream ns(line);
            float iso = 0;
            std::array<float, 8> m{};
            ns >> iso;
            for (float &v : m) ns >> v;
            if (!ns) { if (why) *why = "bad numbers"; return false; }
            c.iso.push_back(iso);
            c.m.push_back(m);
        }
        if (!c.iso.empty()) cams.push_back(std::move(c));
    }
    if (cams.empty()) { if (why) *why = "empty table"; return false; }
    return true;
}

// lens / position words in a description
void lens_of(const std::string &s, int &pos, int &lens) {
    const std::string l = lower(s);
    if (l.find("front") != std::string::npos) pos = kFront;
    if (l.find("ultra wide") != std::string::npos || l.find("ultra_wide") != std::string::npos ||
        l.find("ultrawide") != std::string::npos)
        lens = kUltraWide;
    else if (l.find("telephoto") != std::string::npos || l.find(" tele ") != std::string::npos)
        lens = kTele;
}

// "iPhone15,4" (or "iPad13,8") inside s
std::string ident_in(const std::string &s) {
    for (const char *pre : {"iPhone", "iPad"}) {
        size_t a = 0;
        while ((a = s.find(pre, a)) != std::string::npos) {
            size_t b = a + std::strlen(pre), d1 = b;
            while (d1 < s.size() && std::isdigit((unsigned char)s[d1])) ++d1;
            if (d1 > b && d1 < s.size() && s[d1] == ',') {
                size_t d2 = d1 + 1;
                while (d2 < s.size() && std::isdigit((unsigned char)s[d2])) ++d2;
                if (d2 > d1 + 1) return s.substr(a, d2 - a);
            }
            a = b;
        }
    }
    return {};
}

const char *lens_word(int lens) { return lens == kUltraWide ? "ultra wide" : lens == kTele ? "telephoto" : "wide"; }

void eval_at(const Camera &c, float iso, Eval &out) {
    if (!(iso > 0) || !std::isfinite(iso)) iso = c.iso.front();
    size_t i = 0;
    while (i + 1 < c.iso.size() && c.iso[i + 1] < iso) ++i;
    float t = 0;
    size_t j = i;
    if (iso <= c.iso.front()) { i = j = 0; }
    else if (iso >= c.iso.back()) { i = j = c.iso.size() - 1; }
    else { j = i + 1; t = (iso - c.iso[i]) / (c.iso[j] - c.iso[i]); }
    for (int k = 0; k < 4; ++k) {
        out.scale[k] = c.m[i][(size_t)(2 * k)] + t * (c.m[j][(size_t)(2 * k)] - c.m[i][(size_t)(2 * k)]);
        out.offset[k] = c.m[i][(size_t)(2 * k + 1)] + t * (c.m[j][(size_t)(2 * k + 1)] - c.m[i][(size_t)(2 * k + 1)]);
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s %s %s (%s), ISO %g", c.ident.c_str(), c.pos == kFront ? "front" : "back",
                  lens_word(c.lens), c.name.c_str(), (double)iso);
    out.label = buf;
}

}  // namespace

bool import_table(const std::string &src, const std::string &dst, std::string *status) {
    std::vector<uint8_t> b;
    if (!read_all(src, b)) { if (status) *status = "cannot read the file"; return false; }
    std::vector<Camera> cams;
    std::string why;
    if (!parse_table(std::string(b.begin(), b.end()), cams, &why)) { if (status) *status = why; return false; }
    if (!write_table(dst, cams)) { if (status) *status = "cannot write the table"; return false; }
    std::string lw;
    if (!load(dst, &lw)) { if (status) *status = "cannot load the table (" + lw + ")"; return false; }
    if (status) *status = "installed, " + std::to_string(cams.size()) + " cameras";
    return true;
}

bool load(const std::string &path, std::string *why) {
    std::vector<uint8_t> b;
    if (!read_all(path, b)) { if (why) *why = "not installed"; return false; }
    std::vector<Camera> cams;
    if (!parse_table(std::string(b.begin(), b.end()), cams, why)) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    g_cams = std::move(cams);
    return true;
}

void unload() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_cams.clear();
}

bool loaded() {
    std::lock_guard<std::mutex> lk(g_mu);
    return !g_cams.empty();
}

std::string status(const std::string &path) {
    std::vector<uint8_t> b;
    if (!read_all(path, b)) return "not installed";
    std::vector<Camera> cams;
    std::string why;
    if (!parse_table(std::string(b.begin(), b.end()), cams, &why)) return "unreadable (" + why + ")";
    std::map<std::string, int> devs;
    for (const auto &c : cams) devs[c.ident]++;
    return "installed, " + std::to_string(cams.size()) + " cameras of " + std::to_string(devs.size()) + " devices";
}

void set_enabled(bool on) { g_enabled = on; }
bool enabled() { return g_enabled; }

bool lookup(const std::string &camera, const std::string &lens, float iso, Eval &out) {
    return g_enabled && lookup_table(camera, lens, iso, out);
}

bool lookup_table(const std::string &camera, const std::string &lens, float iso, Eval &out) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_cams.empty()) return false;
    int pos = kBack, ln = kWide;
    lens_of(camera, pos, ln);
    lens_of(lens, pos, ln);
    // the device: its identifier, else the longest marketing name contained in the description
    std::string id = ident_in(camera);
    if (id.empty()) id = ident_in(lens);
    std::vector<const Camera *> dev;
    if (!id.empty()) {
        for (const auto &c : g_cams)
            if (c.ident == id) dev.push_back(&c);
    } else {
        const std::string l = lower(camera + " " + lens);
        size_t best = 0;
        for (const auto &c : g_cams) {
            const std::string n = lower(c.name);
            if (n.empty()) continue;
            size_t at = l.find(n);
            // whole-word match: "iphone 15" must not match inside "iphone 15 pro" (that one is longer and wins)
            while (at != std::string::npos) {
                const size_t end = at + n.size();
                const bool word_end = end == l.size() || !std::isalnum((unsigned char)l[end]);
                if (word_end) break;
                at = l.find(n, at + 1);
            }
            if (at == std::string::npos) continue;
            if (n.size() > best) { best = n.size(); dev.clear(); }
            if (n.size() == best) dev.push_back(&c);
        }
    }
    if (dev.empty()) return false;
    const Camera *hit = nullptr;
    for (const Camera *c : dev)
        if (c->pos == pos && c->lens == ln) { hit = c; break; }
    if (!hit)
        for (const Camera *c : dev)
            if (c->pos == pos && c->lens == kWide) { hit = c; break; }
    if (!hit) return false;
    eval_at(*hit, iso, out);
    return true;
}

void to_rgb(const Eval &e, const int cfa[4], float scale_rgb[3], float offset_rgb[3]) {
    float s[3] = {0, 0, 0}, o[3] = {0, 0, 0};
    int n[3] = {0, 0, 0};
    for (int k = 0; k < 4; ++k) {
        const int c = cfa[k] < 0 || cfa[k] > 2 ? 1 : cfa[k];
        s[c] += e.scale[k];
        o[c] += e.offset[k];
        ++n[c];
    }
    for (int c = 0; c < 3; ++c) {
        scale_rgb[c] = n[c] ? s[c] / (float)n[c] : (e.scale[1] + e.scale[2]) * 0.5f;
        offset_rgb[c] = n[c] ? o[c] / (float)n[c] : (e.offset[1] + e.offset[2]) * 0.5f;
    }
}

void to_rggb(const Eval &e, const int cfa[4], float scale4[4], float offset4[4]) {
    int r = -1, b = -1, g1 = -1, g2 = -1;
    for (int k = 0; k < 4; ++k) {
        if (cfa[k] == 0 && r < 0) r = k;
        else if (cfa[k] == 2 && b < 0) b = k;
        else if (cfa[k] == 1) { if (g1 < 0) g1 = k; else g2 = k; }
    }
    if (r < 0 || b < 0 || g1 < 0 || g2 < 0) { r = 0; g1 = 1; g2 = 2; b = 3; }
    const int site[4] = {r, g1, g2, b};
    for (int c = 0; c < 4; ++c) { scale4[c] = e.scale[site[c]]; offset4[c] = e.offset[site[c]]; }
}

}  // namespace devnoise
}  // namespace hhsr
