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

#include "rcam84/mfm/mfm84_inflate.h"   // raw_inflate (header-only)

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

// ------------------------------------------------------------------------------------------------ minimal JSON
struct JVal {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    double num = 0;
    bool b = false;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    const JVal *get(const char *k) const {
        if (t != Obj) return nullptr;
        for (const auto &kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JParser {
    const char *p, *e;
    int depth = 0;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool str(std::string &out) {
        if (p >= e || *p != '"') return false;
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\') {
                if (++p >= e) return false;
                switch (*p) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u':
                    if (e - p < 5) return false;
                    out += '?';   // no non-ASCII text matters here
                    p += 4;
                    break;
                default: out += *p; break;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        if (p >= e) return false;
        ++p;
        return true;
    }
    bool val(JVal &v) {
        if (++depth > 64) return false;
        ws();
        if (p >= e) return false;
        bool ok = true;
        if (*p == '{') {
            v.t = JVal::Obj;
            ++p;
            ws();
            if (p < e && *p == '}') { ++p; --depth; return true; }
            for (;;) {
                ws();
                std::string k;
                if (!str(k)) { ok = false; break; }
                ws();
                if (p >= e || *p != ':') { ok = false; break; }
                ++p;
                v.obj.emplace_back(std::move(k), JVal());
                if (!val(v.obj.back().second)) { ok = false; break; }
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
                break;
            }
        } else if (*p == '[') {
            v.t = JVal::Arr;
            ++p;
            ws();
            if (p < e && *p == ']') { ++p; --depth; return true; }
            for (;;) {
                v.arr.emplace_back();
                if (!val(v.arr.back())) { ok = false; break; }
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
                break;
            }
        } else if (*p == '"') {
            v.t = JVal::Str;
            ok = str(v.str);
        } else if (e - p >= 4 && std::strncmp(p, "true", 4) == 0) {
            v.t = JVal::Bool; v.b = true; p += 4;
        } else if (e - p >= 5 && std::strncmp(p, "false", 5) == 0) {
            v.t = JVal::Bool; p += 5;
        } else if (e - p >= 4 && std::strncmp(p, "null", 4) == 0) {
            p += 4;
        } else {
            char buf[64];
            size_t n = 0;
            while (p < e && n < sizeof buf - 1 && (std::isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.' ||
                                                    *p == 'e' || *p == 'E'))
                buf[n++] = *p++;
            buf[n] = 0;
            if (n == 0) ok = false;
            v.t = JVal::Num;
            v.num = std::strtod(buf, nullptr);
        }
        --depth;
        return ok;
    }
};

double num_of(const JVal *v, double d = 0) {
    if (!v) return d;
    if (v->t == JVal::Num) return v->num;
    if (v->t == JVal::Str) return std::strtod(v->str.c_str(), nullptr);   // proto3 JSON may quote numbers
    return d;
}
std::string str_of(const JVal *v) { return v && v->t == JVal::Str ? v->str : std::string(); }

// "DEVICE_MODEL_IPHONE_15_PRO_MAX" -> "iPhone 15 Pro Max"; "..._16_E" -> "iPhone 16e"; "..._17_AIR" -> "iPhone 17 Air"
std::string marketing_name(const std::string &enum_name) {
    const std::string pre = "DEVICE_MODEL_";
    if (enum_name.compare(0, pre.size(), pre) != 0) return {};
    std::string s = enum_name.substr(pre.size());
    std::vector<std::string> tok;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, '_')) tok.push_back(t);
    if (tok.empty()) return {};
    std::string out;
    if (tok[0] == "IPHONE") out = "iPhone";
    else if (tok[0] == "IPAD") out = "iPad";
    else return {};
    for (size_t i = 1; i < tok.size(); ++i) {
        const std::string &w = tok[i];
        if (w == "GLOBAL") continue;
        if (w == "E") { out += "e"; continue; }
        if (std::isdigit((unsigned char)w[0])) { out += " " + w; continue; }
        std::string c = lower(w);
        c[0] = (char)std::toupper((unsigned char)c[0]);
        out += " " + c;
    }
    return out;
}

// "Apple_iPhone15,4_back_ultra_wide_camera_Adobe_Camera.dcp" -> ident "iPhone15,4"
std::string ident_of_dcp(const std::string &dcp) {
    const size_t a = dcp.find("iP");
    if (a == std::string::npos) return {};
    size_t b = a;
    while (b < dcp.size() && dcp[b] != '_') ++b;
    return dcp.substr(a, b - a);
}

void walk_cameras(const JVal &v, std::vector<Camera> &out) {
    if (v.t == JVal::Obj) {
        const JVal *dev = v.get("camera_device");
        const JVal *ex = v.get("exposure_info");
        const JVal *nt = ex ? ex->get("affine_noise_table") : nullptr;
        if (dev && nt) {
            Camera c;
            c.ident = ident_of_dcp(str_of(dev->get("dcp_path")));
            c.name = marketing_name(str_of(dev->get("device_model")));
            const std::string pos = str_of(dev->get("camera_position"));
            c.pos = pos == "CAMERA_POSITION_FRONT" ? kFront : kBack;
            const JVal *li = dev->get("apple_lens_info");
            const std::string lens = str_of(li ? li->get("apple_lens_type") : nullptr);
            c.lens = lens == "APPLE_LENS_TYPE_ULTRA_WIDE" ? kUltraWide : lens == "APPLE_LENS_TYPE_TELEPHOTO" ? kTele : kWide;
            const JVal *iso = nt->get("iso");
            const JVal *ch = nt->get("channels");
            bool ok = !c.ident.empty() && iso && ch && iso->t == JVal::Arr && ch->t == JVal::Arr && iso->arr.size() == ch->arr.size() &&
                      !iso->arr.empty();
            if (ok) {
                for (size_t i = 0; i < iso->arr.size() && ok; ++i) {
                    const JVal *ms = ch->arr[i].get("models");
                    if (!ms || ms->t != JVal::Arr || ms->arr.size() != 4) { ok = false; break; }
                    std::array<float, 8> m{};
                    for (int k = 0; k < 4; ++k) {
                        m[2 * k] = (float)num_of(ms->arr[(size_t)k].get("scale"));
                        m[2 * k + 1] = (float)num_of(ms->arr[(size_t)k].get("offset"));
                        if (!(m[2 * k] > 0) || !std::isfinite(m[2 * k]) || !(m[2 * k + 1] >= 0) || !std::isfinite(m[2 * k + 1])) ok = false;
                    }
                    c.iso.push_back((float)num_of(&iso->arr[i]));
                    c.m.push_back(m);
                }
                for (size_t i = 1; i < c.iso.size(); ++i)
                    if (!(c.iso[i] > c.iso[i - 1])) ok = false;
            }
            if (ok) out.push_back(std::move(c));
            return;
        }
        for (const auto &kv : v.obj) walk_cameras(kv.second, out);
    } else if (v.t == JVal::Arr) {
        for (const auto &x : v.arr) walk_cameras(x, out);
    }
}

// every NUL-delimited text block of buf that holds a "camera_device" key -> cameras (first occurrence of each wins)
void cameras_from_bytes(const uint8_t *buf, size_t n, std::vector<Camera> &out) {
    static const char kKey[] = "\"camera_device\"";
    size_t pos = 0;
    std::vector<std::pair<size_t, size_t>> blocks;
    while (pos < n) {
        const uint8_t *hit = std::search(buf + pos, buf + n, kKey, kKey + sizeof kKey - 1);
        if (hit == buf + n) break;
        size_t s = (size_t)(hit - buf), e = s;
        while (s > 0 && buf[s - 1] != 0) --s;
        while (e < n && buf[e] != 0) ++e;
        blocks.emplace_back(s, e);
        pos = e + 1;
    }
    for (const auto &b : blocks) {
        const char *p = (const char *)buf + b.first, *e = (const char *)buf + b.second;
        while (p < e && *p != '{' && *p != '[') ++p;
        JParser jp{p, e};
        JVal root;
        if (!jp.val(root)) continue;
        std::vector<Camera> cams;
        walk_cameras(root, cams);
        for (auto &c : cams) {
            bool dup = false;
            for (const auto &o : out)
                if (o.ident == c.ident && o.pos == c.pos && o.lens == c.lens) { dup = true; break; }
            if (!dup) out.push_back(std::move(c));
        }
    }
}

// ------------------------------------------------------------------------------------------------ ZIP (.ipa)
uint32_t le16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
uint32_t le32(const uint8_t *p) { return le16(p) | le16(p + 2) << 16; }

struct ZEntry {
    std::string name;
    uint32_t method = 0, csize = 0, usize = 0, lho = 0;
};

bool fread_at(FILE *f, uint64_t off, void *dst, size_t n) {
    if (std::fseek(f, (long)off, SEEK_SET) != 0) return false;
    return std::fread(dst, 1, n, f) == n;
}

bool zip_list(FILE *f, uint64_t size, std::vector<ZEntry> &out) {
    if (size < 22) return false;
    const uint64_t tail = size < 66000 ? size : 66000;
    std::vector<uint8_t> t((size_t)tail);
    if (!fread_at(f, size - tail, t.data(), t.size())) return false;
    long eocd = -1;
    for (long i = (long)tail - 22; i >= 0; --i)
        if (le32(&t[(size_t)i]) == 0x06054b50u) { eocd = i; break; }
    if (eocd < 0) return false;
    const uint32_t n_entries = le16(&t[(size_t)eocd + 10]), cd_size = le32(&t[(size_t)eocd + 12]), cd_off = le32(&t[(size_t)eocd + 16]);
    if (cd_off == 0xffffffffu || (uint64_t)cd_off + cd_size > size) return false;
    std::vector<uint8_t> cd(cd_size);
    if (!fread_at(f, cd_off, cd.data(), cd.size())) return false;
    size_t p = 0;
    for (uint32_t i = 0; i < n_entries && p + 46 <= cd.size(); ++i) {
        if (le32(&cd[p]) != 0x02014b50u) break;
        ZEntry en;
        en.method = le16(&cd[p + 10]);
        en.csize = le32(&cd[p + 20]);
        en.usize = le32(&cd[p + 24]);
        const uint32_t nlen = le16(&cd[p + 28]), xlen = le16(&cd[p + 30]), clen = le16(&cd[p + 32]);
        en.lho = le32(&cd[p + 42]);
        if (p + 46 + nlen > cd.size()) break;
        en.name.assign((const char *)&cd[p + 46], nlen);
        p += 46 + (size_t)nlen + xlen + clen;
        out.push_back(en);
    }
    return true;
}

bool zip_extract(FILE *f, const ZEntry &en, std::vector<uint8_t> &out) {
    uint8_t lh[30];
    if (!fread_at(f, en.lho, lh, 30) || le32(lh) != 0x04034b50u) return false;
    const uint64_t data_off = (uint64_t)en.lho + 30 + le16(lh + 26) + le16(lh + 28);
    if (en.method == 0) {
        out.resize(en.csize);
        return fread_at(f, data_off, out.data(), out.size());
    }
    if (en.method != 8) return false;
    std::vector<uint8_t> comp(en.csize);
    if (!fread_at(f, data_off, comp.data(), comp.size())) return false;
    out.assign(en.usize, 0);
    size_t got = 0;
    return mfm84::raw_inflate(comp.data(), comp.size(), out.data(), out.size(), &got) && got == en.usize;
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

// the cameras of an .ipa: the app's main executable(s) (Payload/<X>.app/<X>), then any other binary of the bundle
bool cameras_from_ipa(const std::string &path, std::vector<Camera> &out, std::string *why) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { if (why) *why = "cannot open the file"; return false; }
    std::fseek(f, 0, SEEK_END);
    const uint64_t size = (uint64_t)std::ftell(f);
    std::vector<ZEntry> ents;
    if (!zip_list(f, size, ents)) { std::fclose(f); if (why) *why = "not an .ipa (ZIP) file"; return false; }
    std::vector<const ZEntry *> mains;
    for (const ZEntry &e : ents) {
        // Payload/Indigo.app/Indigo: the executable named after its bundle
        const std::string pre = "Payload/";
        if (e.name.compare(0, pre.size(), pre) != 0) continue;
        const size_t dot = e.name.find(".app/", pre.size());
        if (dot == std::string::npos) continue;
        const std::string bundle = e.name.substr(pre.size(), dot - pre.size());
        if (e.name == pre + bundle + ".app/" + bundle) mains.push_back(&e);
    }
    if (mains.empty()) { std::fclose(f); if (why) *why = "no app executable in the .ipa"; return false; }
    for (const ZEntry *e : mains) {
        std::vector<uint8_t> bin;
        if (!zip_extract(f, *e, bin)) { std::fclose(f); if (why) *why = "cannot unpack " + e->name; return false; }
        cameras_from_bytes(bin.data(), bin.size(), out);
    }
    std::fclose(f);
    if (out.empty() && why) *why = "no camera noise table in this app (is it Project Indigo, decrypted?)";
    return !out.empty();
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

bool import_indigo(const std::string &src, const std::string &dst, std::string *status) {
    std::vector<Camera> cams;
    std::string why;
    std::vector<uint8_t> head(4, 0);
    {
        FILE *f = std::fopen(src.c_str(), "rb");
        if (!f) { if (status) *status = "cannot open the file"; return false; }
        const size_t n = std::fread(head.data(), 1, 4, f);
        std::fclose(f);
        if (n < 4) { if (status) *status = "file too short"; return false; }
    }
    bool ok = false;
    if (head[0] == 'P' && head[1] == 'K') {
        ok = cameras_from_ipa(src, cams, &why);
    } else {
        std::vector<uint8_t> b;   // the main binary itself, or the extracted JSON
        if (!read_all(src, b)) { if (status) *status = "cannot read the file"; return false; }
        cameras_from_bytes(b.data(), b.size(), cams);
        ok = !cams.empty();
        if (!ok) why = "no camera noise table in this file";
    }
    if (!ok) { if (status) *status = why; return false; }
    if (!write_table(dst, cams)) { if (status) *status = "cannot write the table"; return false; }
    std::string lw;
    load(dst, &lw);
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
