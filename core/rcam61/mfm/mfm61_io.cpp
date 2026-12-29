// mfm61_io.cpp - see mfm61_io.h

#include "mfm61_io.h"
#include "cpu/par61.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <cstring>
#include <map>

#include "cpu/png61.h"

namespace mfm61 {

namespace {
void put16(std::vector<uint8_t> &b, uint32_t v) { b.push_back((uint8_t)v); b.push_back((uint8_t)(v >> 8)); }
void put32(std::vector<uint8_t> &b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t)(v >> (8 * i))); }
int type_size(int t) {
    switch (t) {
    case 1: case 2: case 6: case 7: return 1;
    case 3: case 8: return 2;
    case 4: case 9: case 11: return 4;
    case 5: case 10: case 12: return 8;
    default: return 1;
    }
}
// element size for byte swapping (rationals swap as two 4-byte halves)
int swap_unit(int t) { return (t == 5 || t == 10) ? 4 : type_size(t); }

struct Ifd {
    std::map<uint16_t, DngTag> e;
    void add(const DngTag &t) { e[t.code] = t; }
    size_t size() const {
        size_t extra = 0;
        for (auto &kv : e) if (kv.second.data.size() > 4) extra += (kv.second.data.size() + 1) & ~(size_t)1;
        return 2 + 12 * e.size() + 4 + extra;
    }
    std::vector<uint8_t> serialize(uint32_t at, uint32_t next = 0) const {
        std::vector<uint8_t> table, blob;
        put16(table, (uint32_t)e.size());
        uint32_t val_at = at + 2 + 12 * (uint32_t)e.size() + 4;
        for (auto &kv : e) {
            const DngTag &t = kv.second;
            put16(table, t.code);
            put16(table, t.type);
            put32(table, t.count);
            if (t.data.size() <= 4) {
                for (size_t i = 0; i < 4; ++i) table.push_back(i < t.data.size() ? t.data[i] : 0);
            } else {
                put32(table, val_at);
                blob.insert(blob.end(), t.data.begin(), t.data.end());
                if (t.data.size() & 1) blob.push_back(0);
                val_at += (uint32_t)((t.data.size() + 1) & ~(size_t)1);
            }
        }
        put32(table, next);
        table.insert(table.end(), blob.begin(), blob.end());
        return table;
    }
};

}  // namespace

DngTag dng_tag_bytes(uint16_t code, uint16_t type, const std::vector<uint8_t> &v) {
    DngTag t;
    t.code = code; t.type = type; t.data = v;
    t.count = (uint32_t)(v.size() / (size_t)type_size(type));
    return t;
}
DngTag dng_tag_ascii(uint16_t code, const std::string &s) {
    std::vector<uint8_t> v(s.begin(), s.end());
    if (v.empty() || v.back() != 0) v.push_back(0);
    return dng_tag_bytes(code, 2, v);
}
DngTag dng_tag_short(uint16_t code, const std::vector<uint16_t> &a) {
    std::vector<uint8_t> v;
    for (uint16_t x : a) put16(v, x);
    return dng_tag_bytes(code, 3, v);
}
DngTag dng_tag_long(uint16_t code, const std::vector<uint32_t> &a) {
    std::vector<uint8_t> v;
    for (uint32_t x : a) put32(v, x);
    return dng_tag_bytes(code, 4, v);
}
DngTag dng_tag_rational(uint16_t code, const std::vector<uint32_t> &a) {
    std::vector<uint8_t> v;
    for (uint32_t x : a) put32(v, x);
    return dng_tag_bytes(code, 5, v);
}
DngTag dng_tag_srational(uint16_t code, const std::vector<int32_t> &a) {
    std::vector<uint8_t> v;
    for (int32_t x : a) put32(v, (uint32_t)x);
    return dng_tag_bytes(code, 10, v);
}

std::vector<DngTag> dng_tags_from_source(const std::string &path) {
    // The camera profile is copied WHOLE. An DNG profile (e.g. the "DNG Standard" raw converters embeds in iPhone DNGs)
    // is ForwardMatrix + ProfileHueSatMap + ProfileLookTable: its forward matrix is deliberately low in saturation and
    // the hue/sat map carries the saturation (burst12: sat scale mean 1.41 / 1.34, up to 1.85, value scale ~1.2).
    // Copying the matrices and the ProfileName without the tables rendered the merge pale (HSV saturation 0.195 vs
    // 0.411 with 88759c3's tags on the same pixels). 50932 / 50942 / 50940 / 51107-51110 belong to the same profile
    // (calibration signature, copyright, tone curve, map encodings, BaselineExposureOffset, DefaultBlackRender);
    // a tag the source lacks is simply not written. BaselineExposure (50730) is the source's own value, unchanged.
    static const uint16_t want[] = {271, 272, 274, 50708, 50721, 50722, 50778, 50779, 50964, 50965, 50727, 50728,
                                    50730, 50731, 50732, 50734, 50936, 50941, 50827,
                                    50937, 50938, 50939, 50981, 50982, 50932, 50942, 50940, 51107, 51108, 51109, 51110};
    std::vector<DngTag> out;
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b((size_t)std::max(0L, n));
    const bool ok = n > 8 && std::fread(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    if (!ok) return out;
    const bool le = b[0] == 'I';
    auto u16 = [&](size_t o) -> uint32_t { return o + 2 > b.size() ? 0 : (le ? (b[o] | b[o + 1] << 8) : (b[o] << 8 | b[o + 1])); };
    auto u32 = [&](size_t o) -> uint32_t {
        if (o + 4 > b.size()) return 0;
        return le ? (uint32_t)b[o] | (uint32_t)b[o + 1] << 8 | (uint32_t)b[o + 2] << 16 | (uint32_t)b[o + 3] << 24
                  : (uint32_t)b[o] << 24 | (uint32_t)b[o + 1] << 16 | (uint32_t)b[o + 2] << 8 | (uint32_t)b[o + 3];
    };
    const uint32_t ifd = u32(4);
    const uint32_t ne = u16(ifd);
    for (uint32_t i = 0; i < ne; ++i) {
        const size_t e = ifd + 2 + (size_t)i * 12;
        const uint16_t code = (uint16_t)u16(e), type = (uint16_t)u16(e + 2);
        const uint32_t count = u32(e + 4);
        if (std::find(std::begin(want), std::end(want), code) == std::end(want)) continue;
        const size_t bytes = (size_t)count * (size_t)type_size(type);
        const size_t off = bytes <= 4 ? e + 8 : u32(e + 8);
        if (off + bytes > b.size()) continue;
        DngTag t;
        t.code = code; t.type = type; t.count = count;
        t.data.assign(b.begin() + (long)off, b.begin() + (long)(off + bytes));
        if (!le) {   // to little-endian
            const int u = swap_unit(type);
            for (size_t k = 0; u > 1 && k + (size_t)u <= t.data.size(); k += (size_t)u) std::reverse(t.data.begin() + (long)k, t.data.begin() + (long)(k + u));
        }
        out.push_back(t);
    }
    return out;
}

namespace {
const DngTag *find_tag(const std::vector<DngTag> &tags, uint16_t code) {
    for (const DngTag &t : tags) if (t.code == code) return &t;
    return nullptr;
}
// value i of a numeric tag (SHORT, LONG, SLONG, (S)RATIONAL, FLOAT, DOUBLE; little-endian bytes); NaN if absent
double tag_num(const DngTag &t, size_t i) {
    const uint8_t *p = t.data.data();
    auto u32 = [&](size_t o) { return (uint32_t)p[o] | (uint32_t)p[o + 1] << 8 | (uint32_t)p[o + 2] << 16 | (uint32_t)p[o + 3] << 24; };
    const size_t n = t.data.size();
    switch (t.type) {
    case 3: return 2 * i + 2 <= n ? (double)(p[2 * i] | p[2 * i + 1] << 8) : NAN;
    case 4: return 4 * i + 4 <= n ? (double)u32(4 * i) : NAN;
    case 9: return 4 * i + 4 <= n ? (double)(int32_t)u32(4 * i) : NAN;
    case 5: case 10: {
        if (8 * i + 8 > n) return NAN;
        const uint32_t a = u32(8 * i), b = u32(8 * i + 4);
        if (!b) return NAN;
        return t.type == 5 ? (double)a / (double)b : (double)(int32_t)a / (double)(int32_t)b;
    }
    case 11: { if (4 * i + 4 > n) return NAN; const uint32_t v = u32(4 * i); float f; std::memcpy(&f, &v, 4); return f; }
    case 12: { if (8 * i + 8 > n) return NAN; double d; std::memcpy(&d, p + 8 * i, 8); return d; }
    default: return NAN;
    }
}
bool mat3(const std::vector<DngTag> &tags, uint16_t code, double m[9]) {
    const DngTag *t = find_tag(tags, code);
    if (!t || t->count < 9) return false;
    for (int i = 0; i < 9; ++i) if (!std::isfinite(m[i] = tag_num(*t, (size_t)i))) return false;
    return true;
}
void mul3(const double a[9], const double b[9], double o[9]) {
    double r[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    std::memcpy(o, r, sizeof r);
}
void mulv(const double m[9], const double v[3], double o[3]) {
    double r[3];
    for (int i = 0; i < 3; ++i) r[i] = m[i * 3] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2];
    std::memcpy(o, r, sizeof r);
}
bool inv3(const double m[9], double o[9]) {
    const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], k = m[8];
    const double det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
    if (!(std::fabs(det) > 1e-12) || !std::isfinite(det)) return false;
    const double r[9] = {(e * k - f * h) / det, (c * h - b * k) / det, (b * f - c * e) / det,
                         (f * g - d * k) / det, (a * k - c * g) / det, (c * d - a * f) / det,
                         (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det};
    std::memcpy(o, r, sizeof r);
    return true;
}
// EXIF LightSource -> correlated colour temperature (DNG SDK dng_illuminant_data table, the common ones)
double illuminant_cct(int code) {
    switch (code) {
    case 17: return 2856;   // standard light A
    case 3: case 24: return 3200;   // tungsten / ISO studio tungsten
    case 18: return 4874;   // standard light B
    case 19: return 6774;   // standard light C
    case 20: return 5503;   // D55
    case 1: case 21: return 6504;   // daylight / D65
    case 22: return 7504;   // D75
    case 23: return 5003;   // D50
    case 2: case 14: return 4230;   // fluorescent / cool white
    case 12: return 6430;   // daylight fluorescent
    case 13: return 5040;   // day white fluorescent
    case 15: return 3450;   // white fluorescent
    case 4: return 5500;    // flash
    case 9: return 5500;    // fine weather
    case 10: return 6500;   // cloudy
    case 11: return 7500;   // shade
    default: return 0;
    }
}
// McCamy's CCT from xy (enough to place the white between the two calibration illuminants)
double xy_cct(double x, double y) {
    const double n = (x - 0.3320) / (0.1858 - y);
    return 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33;
}
void bradford(const double src[3], const double dst[3], double o[9]) {
    static const double B[9] = {0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296};
    double Bi[9], s[3], d[3];
    inv3(B, Bi);
    mulv(B, src, s);
    mulv(B, dst, d);
    double D[9] = {d[0] / s[0], 0, 0, 0, d[1] / s[1], 0, 0, 0, d[2] / s[2]};
    mul3(Bi, D, o);
    mul3(o, B, o);
}
// camera RGB -> XYZ (D50) as a DNG reader builds it (see dng_camera_to_srgb); *w1_out = weight of calibration illuminant 1
bool camera_to_pcs(const std::vector<DngTag> &tags, const float neutral_in[3], double cam_to_pcs[9], double *w1_out) {
    double cm1[9], cm2[9], fm1[9], fm2[9];
    const bool has_cm1 = mat3(tags, 50721, cm1), has_cm2 = mat3(tags, 50722, cm2);
    const bool has_fm1 = mat3(tags, 50964, fm1), has_fm2 = mat3(tags, 50965, fm2);
    if (!has_cm1 && !has_cm2) return false;
    const DngTag *ti1 = find_tag(tags, 50778), *ti2 = find_tag(tags, 50779);
    const double t1 = ti1 ? illuminant_cct((int)tag_num(*ti1, 0)) : 0, t2 = ti2 ? illuminant_cct((int)tag_num(*ti2, 0)) : 0;
    // AnalogBalance (applied to the stored pixels already: DNG camera neutral = AB * reference neutral)
    double ab[3] = {1, 1, 1};
    if (const DngTag *t = find_tag(tags, 50727))
        for (int i = 0; i < 3; ++i) { const double v = tag_num(*t, (size_t)i); if (std::isfinite(v) && v > 0) ab[i] = v; }
    double neu[3];
    for (int i = 0; i < 3; ++i) {
        neu[i] = std::isfinite(neutral_in[i]) && neutral_in[i] > 0 ? neutral_in[i] : 1.0;
    }
    const double nmax = std::max(neu[0], std::max(neu[1], neu[2]));
    for (double &v : neu) v /= nmax;
    // weight of illuminant 1 at the as-shot white (DNG spec: linear in inverse CCT, clamped), found by iteration
    const bool dual = has_cm1 && has_cm2 && t1 > 0 && t2 > 0 && t1 != t2;
    double w1 = has_cm1 ? 1.0 : 0.0;
    auto blend = [&](const double a[9], const double b[9], double w, double o[9]) { for (int i = 0; i < 9; ++i) o[i] = w * a[i] + (1 - w) * b[i]; };
    double cm[9];
    blend(has_cm1 ? cm1 : cm2, has_cm2 ? cm2 : cm1, w1, cm);
    for (int it = 0; dual && it < 30; ++it) {
        blend(cm1, cm2, w1, cm);
        double abcm[9] = {ab[0] * cm[0], ab[0] * cm[1], ab[0] * cm[2], ab[1] * cm[3], ab[1] * cm[4], ab[1] * cm[5],
                          ab[2] * cm[6], ab[2] * cm[7], ab[2] * cm[8]};
        double inv[9], X[3];
        if (!inv3(abcm, inv)) return false;
        mulv(inv, neu, X);
        const double s = X[0] + X[1] + X[2];
        if (!(s > 0)) break;
        const double T = xy_cct(X[0] / s, X[1] / s);
        const double lo = std::min(t1, t2), hi = std::max(t1, t2);
        const double Tc = std::min(hi, std::max(lo, T));
        const double w = (1.0 / Tc - 1.0 / t2) / (1.0 / t1 - 1.0 / t2);
        if (std::fabs(w - w1) < 1e-7) { w1 = w; break; }
        w1 = w;
    }
    if (dual) blend(cm1, cm2, w1, cm);
    static const double D50[3] = {0.9642, 1.0, 0.8249};
    *w1_out = dual ? w1 : 1.0;
    const bool has_fm = has_fm1 || has_fm2;
    if (has_fm) {
        double fm[9];
        if (has_fm1 && has_fm2 && dual) blend(fm1, fm2, w1, fm);
        else std::memcpy(fm, has_fm1 ? fm1 : fm2, sizeof fm);
        // reference neutral = AB^-1 * camera neutral; CameraToPCS = FM * D * AB^-1, D = diag(1 / reference neutral)
        double D[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 3; ++i) D[i * 4] = 1.0 / (neu[i] / ab[i]) / ab[i];
        mul3(fm, D, cam_to_pcs);
    } else {
        double abcm[9] = {ab[0] * cm[0], ab[0] * cm[1], ab[0] * cm[2], ab[1] * cm[3], ab[1] * cm[4], ab[1] * cm[5],
                          ab[2] * cm[6], ab[2] * cm[7], ab[2] * cm[8]};
        double cam_to_xyz[9], white[3], ca[9];
        if (!inv3(abcm, cam_to_xyz)) return false;
        mulv(cam_to_xyz, neu, white);
        if (!(white[1] > 0)) return false;
        for (double &v : white) v /= white[1];
        bradford(white, D50, ca);
        mul3(ca, cam_to_xyz, cam_to_pcs);
    }
    // the camera neutral maps to the PCS white at Y = 1 (DNG SDK normalisation)
    double y[3];
    mulv(cam_to_pcs, neu, y);
    if (!(y[1] > 0)) return false;
    for (int i = 0; i < 9; ++i) {
        cam_to_pcs[i] /= y[1];
        if (!std::isfinite(cam_to_pcs[i])) return false;
    }
    return true;
}
// XYZ (D50) -> linear sRGB (D65), Bradford-adapted; XYZ (D50) -> linear ProPhoto (ROMM) RGB
const double kXyzD50ToSrgb[9] = {3.1338561, -1.6168667, -0.4906146, -0.9787684, 1.9161415, 0.0334540,
                                 0.0719453, -0.2289914, 1.4052427};
const double kXyzD50ToProPhoto[9] = {1.3459433, -0.2556075, -0.0511118, -0.5445989, 1.5081673, 0.0205351,
                                     0.0, 0.0, 1.2118128};

// DNG hue/sat/value table (ProfileHueSatMap / ProfileLookTable): dims hue x sat x val, entries (hue shift in degrees,
// sat scale, val scale), value-major then hue then sat (DNG spec 1.6 / SDK RefBaselineHueSatMap)
struct HsvTable {
    int hd = 0, sd = 0, vd = 0;
    std::vector<float> e;   // hd * sd * vd * 3
    bool srgb_v = false;    // value encoding 1 (sRGB gamma) for the lookup
    bool ok() const { return hd >= 1 && sd >= 2 && vd >= 1 && e.size() == (size_t)hd * sd * vd * 3; }
};
bool load_table(const std::vector<DngTag> &tags, uint16_t dims_code, uint16_t data_code, uint16_t enc_code, HsvTable &t) {
    const DngTag *d = find_tag(tags, dims_code), *v = find_tag(tags, data_code);
    if (!d || !v || d->count < 2) return false;
    t.hd = (int)tag_num(*d, 0);
    t.sd = (int)tag_num(*d, 1);
    t.vd = d->count >= 3 ? (int)tag_num(*d, 2) : 1;
    if (t.hd < 1 || t.sd < 2 || t.vd < 1 || t.hd > 1000 || t.sd > 1000 || t.vd > 1000) return false;
    const size_t n = (size_t)t.hd * t.sd * t.vd * 3;
    if (v->count < n) return false;
    t.e.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double x = tag_num(*v, i);
        if (!std::isfinite(x)) return false;
        t.e[i] = (float)x;
    }
    if (const DngTag *en = find_tag(tags, enc_code)) t.srgb_v = tag_num(*en, 0) == 1.0;
    return true;
}
float srgb_enc(float l) { l = std::min(1.0f, std::max(0.0f, l)); return l <= 0.0031308f ? 12.92f * l : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f; }
void apply_hsv_table(const HsvTable &t, float rgb[3]) {
    const float r = rgb[0], g = rgb[1], b = rgb[2];
    const float mx = std::max(r, std::max(g, b)), mn = std::min(r, std::min(g, b)), gap = mx - mn;
    float h = 0, s = 0, v = mx;
    if (gap > 0 && mx > 0) {
        if (r == mx) { h = (g - b) / gap; if (h < 0) h += 6; }
        else if (g == mx) h = 2 + (b - r) / gap;
        else h = 4 + (r - g) / gap;
        s = gap / mx;
    }
    const float hs = h * ((float)t.hd / 6.0f), ss = s * (float)(t.sd - 1);
    int h0 = std::min((int)hs, t.hd - 1);
    const int h1 = h0 >= t.hd - 1 ? 0 : h0 + 1;
    const int s0 = std::min((int)ss, t.sd - 2);
    const float hf = hs - (float)h0, sf = ss - (float)s0;
    int v0 = 0;
    float vf = 0;
    if (t.vd > 1) {
        const float vv = (t.srgb_v ? srgb_enc(v) : std::min(1.0f, std::max(0.0f, v))) * (float)(t.vd - 1);
        v0 = std::min((int)vv, t.vd - 2);
        vf = vv - (float)v0;
    }
    float acc[3] = {0, 0, 0};
    for (int dv = 0; dv < (t.vd > 1 ? 2 : 1); ++dv)
        for (int dh = 0; dh < 2; ++dh)
            for (int ds = 0; ds < 2; ++ds) {
                const float wgt = (t.vd > 1 ? (dv ? vf : 1 - vf) : 1.0f) * (dh ? hf : 1 - hf) * (ds ? sf : 1 - sf);
                const size_t i = (((size_t)(v0 + dv) * t.hd + (size_t)(dh ? h1 : h0)) * t.sd + (size_t)(s0 + ds)) * 3;
                for (int c = 0; c < 3; ++c) acc[c] += wgt * t.e[i + (size_t)c];
            }
    h += acc[0] * (6.0f / 360.0f);
    s = std::min(1.0f, s * acc[1]);
    v = std::min(1.0f, v * acc[2]);
    h = std::fmod(h, 6.0f);
    if (h < 0) h += 6.0f;
    const int i = std::min(5, (int)h);
    const float f = h - (float)i, p = v * (1 - s), q = v * (1 - s * f), u = v * (1 - s * (1 - f));
    switch (i) {
    case 0: rgb[0] = v; rgb[1] = u; rgb[2] = p; break;
    case 1: rgb[0] = q; rgb[1] = v; rgb[2] = p; break;
    case 2: rgb[0] = p; rgb[1] = v; rgb[2] = u; break;
    case 3: rgb[0] = p; rgb[1] = q; rgb[2] = v; break;
    case 4: rgb[0] = u; rgb[1] = p; rgb[2] = v; break;
    default: rgb[0] = v; rgb[1] = p; rgb[2] = q; break;
    }
}
}  // namespace

bool dng_camera_to_srgb(const std::vector<DngTag> &tags, const float neutral[3], float out[9]) {
    double pcs[9], w1 = 1, m[9];
    if (!camera_to_pcs(tags, neutral, pcs, &w1)) return false;
    mul3(kXyzD50ToSrgb, pcs, m);
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(m[i])) return false;
        out[i] = (float)m[i];
    }
    return true;
}

void dng_render_preview(const std::vector<DngTag> &tags, const float neutral[3], const float *cam, size_t n_px, uint8_t *out) {
    const float ex = std::exp2(dng_baseline_exposure(tags));
    double pcs[9], w1 = 1;
    if (!camera_to_pcs(tags, neutral, pcs, &w1)) {   // no colour matrix: white balance only
        float g[3];
        for (int c = 0; c < 3; ++c) g[c] = std::isfinite(neutral[c]) && neutral[c] > 0 ? 1.0f / neutral[c] : 1.0f;
        const float gmin = std::min(g[0], std::min(g[1], g[2]));
        for (size_t i = 0; i < n_px; ++i)
            for (int c = 0; c < 3; ++c) out[i * 3 + (size_t)c] = (uint8_t)std::min(255.0f, srgb_enc(cam[i * 3 + (size_t)c] * g[c] / gmin * ex) * 255.0f + 0.5f);
        return;
    }
    // hue/sat map: map 1 and map 2 blended with the matrices' illuminant weight (DNG spec)
    HsvTable hs1, hs2, look;
    const bool has1 = load_table(tags, 50937, 50938, 51107, hs1), has2 = load_table(tags, 50937, 50939, 51107, hs2);
    HsvTable hs = has1 ? hs1 : hs2;
    if (has1 && has2) for (size_t i = 0; i < hs.e.size(); ++i) hs.e[i] = (float)(w1 * hs1.e[i] + (1 - w1) * hs2.e[i]);
    const bool has_hs = has1 || has2;
    const bool has_look = load_table(tags, 50981, 50982, 51108, look);
    double to_pp[9], pp_to_srgb[9], pp_to_xyz[9];
    mul3(kXyzD50ToProPhoto, pcs, to_pp);
    inv3(kXyzD50ToProPhoto, pp_to_xyz);
    mul3(kXyzD50ToSrgb, pp_to_xyz, pp_to_srgb);
    const size_t block = 4096;
    par61::rows((int)((n_px + block - 1) / block), 1, [&](int ba, int bb) {
    for (size_t i = (size_t)ba * block; i < std::min(n_px, (size_t)bb * block); ++i) {
        const float *c = cam + i * 3;
        float p[3];
        for (int r = 0; r < 3; ++r)
            p[r] = std::max(0.0f, (float)(to_pp[r * 3] * c[0] + to_pp[r * 3 + 1] * c[1] + to_pp[r * 3 + 2] * c[2]));
        if (has_hs) apply_hsv_table(hs, p);
        for (float &v : p) v *= ex;   // exposure ramp (BaselineExposure), then the look table on the exposed values
        if (has_look) {
            for (float &v : p) v = std::min(1.0f, v);
            apply_hsv_table(look, p);
        }
        for (int r = 0; r < 3; ++r) {
            const float l = (float)(pp_to_srgb[r * 3] * p[0] + pp_to_srgb[r * 3 + 1] * p[1] + pp_to_srgb[r * 3 + 2] * p[2]);
            out[i * 3 + (size_t)r] = (uint8_t)std::min(255.0f, srgb_enc(l) * 255.0f + 0.5f);
        }
    }
    });
}

float dng_baseline_exposure(const std::vector<DngTag> &tags) {
    const DngTag *t = find_tag(tags, 50730);
    double v = t ? tag_num(*t, 0) : 0.0;
    if (const DngTag *o = find_tag(tags, 51109)) { const double b = tag_num(*o, 0); if (std::isfinite(b)) v += b; }
    return std::isfinite(v) ? (float)v : 0.0f;
}

void dng_preview_size(int W, int H, int max_side, int &PW, int &PH) {
    const double k = std::min(1.0, (double)max_side / (double)std::max(W, H));
    PW = std::max(1, (int)(W * k + 0.5));
    PH = std::max(1, (int)(H * k + 0.5));
}

DngWriter61::~DngWriter61() { abort(); }

void DngWriter61::abort() {
    if (f_) {
        std::fclose(f_);
        f_ = nullptr;
        std::remove(path_.c_str());
    }
}

bool DngWriter61::open(const std::string &path, int W, int H, int PW, int PH, const std::vector<DngTag> &tags, int black,
                          int white, const std::string &software) {
    abort();
    path_ = path;
    W_ = W; H_ = H; PW_ = PW; PH_ = PH; rows_done_ = 0;
    const int strip_rows = 64;
    const uint32_t row_bytes = (uint32_t)W * 6u;
    const int nstrips = (H + strip_rows - 1) / strip_rows;
    Ifd ifd0, sub;
    ifd0.add(dng_tag_long(254, {1}));
    ifd0.add(dng_tag_long(256, {(uint32_t)PW}));
    ifd0.add(dng_tag_long(257, {(uint32_t)PH}));
    ifd0.add(dng_tag_short(258, {8, 8, 8}));
    ifd0.add(dng_tag_short(259, {1}));
    ifd0.add(dng_tag_short(262, {2}));
    ifd0.add(dng_tag_long(273, {0}));
    ifd0.add(dng_tag_short(277, {3}));
    ifd0.add(dng_tag_long(278, {(uint32_t)PH}));
    ifd0.add(dng_tag_long(279, {(uint32_t)PW * (uint32_t)PH * 3u}));
    ifd0.add(dng_tag_short(284, {1}));
    if (!software.empty()) ifd0.add(dng_tag_ascii(305, software));
    ifd0.add(dng_tag_long(330, {0}));
    for (const DngTag &t : tags) ifd0.add(t);
    ifd0.add(dng_tag_bytes(50706, 1, {1, 4, 0, 0}));
    ifd0.add(dng_tag_bytes(50707, 1, {1, 1, 0, 0}));
    sub.add(dng_tag_long(254, {0}));
    sub.add(dng_tag_long(256, {(uint32_t)W}));
    sub.add(dng_tag_long(257, {(uint32_t)H}));
    sub.add(dng_tag_short(258, {16, 16, 16}));
    sub.add(dng_tag_short(259, {1}));
    sub.add(dng_tag_short(262, {34892}));
    sub.add(dng_tag_long(273, std::vector<uint32_t>((size_t)nstrips, 0)));
    sub.add(dng_tag_short(277, {3}));
    sub.add(dng_tag_long(278, {(uint32_t)strip_rows}));
    std::vector<uint32_t> counts((size_t)nstrips);
    for (int i = 0; i < nstrips; ++i) counts[(size_t)i] = (uint32_t)std::min(strip_rows, H - i * strip_rows) * row_bytes;
    sub.add(dng_tag_long(279, counts));
    sub.add(dng_tag_short(284, {1}));
    sub.add(dng_tag_short(50713, {1, 1}));
    sub.add(dng_tag_long(50714, {(uint32_t)black, (uint32_t)black, (uint32_t)black}));
    sub.add(dng_tag_long(50717, {(uint32_t)white, (uint32_t)white, (uint32_t)white}));
    sub.add(dng_tag_long(50719, {0, 0}));
    sub.add(dng_tag_long(50720, {(uint32_t)W, (uint32_t)H}));
    // layout: header | IFD0 | SubIFD | raw strips | preview pixels
    const uint32_t off_ifd0 = 8;
    uint32_t off_sub = off_ifd0 + (uint32_t)ifd0.size();
    off_sub += off_sub & 1;
    uint32_t off_raw = off_sub + (uint32_t)sub.size();
    off_raw += off_raw & 1;
    const uint64_t raw_bytes = (uint64_t)row_bytes * (uint64_t)H;
    off_prev_ = off_raw + raw_bytes;
    off_prev_ += off_prev_ & 1;
    if (off_prev_ + (uint64_t)PW * PH * 3 > 0xffffffffull) return false;
    ifd0.add(dng_tag_long(273, {(uint32_t)off_prev_}));
    ifd0.add(dng_tag_long(330, {off_sub}));
    std::vector<uint32_t> offs((size_t)nstrips);
    for (int i = 0; i < nstrips; ++i) offs[(size_t)i] = off_raw + (uint32_t)i * (uint32_t)strip_rows * row_bytes;
    sub.add(dng_tag_long(273, offs));
    const std::vector<uint8_t> b0 = ifd0.serialize(off_ifd0), b1 = sub.serialize(off_sub);
    f_ = std::fopen(path.c_str(), "wb");
    if (!f_) return false;
    std::vector<uint8_t> head = {'I', 'I', '*', 0};
    put32(head, off_ifd0);
    head.insert(head.end(), b0.begin(), b0.end());
    head.resize(off_sub, 0);
    head.insert(head.end(), b1.begin(), b1.end());
    head.resize(off_raw, 0);
    if (std::fwrite(head.data(), 1, head.size(), f_) != head.size()) { abort(); return false; }
    return true;
}

bool DngWriter61::write_rows(const uint16_t *rgb, int rows) {
    if (!f_ || rows <= 0 || rows_done_ + rows > H_) return false;
    const size_t n = (size_t)rows * (size_t)W_ * 3;
    // little-endian samples (every target of this app is little-endian; checked at run time)
    const uint16_t probe = 1;
    if (*(const uint8_t *)&probe != 1) return false;
    if (std::fwrite(rgb, 2, n, f_) != n) { abort(); return false; }
    rows_done_ += rows;
    return true;
}

bool DngWriter61::close(const uint8_t *preview) {
    if (!f_ || rows_done_ != H_) { abort(); return false; }
    const long pos = std::ftell(f_);
    for (long p = pos; p < (long)off_prev_; ++p) std::fputc(0, f_);
    const size_t n = (size_t)PW_ * PH_ * 3;
    bool ok = std::fwrite(preview, 1, n, f_) == n;
    ok = (std::fclose(f_) == 0) && ok;
    f_ = nullptr;
    if (!ok) std::remove(path_.c_str());
    return ok;
}

// the mask PNGs: the reference's own PNG writer (cpu/png61.cpp, LZ77 + fixed Huffman, no zlib), so the files are
// byte-identical to mfm61.exe's
bool write_png_gray8(const std::string &path, const uint8_t *px, int w, int h) { return write_png(path, px, w, h, 1); }

bool write_mask_png(const std::string &path, const std::vector<uint8_t> &m, int GW, int GH, int orientation) {
    // the PNG carries no orientation tag: store it upright, as the photo is shown (TIFF Orientation 1 .. 8;
    // display pixel (x, y) of the W' x H' image reads stored pixel (sx, sy) of the GW x GH mask)
    const int o = (orientation >= 1 && orientation <= 8) ? orientation : 1;
    const bool swap = o >= 5;
    const int DW = swap ? GH : GW, DH = swap ? GW : GH;
    std::vector<uint8_t> up(o == 1 ? 0 : (size_t)GW * GH);
    if (o != 1)
        for (int y = 0; y < DH; ++y)
            for (int x = 0; x < DW; ++x) {
                int sx = x, sy = y;
                switch (o) {
                case 2: sx = GW - 1 - x; break;
                case 3: sx = GW - 1 - x; sy = GH - 1 - y; break;
                case 4: sy = GH - 1 - y; break;
                case 5: sx = y; sy = x; break;
                case 6: sx = y; sy = GH - 1 - x; break;
                case 7: sx = GW - 1 - y; sy = GH - 1 - x; break;
                case 8: sx = GW - 1 - y; sy = x; break;
                default: break;
                }
                up[(size_t)y * DW + x] = m[(size_t)sy * GW + sx];
            }
    return write_png_gray8(path, o == 1 ? m.data() : up.data(), DW, DH);
}

}  // namespace mfm61
