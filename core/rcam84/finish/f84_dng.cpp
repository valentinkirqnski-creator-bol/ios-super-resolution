// See f84_dng.h. Little-endian and big-endian TIFF; lossless JPEG (ITU-T T.81 SOF3, predictor 1..7) tiles/strips.
#include "f84_dng.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>

namespace f84 {

namespace {

struct Tiff {
    std::vector<uint8_t> d;
    bool le = true;
    uint32_t u16(size_t o) const { return o + 2 > d.size() ? 0 : le ? (d[o] | d[o + 1] << 8) : (d[o] << 8 | d[o + 1]); }
    uint32_t u32(size_t o) const {
        if (o + 4 > d.size()) return 0;
        return le ? (uint32_t)d[o] | (uint32_t)d[o + 1] << 8 | (uint32_t)d[o + 2] << 16 | (uint32_t)d[o + 3] << 24
                  : (uint32_t)d[o] << 24 | (uint32_t)d[o + 1] << 16 | (uint32_t)d[o + 2] << 8 | (uint32_t)d[o + 3];
    }
    double f64(size_t o) const {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) v |= (uint64_t)(o + i < d.size() ? d[o + i] : 0) << (le ? 8 * i : 8 * (7 - i));
        double r;
        std::memcpy(&r, &v, 8);
        return r;
    }
};

struct Entry {
    uint32_t type = 0, count = 0;
    size_t off = 0;   // offset of the value data
};
using Ifd = std::map<uint32_t, Entry>;

const int kTypeSize[] = {0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4};

bool read_ifd(const Tiff& t, size_t o, Ifd& ifd, uint32_t* next = nullptr) {
    if (o + 2 > t.d.size()) return false;
    const uint32_t n = t.u16(o);
    for (uint32_t i = 0; i < n; i++) {
        const size_t e = o + 2 + 12 * i;
        Entry en;
        const uint32_t tag = t.u16(e);
        en.type = t.u16(e + 2);
        en.count = t.u32(e + 4);
        const int sz = en.type < 14 ? kTypeSize[en.type] : 1;
        en.off = (size_t)sz * en.count <= 4 ? e + 8 : t.u32(e + 8);
        ifd[tag] = en;
    }
    if (next) *next = t.u32(o + 2 + 12 * n);
    return true;
}

double val(const Tiff& t, const Entry& e, uint32_t i) {
    switch (e.type) {
        case 1: case 7: return t.d[e.off + i];
        case 3: return t.u16(e.off + 2 * i);
        case 4: return t.u32(e.off + 4 * i);
        case 8: return (int16_t)t.u16(e.off + 2 * i);
        case 9: return (int32_t)t.u32(e.off + 4 * i);
        case 5: { double den = t.u32(e.off + 8 * i + 4); return den ? t.u32(e.off + 8 * i) / den : 0; }
        case 10: { double den = (int32_t)t.u32(e.off + 8 * i + 4); return den ? (int32_t)t.u32(e.off + 8 * i) / den : 0; }
        case 11: { uint32_t u = t.u32(e.off + 4 * i); float f; std::memcpy(&f, &u, 4); return f; }
        case 12: return t.f64(e.off + 8 * i);
    }
    return 0;
}

bool get(const Tiff& t, const Ifd& ifd, uint32_t tag, double& v, uint32_t i = 0) {
    auto it = ifd.find(tag);
    if (it == ifd.end() || i >= it->second.count) return false;
    v = val(t, it->second, i);
    return true;
}

// ---- lossless JPEG decoder (any precision, predictors 1..7, no restart markers)
struct HuffTab {
    int maxcode[18], valptr[17], mincode[17];
    uint8_t vals[256];
    bool ok = false;
};

void build_huff(const uint8_t* bits, const uint8_t* vals, int nv, HuffTab& h) {
    int code = 0, k = 0;
    for (int l = 1; l <= 16; l++) {
        h.valptr[l] = k;
        h.mincode[l] = code;
        code += bits[l - 1];
        k += bits[l - 1];
        h.maxcode[l] = bits[l - 1] ? code - 1 : -1;
        code <<= 1;
    }
    h.maxcode[17] = 0x7fffffff;
    std::memcpy(h.vals, vals, std::min(nv, 256));
    h.ok = true;
}

struct BitIn {
    const uint8_t* p;
    const uint8_t* e;
    uint32_t acc = 0;
    int n = 0;
    int bit() {
        if (!n) {
            uint8_t b = 0;
            if (p < e) {
                b = *p++;
                if (b == 0xFF) {
                    if (p < e && *p == 0) ++p;
                    else { b = 0; --p; }    // marker: feed zeros
                }
            }
            acc = b;
            n = 8;
        }
        return (acc >> --n) & 1;
    }
    int bits(int k) { int v = 0; while (k--) v = (v << 1) | bit(); return v; }
};

bool ljpeg_decode_any(const uint8_t* data, size_t len, std::vector<uint16_t>& out, int& W, int& H, int& NC,
                      std::string& err) {
    if (len < 4 || data[0] != 0xFF || data[1] != 0xD8) { err = "not a JPEG stream"; return false; }
    HuffTab ht[4];
    int prec = 0, comps = 0, pred = 0, pt = 0, td[4] = {0, 0, 0, 0};
    size_t pos = 2;
    W = H = NC = 0;
    while (pos + 4 <= len) {
        if (data[pos] != 0xFF) { ++pos; continue; }
        const uint8_t m = data[pos + 1];
        if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) { pos += 2; continue; }
        const size_t seg = (size_t)data[pos + 2] << 8 | data[pos + 3];
        const uint8_t* p = data + pos + 4;
        if (m == 0xC3) {
            prec = p[0]; H = p[1] << 8 | p[2]; W = p[3] << 8 | p[4]; comps = p[5];
        } else if (m == 0xC4) {
            size_t q = 0;
            while (q + 17 <= seg - 2) {
                const int th = p[q] & 15;
                int nv = 0;
                for (int i = 1; i <= 16; i++) nv += p[q + i];
                if (th < 4) build_huff(p + q + 1, p + q + 17, nv, ht[th]);
                q += 17 + nv;
            }
        } else if (m == 0xDA) {
            const int ns = p[0];
            for (int c = 0; c < ns && c < 4; c++) td[c] = p[2 + 2 * c] >> 4;
            pred = p[1 + 2 * ns];
            pt = p[3 + 2 * ns] & 15;
            pos += 2 + seg;
            NC = ns;
            break;
        }
        pos += 2 + seg;
    }
    if (!W || !H || NC < 1 || NC > 4 || NC != comps || pred < 1 || pred > 7) { err = "unsupported LJ92 stream"; return false; }
    out.assign((size_t)W * H * NC, 0);
    BitIn br{data + pos, data + len};
    auto sym = [&](const HuffTab& h) {
        int code = br.bit(), l = 1;
        while (l <= 16 && code > h.maxcode[l]) { code = code << 1 | br.bit(); ++l; }
        if (l > 16) return 0;
        return (int)h.vals[h.valptr[l] + code - h.mincode[l]];
    };
    const int rowlen = W * NC;
    for (int y = 0; y < H; y++) {
        uint16_t* r = &out[(size_t)y * rowlen];
        const uint16_t* u = y ? r - rowlen : nullptr;
        for (int x = 0; x < W; x++)
            for (int c = 0; c < NC; c++) {
                const int s = sym(ht[td[c]]);
                int v = 0;
                if (s == 16) v = 32768;
                else if (s) { v = br.bits(s); if (v < (1 << (s - 1))) v -= (1 << s) - 1; }
                int P;
                const int i = x * NC + c;
                if (y == 0 && x == 0) P = 1 << (prec - pt - 1);
                else if (y == 0) P = r[i - NC];
                else if (x == 0) P = u[i];
                else {
                    const int Ra = r[i - NC], Rb = u[i], Rc = u[i - NC];
                    switch (pred) {
                        case 1: P = Ra; break;
                        case 2: P = Rb; break;
                        case 3: P = Rc; break;
                        case 4: P = Ra + Rb - Rc; break;
                        case 5: P = Ra + ((Rb - Rc) >> 1); break;
                        case 6: P = Rb + ((Ra - Rc) >> 1); break;
                        default: P = (Ra + Rb) >> 1; break;
                    }
                }
                r[i] = (uint16_t)(P + v);
            }
    }
    return true;
}

bool load_file(const std::string& path, Tiff& t, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    t.d.resize(n > 0 ? (size_t)n : 0);
    const size_t got = std::fread(t.d.data(), 1, t.d.size(), f);
    std::fclose(f);
    if (got != t.d.size() || t.d.size() < 8) { err = "short read " + path; return false; }
    if (t.d[0] == 'I' && t.d[1] == 'I') t.le = true;
    else if (t.d[0] == 'M' && t.d[1] == 'M') t.le = false;
    else { err = "not a TIFF/DNG: " + path; return false; }
    return true;
}

// Collect IFD0 + chain + SubIFDs (one level) ; returns them in file order
void all_ifds(const Tiff& t, std::vector<Ifd>& out) {
    uint32_t o = t.u32(4);
    int guard = 0;
    while (o && o < t.d.size() && guard++ < 16) {
        Ifd ifd;
        uint32_t next = 0;
        if (!read_ifd(t, o, ifd, &next)) break;
        out.push_back(ifd);
        auto it = ifd.find(330);   // SubIFDs
        if (it != ifd.end())
            for (uint32_t i = 0; i < it->second.count; i++) {
                Ifd sub;
                if (read_ifd(t, (size_t)val(t, it->second, i), sub)) out.push_back(sub);
            }
        o = next;
    }
}

bool decode_image(const Tiff& t, const Ifd& ifd, int w, int h, int spp, std::vector<uint16_t>& out, std::string& err) {
    double comp = 1, bps = 16;
    get(t, ifd, 259, comp);
    get(t, ifd, 258, bps);
    out.assign((size_t)w * h * spp, 0);
    const bool tiled = ifd.count(322);
    double tw = w, th = h;
    if (tiled) { get(t, ifd, 322, tw); get(t, ifd, 323, th); }
    else { double rps = h; get(t, ifd, 278, rps); th = rps; }
    const uint32_t offtag = tiled ? 324 : 273, cnttag = tiled ? 325 : 279;
    auto io = ifd.find(offtag), ic = ifd.find(cnttag);
    if (io == ifd.end() || ic == ifd.end()) { err = "no image data"; return false; }
    const int tiles_x = tiled ? (int)((w + tw - 1) / tw) : 1;
    for (uint32_t k = 0; k < io->second.count; k++) {
        const size_t o = (size_t)val(t, io->second, k), n = (size_t)val(t, ic->second, k);
        if (o + n > t.d.size()) { err = "image data out of file"; return false; }
        const int x0 = tiled ? (int)(k % tiles_x) * (int)tw : 0, y0 = tiled ? (int)(k / tiles_x) * (int)th : (int)(k * th);
        const int bw = (int)tw, bh = (int)th;
        std::vector<uint16_t> blk;
        if (comp == 7) {
            int W, H, NC;
            if (!ljpeg_decode_any(&t.d[o], n, blk, W, H, NC, err)) return false;
            if ((size_t)W * H * NC < (size_t)bw * bh * spp) {
                if (!tiled && (size_t)W * NC == (size_t)bw * spp) {} else { err = "LJ92 tile size mismatch"; return false; }
            }
        } else if (comp == 1 && bps == 16) {
            blk.resize(n / 2);
            for (size_t i = 0; i < blk.size(); i++) blk[i] = (uint16_t)t.u16(o + 2 * i);
        } else { err = "unsupported compression/bit depth"; return false; }
        for (int y = 0; y < bh && y0 + y < h; y++)
            for (int x = 0; x < bw && x0 + x < w; x++)
                for (int c = 0; c < spp; c++) {
                    const size_t si = ((size_t)y * bw + x) * spp + c;
                    if (si < blk.size()) out[(((size_t)(y0 + y)) * w + x0 + x) * spp + c] = blk[si];
                }
    }
    return true;
}

}  // namespace

bool dng_read_frame(const std::string& path, bool load_raw, DngFrame& f, std::string& err) {
    Tiff t;
    if (!load_file(path, t, err)) return false;
    std::vector<Ifd> ifds;
    all_ifds(t, ifds);
    if (ifds.empty()) { err = "no IFD"; return false; }
    const Ifd& ifd0 = ifds[0];
    f.file = std::filesystem::path(path).filename().string();
    // colour / WB / noise in IFD0
    for (int i = 0; i < 3; i++) get(t, ifd0, 50728, f.as_shot_neutral[i], i);
    get(t, ifd0, 51041, f.noise_profile[0], 0);
    get(t, ifd0, 51041, f.noise_profile[1], 1);
    if (ifd0.count(50722)) { f.has_cm2 = true; for (int i = 0; i < 9; i++) get(t, ifd0, 50722, f.color_matrix[i], i);
        if (ifd0.count(50721)) for (int i = 0; i < 9; i++) get(t, ifd0, 50721, f.color_matrix_lamp[i], i); }
    else if (ifd0.count(50721)) { f.has_cm2 = true; for (int i = 0; i < 9; i++) get(t, ifd0, 50721, f.color_matrix[i], i); }
    if (ifd0.count(50965)) { f.has_fm2 = true; for (int i = 0; i < 9; i++) get(t, ifd0, 50965, f.forward_matrix[i], i); }
    else if (ifd0.count(50964)) { f.has_fm2 = true; for (int i = 0; i < 9; i++) get(t, ifd0, 50964, f.forward_matrix[i], i); }
    // EXIF
    double eo = 0;
    if (get(t, ifd0, 34665, eo)) {
        Ifd ex;
        if (read_ifd(t, (size_t)eo, ex)) {
            get(t, ex, 33434, f.exposure_time_s);
            double iso = 0;
            if (get(t, ex, 34855, iso)) f.iso = (int)iso;
        }
    }
    // raw IFD: NewSubfileType 0 with CFA photometric
    const Ifd* raw = nullptr;
    for (const Ifd& d : ifds) {
        double nst = 0, ph = 0;
        get(t, d, 254, nst);
        get(t, d, 262, ph);
        if (nst == 0 && ph == 32803) { raw = &d; break; }
    }
    if (!raw) { err = "no CFA raw IFD in " + path; return false; }
    double w = 0, h = 0, wl = 0;
    get(t, *raw, 256, w);
    get(t, *raw, 257, h);
    f.width = (int)w;
    f.height = (int)h;
    get(t, *raw, 50717, wl);
    f.white_level = (int)wl;
    double rd0 = 1, rd1 = 1;
    get(t, *raw, 50713, rd0, 0);
    get(t, *raw, 50713, rd1, 1);
    auto ib = raw->find(50714);
    for (int i = 0; i < 4; i++) {
        double b = 0;
        if (ib != raw->end()) {
            const uint32_t n = ib->second.count;
            const int y = i / 2, x = i % 2;
            const uint32_t idx = n >= 4 ? (uint32_t)i : (uint32_t)((y % (int)rd0) * (int)rd1 + (x % (int)rd1)) % std::max<uint32_t>(n, 1);
            b = val(t, ib->second, idx);
        }
        f.black_level[i] = (float)b;
    }
    auto ic = raw->find(33422);
    if (ic != raw->end())
        for (int i = 0; i < 4 && i < (int)ic->second.count; i++) f.cfa[i] = (int)val(t, ic->second, i);
    const char* pat = nullptr;
    char s[5] = {0};
    for (int i = 0; i < 4; i++) s[i] = "rgb?"[std::min(f.cfa[i], 3)];
    pat = s;
    f.bayer = !std::strcmp(pat, "rggb") ? 1 : !std::strcmp(pat, "bggr") ? 2 : !std::strcmp(pat, "grbg") ? 3
            : !std::strcmp(pat, "gbrg") ? 4 : 0;
    if (load_raw && !decode_image(t, *raw, f.width, f.height, 1, f.raw, err)) return false;
    return true;
}

bool dng_first_in_dir(const std::string& dir, std::string& path, std::string& err) {
    std::vector<std::string> names;
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::string n = e.path().filename().string(), lo = n;
        for (char& c : lo) c = (char)std::tolower((unsigned char)c);
        if (lo.size() > 4 && lo.substr(lo.size() - 4) == ".dng") names.push_back(n);
    }
    if (ec || names.empty()) { err = "no .dng in " + dir; return false; }
    std::sort(names.begin(), names.end());
    path = (std::filesystem::path(dir) / names[0]).string();
    return true;
}

bool dng_read_linear(const std::string& path, std::vector<uint16_t>& rgb, int& w, int& h, std::string& err) {
    Tiff t;
    if (!load_file(path, t, err)) return false;
    std::vector<Ifd> ifds;
    all_ifds(t, ifds);
    for (const Ifd& d : ifds) {
        double ph = 0, spp = 1;
        get(t, d, 262, ph);
        get(t, d, 277, spp);
        if (ph == 34892 && spp == 3) {
            double W = 0, H = 0;
            get(t, d, 256, W);
            get(t, d, 257, H);
            w = (int)W;
            h = (int)H;
            return decode_image(t, d, w, h, 3, rgb, err);
        }
    }
    err = "no 3-sample LinearRaw IFD in " + path;
    return false;
}

}  // namespace f84
