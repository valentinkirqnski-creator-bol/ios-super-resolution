// Raw input exactly as the reference reads it -- see wr_io.h.
#include "wr_io.h"

#include <cstdio>
#include <cstring>

#include "libraw/libraw.h"

namespace wr {

namespace {

// Minimal TIFF reader: IFD0 tag lookup (the NoiseProfile lives in IFD0 of a DNG).
struct Tiff {
    std::vector<uint8_t> b;
    bool le = true;
    uint16_t u16(size_t o) const {
        if (o + 2 > b.size()) return 0;
        return le ? (uint16_t)(b[o] | b[o + 1] << 8) : (uint16_t)(b[o] << 8 | b[o + 1]);
    }
    uint32_t u32(size_t o) const {
        if (o + 4 > b.size()) return 0;
        return le ? (uint32_t)b[o] | (uint32_t)b[o + 1] << 8 | (uint32_t)b[o + 2] << 16 | (uint32_t)b[o + 3] << 24
                  : (uint32_t)b[o] << 24 | (uint32_t)b[o + 1] << 16 | (uint32_t)b[o + 2] << 8 | (uint32_t)b[o + 3];
    }
    double f64(size_t o) const {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            if (o + i >= b.size()) return 0;
            v |= (uint64_t)b[o + (le ? i : 7 - i)] << (8 * i);
        }
        double d;
        std::memcpy(&d, &v, 8);
        return d;
    }
};

void expand(const std::vector<double>& a, const std::vector<double>& b, double alpha[4], double beta[4]) {
    if (a.size() == 1) {
        for (int c = 0; c < 4; ++c) { alpha[c] = a[0]; beta[c] = b[0]; }
    } else if (a.size() == 3) {
        const int m[4] = {0, 1, 2, 1};
        for (int c = 0; c < 4; ++c) { alpha[c] = a[m[c]]; beta[c] = b[m[c]]; }
    } else {
        for (int c = 0; c < 4; ++c) { alpha[c] = a[c]; beta[c] = b[c]; }
    }
}

}  // namespace

bool read_noise_profile(const std::string& path, double alpha[4], double beta[4]) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    Tiff t;
    t.b.resize(1 << 20);   // IFD0 and its values are near the start of the file
    t.b.resize(std::fread(t.b.data(), 1, t.b.size(), f));
    std::fclose(f);
    if (t.b.size() < 8) return false;
    if (t.b[0] == 'I' && t.b[1] == 'I') t.le = true;
    else if (t.b[0] == 'M' && t.b[1] == 'M') t.le = false;
    else return false;
    const uint32_t ifd = t.u32(4);
    const uint16_t n = t.u16(ifd);
    for (uint16_t i = 0; i < n; ++i) {
        const size_t e = ifd + 2 + (size_t)i * 12;
        if (t.u16(e) != 0xC761) continue;
        const uint16_t type = t.u16(e + 2);
        const uint32_t count = t.u32(e + 4);
        if (type != 12 || count < 2 || (count & 1)) return false;   // DOUBLE pairs
        const uint32_t off = t.u32(e + 8);
        std::vector<double> a, b;
        for (uint32_t k = 0; k < count; k += 2) {
            a.push_back(t.f64(off + (size_t)k * 8));
            b.push_back(t.f64(off + (size_t)(k + 1) * 8));
        }
        if (a.size() != 1 && a.size() != 3 && a.size() != 4) return false;
        expand(a, b, alpha, beta);
        return true;
    }
    return false;
}

bool read_dng(const std::string& path, std::vector<uint16_t>& raw, RawInfo& info) {
    LibRaw lr;
    if (lr.open_file(path.c_str()) != LIBRAW_SUCCESS) return false;
    if (lr.unpack() != LIBRAW_SUCCESS || !lr.imgdata.rawdata.raw_image) return false;
    const int W = lr.imgdata.rawdata.sizes.raw_width, H = lr.imgdata.rawdata.sizes.raw_height;
    const int pitch = lr.imgdata.rawdata.sizes.raw_pitch / 2;
    info.width = W;
    info.height = H;
    raw.resize((size_t)W * H);
    for (int y = 0; y < H; ++y)
        std::memcpy(&raw[(size_t)y * W], lr.imgdata.rawdata.raw_image + (size_t)y * pitch, (size_t)W * 2);
    const libraw_colordata_t& C = lr.imgdata.rawdata.color;   // rawpy reads rawdata.color
    for (int c = 0; c < 4; ++c) info.black[c] = (double)C.black + (double)C.cblack[c];
    info.white = (double)C.maximum;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) info.pattern[i][j] = lr.COLOR(i, j);
    info.has_noise = read_noise_profile(path, info.alpha, info.beta);
    info.exposure = lr.imgdata.other.shutter * lr.imgdata.other.iso_speed;
    {
        float m[4];
        for (int c = 0; c < 4; ++c) m[c] = lr.imgdata.color.cam_mul[c];
        if (!(m[3] > 0.f)) m[3] = m[1];
        if (m[1] > 0.f && m[0] > 0.f && m[2] > 0.f)
            for (int c = 0; c < 4; ++c) info.wb[c] = m[c] / m[1];
    }
    lr.recycle();
    return true;
}

void normalize_raw(const uint16_t* raw, int w, int h, size_t stride, const RawInfo& info, Plane& out) {
    int cfa[2][2];
    info.cfa(cfa);
    // flips of cfa_to_rggb (for even sizes, a flip changes the parity of every row / column)
    const bool fx = (cfa[0][0] == 2) || (cfa[0][0] == 1 && cfa[0][1] == 0);   // BGGR, GBRG
    const bool fy = (cfa[0][0] == 2) || (cfa[0][0] == 1 && cfa[0][1] == 2);   // BGGR, GRBG
    const int idx[2][2] = {{0, 1}, {3, 2}};                                  // RGGB position -> black index
    double bl[2][2], den[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int k = idx[i ^ (fy ? 1 : 0)][j ^ (fx ? 1 : 0)];
            bl[i][j] = info.black[k];
            den[i][j] = info.white - info.black[k];
        }
    out = Plane(w, h);
    parallel_for(h, [&](int y) {
        const uint16_t* r = raw + (size_t)y * stride;
        for (int x = 0; x < w; ++x)
            out.at(x, y) = (float)(((double)r[x] - bl[y & 1][x & 1]) / den[y & 1][x & 1]);
    });
}

}  // namespace wr
