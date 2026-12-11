// See f84_jpeg.h. Clean-room baseline JPEG encoder; RCam-specific behaviour (quality curve, base tables) was
// established by tracing the shipped encoder under emulation and comparing output bytes.
#include "f84_jpeg.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f84 {

namespace {
// ---- addresses in libgcastartup.so 8.4.167 (.rodata: file offset == vaddr)
const uint64_t kQualityKnots = 0xda94a4;   // 3 x {float quality, float effective quality}
const int kNumKnots = 3;                    // count passed by the encoder setup code (immediate)
const uint64_t kBaseLumaQ = 0xda94bc;       // 64 x uint32, natural order
const uint64_t kBaseChromaQ = 0xda95bc;     // 64 x uint32
const uint64_t kHuffBase = 0xdb4fd0;        // libjpeg std Huffman bits/vals: DC lum, DC chrom, AC lum, AC chrom
const uint64_t kNaturalOrder = 0xdb57a8;    // libjpeg jpeg_natural_order, 64 x int32

struct BitWriter {
    std::vector<uint8_t>& out;
    uint64_t acc = 0;
    int n = 0;
    explicit BitWriter(std::vector<uint8_t>& o) : out(o) {}
    inline void put(uint32_t code, int len) {
        acc = (acc << len) | (code & ((len == 32) ? 0xffffffffu : ((1u << len) - 1)));
        n += len;
        while (n >= 8) {
            const uint8_t b = (uint8_t)(acc >> (n - 8));
            out.push_back(b);
            if (b == 0xFF) out.push_back(0x00);
            n -= 8;
        }
    }
    void flush() {                                   // pad the final byte with 1-bits
        if (n) put((1u << (8 - n)) - 1, 8 - n);
    }
};

struct Huff {
    uint32_t code[256];
    int len[256];
};

Huff derive(const uint8_t bits[17], const std::vector<uint8_t>& vals) {
    Huff h;
    std::memset(h.len, 0, sizeof h.len);
    std::memset(h.code, 0, sizeof h.code);
    uint32_t c = 0;
    size_t k = 0;
    for (int l = 1; l <= 16; ++l) {
        for (int i = 0; i < bits[l]; ++i) {
            h.code[vals[k]] = c;
            h.len[vals[k]] = l;
            ++k;
            ++c;
        }
        c <<= 1;
    }
    return h;
}

void be16(std::vector<uint8_t>& o, int v) {
    o.push_back((uint8_t)(v >> 8));
    o.push_back((uint8_t)v);
}

// 8x8 forward DCT, integer "islow" (13-bit constants, 2 extra bits after the row pass); output scaled by 8.
void fdct8x8(int* d) {
    const int CB = 13, P1 = 2;
    auto ds = [](long long x, int n) { return (int)((x + (1LL << (n - 1))) >> n); };
    const long long c0298 = 2446, c0390 = 3196, c0541 = 4433, c0765 = 6270, c0899 = 7373, c1175 = 9633,
                    c1501 = 12299, c1847 = 15137, c1961 = 16069, c2053 = 16819, c2562 = 20995, c3072 = 25172;
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < 8; ++r) {
            int* p = d + (pass == 0 ? r * 8 : r);
            const int s = pass == 0 ? 1 : 8;
            long long a0 = p[0 * s] + p[7 * s], a7 = p[0 * s] - p[7 * s];
            long long a1 = p[1 * s] + p[6 * s], a6 = p[1 * s] - p[6 * s];
            long long a2 = p[2 * s] + p[5 * s], a5 = p[2 * s] - p[5 * s];
            long long a3 = p[3 * s] + p[4 * s], a4 = p[3 * s] - p[4 * s];
            long long e0 = a0 + a3, e3 = a0 - a3, e1 = a1 + a2, e2 = a1 - a2;
            const int sh = pass == 0 ? CB - P1 : CB + P1;
            if (pass == 0) {
                p[0 * s] = (int)((e0 + e1) << P1);
                p[4 * s] = (int)((e0 - e1) << P1);
            } else {
                p[0 * s] = ds(e0 + e1, P1);
                p[4 * s] = ds(e0 - e1, P1);
            }
            long long z = (e2 + e3) * c0541;
            p[2 * s] = ds(z + e3 * c0765, sh);
            p[6 * s] = ds(z - e2 * c1847, sh);
            long long z1 = a4 + a7, z2 = a5 + a6, z3 = a4 + a6, z4 = a5 + a7;
            long long z5 = (z3 + z4) * c1175;
            long long t4 = a4 * c0298, t5 = a5 * c2053, t6 = a6 * c3072, t7 = a7 * c1501;
            z1 *= -c0899;
            z2 *= -c2562;
            z3 = z3 * -c1961 + z5;
            z4 = z4 * -c0390 + z5;
            p[7 * s] = ds(t4 + z1 + z3, sh);
            p[5 * s] = ds(t5 + z2 + z4, sh);
            p[3 * s] = ds(t6 + z2 + z3, sh);
            p[1 * s] = ds(t7 + z1 + z4, sh);
        }
    }
}

struct Recip {
    uint32_t recip, corr;
    int shift;
};

int quality_scaling(int q) {           // libjpeg percentage scaling
    q = std::max(1, std::min(100, q));
    return q < 50 ? 5000 / q : 200 - q * 2;
}
}  // namespace

bool jpeg_load_tables(const Lib& lib, JpegTables& t, std::string& err) {
    bool ok = lib.read(kBaseLumaQ, t.base_q[0], 256) && lib.read(kBaseChromaQ, t.base_q[1], 256) &&
              lib.read(kNaturalOrder, t.natural, 256);
    // quality curve: a std::map<float, float> built from the knot pairs (sorted, first of equal keys kept)
    t.n_knots = 0;
    for (int i = 0; i < kNumKnots; ++i) {
        float kv[2];
        ok = ok && lib.read(kQualityKnots + 8 * i, kv, 8);
        bool dup = false;
        for (int j = 0; j < t.n_knots; ++j) dup |= t.knot_q[j] == kv[0];
        if (dup) continue;
        int p = t.n_knots++;
        while (p > 0 && t.knot_q[p - 1] > kv[0]) {
            t.knot_q[p] = t.knot_q[p - 1];
            t.knot_v[p] = t.knot_v[p - 1];
            --p;
        }
        t.knot_q[p] = kv[0];
        t.knot_v[p] = kv[1];
    }
    uint64_t off = kHuffBase;
    const int nvals[4] = {12, 12, 162, 162};
    for (int k = 0; k < 4; ++k) {
        ok = ok && lib.read(off, t.bits[k], 17);
        off += 17;
        int n = 0;
        for (int i = 1; i <= 16; ++i) n += t.bits[k][i];
        if (n != nvals[k]) ok = false;
        t.vals[k].resize(n);
        ok = ok && lib.read(off, t.vals[k].data(), n);
        off += n;
    }
    for (int i = 0; i < 64 && ok; ++i) ok = t.natural[i] >= 0 && t.natural[i] < 64;
    for (int k = 0; k < 2 && ok; ++k)
        for (int i = 0; i < 64; ++i) ok = ok && t.base_q[k][i] >= 1 && t.base_q[k][i] <= 255;
    ok = ok && t.n_knots >= 1;
    if (!ok) err = "JPEG table read / sanity check failed";
    return ok;
}

int jpeg_effective_quality(const JpegTables& t, int quality) {
    // upper_bound in the knot map, then linear interpolation in float; past the ends: the end values
    const float q = (float)quality;
    int ub = 0;
    while (ub < t.n_knots && !(t.knot_q[ub] > q)) ++ub;
    float v;
    if (ub == t.n_knots) v = t.knot_v[t.n_knots - 1];
    else if (ub == 0) v = t.knot_v[0];
    else {
        const float k1 = t.knot_q[ub - 1], v1 = t.knot_v[ub - 1], k3 = t.knot_q[ub], v3 = t.knot_v[ub];
        const float f = (q - k1) / (k3 - k1);
        const float a = v1 * (1.0f - f);
        const float b = v3 * f;
        v = b + a;
    }
    return (int)std::round(v);        // fcvtas: round half away from zero (to int64)
}

void encode_jpeg_tables(const JpegTables& t, const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out) {
    const int scale = quality_scaling(jpeg_effective_quality(t, quality));
    int q[2][64];
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < 64; ++i) {
            long long v = ((long long)t.base_q[k][i] * scale + 50) / 100;
            q[k][i] = (int)std::min(255LL, std::max(1LL, v));
        }

    // quantisation by 16-bit reciprocal multiplication (divisor = 8*q, the DCT output being scaled by 8):
    // r = 16 + floor(log2 d), recip = 2^r / d with the remainder-dependent rounding correction; this is not
    // always equal to a rounded division, and the shipped encoder uses this form
    Recip rc[2][64];
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < 64; ++i) {
            const uint32_t dv = (uint32_t)q[k][i] << 3;
            int b = 0;
            while ((dv >> (b + 1)) != 0) ++b;
            int r = 16 + b;
            uint32_t fq = (uint32_t)((1ull << r) / dv);
            const uint32_t fr = (uint32_t)((1ull << r) % dv);
            uint32_t cc = dv / 2;
            if (fr == 0) { fq >>= 1; --r; }
            else if (fr <= dv / 2) ++cc;
            else ++fq;
            rc[k][i] = Recip{fq, cc, r};
        }

    out.clear();
    out.reserve((size_t)w * h / 3 + 1024);
    out.insert(out.end(), {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0, 1, 2, 0, 0, 1, 0, 1, 0, 0});
    for (int k = 0; k < 2; ++k) {
        out.insert(out.end(), {0xFF, 0xDB});
        be16(out, 67);
        out.push_back((uint8_t)k);
        for (int i = 0; i < 64; ++i) out.push_back((uint8_t)q[k][t.natural[i]]);
    }
    out.insert(out.end(), {0xFF, 0xC0});
    be16(out, 17);
    out.push_back(8);
    be16(out, h);
    be16(out, w);
    out.insert(out.end(), {3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1});
    const int dht_order[4][2] = {{0, 0x00}, {2, 0x10}, {1, 0x01}, {3, 0x11}};   // DC0, AC0, DC1, AC1
    for (auto& d : dht_order) {
        const int k = d[0];
        out.insert(out.end(), {0xFF, 0xC4});
        be16(out, 2 + 1 + 16 + (int)t.vals[k].size());
        out.push_back((uint8_t)d[1]);
        for (int i = 1; i <= 16; ++i) out.push_back(t.bits[k][i]);
        out.insert(out.end(), t.vals[k].begin(), t.vals[k].end());
    }
    out.insert(out.end(), {0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0});

    const Huff hdc[2] = {derive(t.bits[0], t.vals[0]), derive(t.bits[1], t.vals[1])};
    const Huff hac[2] = {derive(t.bits[2], t.vals[2]), derive(t.bits[3], t.vals[3])};
    BitWriter bw(out);
    int last_dc[3] = {0, 0, 0};
    int prev_q_dc[3] = {0, 0, 0};
    const int W16 = (w + 15) / 16 * 16, H16 = (h + 15) / 16 * 16;
    const int yb_w = (w + 7) / 8, yb_h = (h + 7) / 8;                        // real luma blocks
    const int CW = W16 / 2;
    const int cw_real = (w + 1) / 2, ch_real = (h + 1) / 2;
    const int cb_w = (cw_real + 7) / 8, cb_h = (ch_real + 7) / 8;            // real chroma blocks

    auto nbits = [](int v) { int n = 0; v = v < 0 ? -v : v; while (v) { ++n; v >>= 1; } return n; };
    auto code_block = [&](const int* coef, int comp) {
        const Huff& dc = hdc[comp ? 1 : 0];
        const Huff& ac = hac[comp ? 1 : 0];
        const int diff = coef[0] - last_dc[comp];
        last_dc[comp] = coef[0];
        int nb = nbits(diff);
        bw.put(dc.code[nb], dc.len[nb]);
        if (nb) bw.put((uint32_t)(diff < 0 ? diff - 1 : diff) & ((1u << nb) - 1), nb);
        int run = 0;
        for (int k = 1; k < 64; ++k) {
            const int v = coef[t.natural[k]];
            if (v == 0) { ++run; continue; }
            while (run > 15) { bw.put(ac.code[0xF0], ac.len[0xF0]); run -= 16; }
            nb = nbits(v);
            const int sym = (run << 4) | nb;
            bw.put(ac.code[sym], ac.len[sym]);
            bw.put((uint32_t)(v < 0 ? v - 1 : v) & ((1u << nb) - 1), nb);
            run = 0;
        }
        if (run) bw.put(ac.code[0], ac.len[0]);
    };
    // plane: strip of one MCU row; by = block row within the strip; gby = global block row (for the dummy test)
    auto block = [&](const uint8_t* plane, int pw, int bx, int by, int gby, int real_w, int real_h, int comp, int qi) {
        int c[64];
        if (bx >= real_w || gby >= real_h) {          // dummy block: zero AC, DC copied from the previous block
            std::memset(c, 0, sizeof c);
            c[0] = prev_q_dc[comp];
        } else {
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x) c[y * 8 + x] = (int)plane[(size_t)(by * 8 + y) * pw + bx * 8 + x] - 128;
            fdct8x8(c);
            for (int i = 0; i < 64; ++i) {
                const Recip& R = rc[qi][i];
                int v = c[i];
                const bool neg = v < 0;
                if (neg) v = -v;
                v = (int)(((uint32_t)(v + R.corr) * R.recip) >> R.shift);
                c[i] = neg ? -v : v;
            }
        }
        prev_q_dc[comp] = c[0];
        code_block(c, comp);
    };

    // one MCU row (16 image rows) at a time: colour conversion (16-bit fixed point), edge replication to the
    // MCU grid, 2x2 chroma box with the alternating bias (1, 2, 1, 2, ... per output column)
    std::vector<uint8_t> Y((size_t)W16 * 16), Cb((size_t)W16 * 16), Cr((size_t)W16 * 16);
    std::vector<uint8_t> cb2((size_t)CW * 8), cr2((size_t)CW * 8);
    const int ONE_HALF = 1 << 15, OFF = 128 << 16;
    for (int my = 0; my < H16 / 16; ++my) {
        for (int r = 0; r < 16; ++r) {
            const int y = std::min(my * 16 + r, h - 1);
            const uint8_t* row = rgb + (size_t)y * w * 3;
            uint8_t* yo = &Y[(size_t)r * W16];
            uint8_t* bo = &Cb[(size_t)r * W16];
            uint8_t* ro = &Cr[(size_t)r * W16];
            for (int x = 0; x < W16; ++x) {
                const uint8_t* px = row + std::min(x, w - 1) * 3;
                const int R = px[0], G = px[1], B = px[2];
                yo[x] = (uint8_t)((19595 * R + 38470 * G + 7471 * B + ONE_HALF) >> 16);
                bo[x] = (uint8_t)((-11059 * R - 21709 * G + 32768 * B + OFF + ONE_HALF - 1) >> 16);
                ro[x] = (uint8_t)((32768 * R - 27439 * G - 5329 * B + OFF + ONE_HALF - 1) >> 16);
            }
        }
        for (int y = 0; y < 8; ++y) {
            if (my * 8 + y >= ch_real) {
                // below the image: the DOWNSAMPLED chroma's last real row is repeated (not the image's last row)
                const int src = ch_real - 1 - my * 8;
                std::memcpy(&cb2[(size_t)y * CW], &cb2[(size_t)src * CW], CW);
                std::memcpy(&cr2[(size_t)y * CW], &cr2[(size_t)src * CW], CW);
                continue;
            }
            int bias = 1;
            for (int x = 0; x < CW; ++x) {
                const size_t a = (size_t)(2 * y) * W16 + 2 * x, b = a + W16;
                cb2[(size_t)y * CW + x] = (uint8_t)((Cb[a] + Cb[a + 1] + Cb[b] + Cb[b + 1] + bias) >> 2);
                cr2[(size_t)y * CW + x] = (uint8_t)((Cr[a] + Cr[a + 1] + Cr[b] + Cr[b + 1] + bias) >> 2);
                bias ^= 3;
            }
        }
        for (int mx = 0; mx < W16 / 16; ++mx) {
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 2; ++i) block(Y.data(), W16, mx * 2 + i, j, my * 2 + j, yb_w, yb_h, 0, 0);
            block(cb2.data(), CW, mx, 0, my, cb_w, cb_h, 1, 1);
            block(cr2.data(), CW, mx, 0, my, cb_w, cb_h, 2, 1);
        }
    }
    bw.flush();
    out.insert(out.end(), {0xFF, 0xD9});
}

bool encode_jpeg(const Lib& lib, const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out,
                 std::string& err) {
    if (!rgb || w <= 0 || h <= 0 || w > 65535 || h > 65535) { err = "bad image size"; return false; }
    JpegTables t;
    if (!jpeg_load_tables(lib, t, err)) return false;
    encode_jpeg_tables(t, rgb, w, h, quality, out);
    return true;
}

}  // namespace f84
