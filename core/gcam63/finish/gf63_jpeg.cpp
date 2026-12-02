// See gf63_jpeg.h. Written from the JPEG standard (ITU T.81) and the published IJG encoder behaviour, as our
// reference gjpeg.cpp; tables come from the library (gf63_lib).
#include "gf63_jpeg.h"

#include <algorithm>
#include <cstring>

namespace {

struct BitWriter {
    std::vector<uint8_t>& out;
    uint32_t acc = 0;
    int n = 0;
    explicit BitWriter(std::vector<uint8_t>& o) : out(o) {}
    void put(uint32_t code, int len) {   // len <= 16; acc keeps < 8 pending bits between calls
        if (len <= 0) return;
        acc = (acc << len) | (code & ((1u << len) - 1u));
        n += len;
        while (n >= 8) {
            const uint8_t b = (uint8_t)(acc >> (n - 8));
            out.push_back(b);
            if (b == 0xFF) out.push_back(0x00);
            n -= 8;
        }
        acc &= (1u << n) - 1u;
    }
    void flush() { if (n) put((1u << (8 - n)) - 1u, 8 - n); }   // pad the last byte with 1-bits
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

}  // namespace

void gf63_jpeg_encode(const Gf63LibConsts& K, const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out) {
    const int scale = quality < 50 ? 5000 / quality : 200 - quality * 2;
    int q[2][64];
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < 64; ++i) q[k][i] = std::min(255, std::max(1, (int)((K.jpeg_q[k][i] * scale + 50) / 100)));
    const int* natural = K.jpeg_natural;

    // ---- headers
    out.clear();
    out.reserve((size_t)w * h / 4 + 4096);
    out.insert(out.end(), {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0, 1, 2, 0, 0, 1, 0, 1, 0, 0});
    for (int k = 0; k < 2; ++k) {
        out.insert(out.end(), {0xFF, 0xDB});
        be16(out, 67);
        out.push_back((uint8_t)k);
        for (int i = 0; i < 64; ++i) out.push_back((uint8_t)q[k][natural[i]]);
    }
    out.insert(out.end(), {0xFF, 0xC0});
    be16(out, 17);
    out.push_back(8);
    be16(out, h);
    be16(out, w);
    out.insert(out.end(), {3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1});
    const int dht_order[4][2] = {{0, 0x00}, {2, 0x10}, {1, 0x01}, {3, 0x11}};
    for (auto& d : dht_order) {
        const int k = d[0];
        out.insert(out.end(), {0xFF, 0xC4});
        be16(out, 2 + 1 + 16 + (int)K.jpeg_vals[k].size());
        out.push_back((uint8_t)d[1]);
        for (int i = 1; i <= 16; ++i) out.push_back(K.jpeg_bits[k][i]);
        out.insert(out.end(), K.jpeg_vals[k].begin(), K.jpeg_vals[k].end());
    }
    out.insert(out.end(), {0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0});

    // ---- entropy-coded data, one 16-row MCU strip at a time
    const Huff hdc[2] = {derive(K.jpeg_bits[0], K.jpeg_vals[0]), derive(K.jpeg_bits[1], K.jpeg_vals[1])};
    const Huff hac[2] = {derive(K.jpeg_bits[2], K.jpeg_vals[2]), derive(K.jpeg_bits[3], K.jpeg_vals[3])};
    BitWriter bw(out);
    int last_dc[3] = {0, 0, 0};
    const int W16 = (w + 15) / 16 * 16, H16 = (h + 15) / 16 * 16;
    const int yb_w = (w + 7) / 8, yb_h = (h + 7) / 8;
    const int cw_real = (w + 1) / 2, ch_real = (h + 1) / 2;
    const int cb_w = (cw_real + 7) / 8, cb_h = (ch_real + 7) / 8;
    const int CW = W16 / 2;
    int prev_q_dc[3] = {0, 0, 0};
    std::vector<uint8_t> Y((size_t)W16 * 16), Cb((size_t)W16 * 16), Cr((size_t)W16 * 16), cb2((size_t)CW * 8),
        cr2((size_t)CW * 8);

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
            const int v = coef[natural[k]];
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
    // plane rows are strip-local: block row by (global) -> strip row (by - by0) * 8
    auto block = [&](const uint8_t* plane, int pw, int bx, int by, int by0, int real_w, int real_h, int comp, int qi) {
        int c[64];
        if (bx >= real_w || by >= real_h) {
            std::memset(c, 0, sizeof c);
            c[0] = prev_q_dc[comp];
        } else {
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x)
                    c[y * 8 + x] = (int)plane[(size_t)((by - by0) * 8 + y) * pw + bx * 8 + x] - 128;
            fdct8x8(c);
            for (int i = 0; i < 64; ++i) {
                const int qv = q[qi][i] << 3;
                int v = c[i];
                const bool neg = v < 0;
                if (neg) v = -v;
                v += qv >> 1;
                v = v >= qv ? v / qv : 0;
                c[i] = neg ? -v : v;
            }
        }
        prev_q_dc[comp] = c[0];
        code_block(c, comp);
    };
    const int ONE_HALF = 1 << 15, OFF = 128 << 16;
    for (int my = 0; my < H16 / 16; ++my) {
        for (int yy = 0; yy < 16; ++yy) {
            const int y = my * 16 + yy;
            const uint8_t* row = rgb + (size_t)std::min(y, h - 1) * w * 3;
            for (int x = 0; x < W16; ++x) {
                const uint8_t* px = row + std::min(x, w - 1) * 3;
                const int r = px[0], g = px[1], b = px[2];
                const size_t o = (size_t)yy * W16 + x;
                Y[o] = (uint8_t)((19595 * r + 38470 * g + 7471 * b + ONE_HALF) >> 16);
                Cb[o] = (uint8_t)((-11059 * r - 21709 * g + 32768 * b + OFF + ONE_HALF - 1) >> 16);
                Cr[o] = (uint8_t)((32768 * r - 27439 * g - 5329 * b + OFF + ONE_HALF - 1) >> 16);
            }
        }
        for (int yy = 0; yy < 8; ++yy) {
            int bias = 1;
            for (int x = 0; x < CW; ++x) {
                const size_t a = (size_t)(2 * yy) * W16 + 2 * x, b = a + W16;
                cb2[(size_t)yy * CW + x] = (uint8_t)((Cb[a] + Cb[a + 1] + Cb[b] + Cb[b + 1] + bias) >> 2);
                cr2[(size_t)yy * CW + x] = (uint8_t)((Cr[a] + Cr[a + 1] + Cr[b] + Cr[b + 1] + bias) >> 2);
                bias ^= 3;
            }
        }
        for (int mx = 0; mx < W16 / 16; ++mx) {
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 2; ++i) block(Y.data(), W16, mx * 2 + i, my * 2 + j, my * 2, yb_w, yb_h, 0, 0);
            block(cb2.data(), CW, mx, my, my, cb_w, cb_h, 1, 1);
            block(cr2.data(), CW, mx, my, my, cb_w, cb_h, 2, 1);
        }
    }
    bw.flush();
    out.insert(out.end(), {0xFF, 0xD9});
}
