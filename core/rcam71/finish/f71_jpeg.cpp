// See gjpeg.h. Written from the JPEG standard (ITU T.81) and the published behaviour of the IJG reference
// encoder family (fixed-point colour conversion, h2v2 box downsampling with alternating bias, LL&M integer DCT,
// round-half-up quantisation, edge replication and DC-copy dummy blocks).
#include "f71_jpeg.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace f71j {

// ---- addresses of libjpeg's constant tables inside libgcastartup.so 7.1.015 (file offsets == vaddrs in .rodata)
static const long kStdLumQuant = 0x873398;     // 64 x uint32, natural order
static const long kStdChromQuant = 0x873498;   // 64 x uint32
static const long kHuffBase = 0x873598;        // bits/vals: DC lum, DC chrom, AC lum, AC chrom (contiguous)
static const long kNaturalOrder = 0x873d68;    // 64 (+16) x int32

bool load_jpeg_tables(const std::string& lib_path, JpegTables& t, std::string& err) {
    FILE* f = std::fopen(lib_path.c_str(), "rb");
    if (!f) { err = "cannot open " + lib_path; return false; }
    auto rd = [&](long off, void* dst, size_t n) {
        return std::fseek(f, off, SEEK_SET) == 0 && std::fread(dst, 1, n, f) == n;
    };
    bool ok = rd(kStdLumQuant, t.base_q[0], 256) && rd(kStdChromQuant, t.base_q[1], 256) &&
              rd(kNaturalOrder, t.natural, 256);
    long off = kHuffBase;
    const int nvals[4] = {12, 12, 162, 162};   // DC lum, DC chrom, AC lum, AC chrom
    const int order[4] = {0, 1, 2, 3};
    for (int k : order) {
        ok = ok && rd(off, t.bits[k], 17);
        off += 17;
        int n = 0;
        for (int i = 1; i <= 16; ++i) n += t.bits[k][i];
        if (n != nvals[k]) ok = false;
        t.vals[k].resize(n);
        ok = ok && rd(off, t.vals[k].data(), n);
        off += n;
    }
    std::fclose(f);
    if (!ok) err = "table read / sanity check failed";
    return ok;
}

namespace {

struct BitWriter {
    std::vector<uint8_t>& out;
    uint32_t acc = 0;
    int n = 0;
    explicit BitWriter(std::vector<uint8_t>& o) : out(o) {}
    void put(uint32_t code, int len) {
        for (int i = len - 1; i >= 0; --i) {
            acc = (acc << 1) | ((code >> i) & 1u);
            if (++n == 8) {
                out.push_back((uint8_t)acc);
                if ((uint8_t)acc == 0xFF) out.push_back(0x00);
                acc = 0;
                n = 0;
            }
        }
    }
    void flush() {   // pad the final byte with 1-bits
        while (n) put(1, 1);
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

// 8x8 forward DCT, integer, scaled by 8 (two passes, 13-bit constants, 2 extra bits after pass 1).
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

std::vector<uint8_t> encode_jpeg(const JpegTables& t, const uint8_t* rgb, int w, int h, int quality) {
    // ---- quality-scaled tables (natural order)
    const int scale = quality < 50 ? 5000 / quality : 200 - quality * 2;
    int q[2][64];
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < 64; ++i) q[k][i] = std::min(255, std::max(1, (int)((t.base_q[k][i] * scale + 50) / 100)));

    // ---- colour conversion (16-bit fixed point) into planes padded to multiples of 16 (edge replication)
    const int W16 = (w + 15) / 16 * 16, H16 = (h + 15) / 16 * 16;
    std::vector<uint8_t> Y((size_t)W16 * H16), Cb((size_t)W16 * H16), Cr((size_t)W16 * H16);
    const int ONE_HALF = 1 << 15, OFF = 128 << 16;
    for (int y = 0; y < H16; ++y) {
        const uint8_t* row = rgb + (size_t)std::min(y, h - 1) * w * 3;
        for (int x = 0; x < W16; ++x) {
            const uint8_t* px = row + std::min(x, w - 1) * 3;
            const int r = px[0], g = px[1], b = px[2];
            const size_t o = (size_t)y * W16 + x;
            Y[o] = (uint8_t)((19595 * r + 38470 * g + 7471 * b + ONE_HALF) >> 16);
            Cb[o] = (uint8_t)((-11059 * r - 21709 * g + 32768 * b + OFF + ONE_HALF - 1) >> 16);
            Cr[o] = (uint8_t)((32768 * r - 27439 * g - 5329 * b + OFF + ONE_HALF - 1) >> 16);
        }
    }
    // ---- 2x2 box downsampling with the alternating rounding bias (1, 2, 1, 2, ...) per output row
    const int CW = W16 / 2, CH = H16 / 2;
    std::vector<uint8_t> cb2((size_t)CW * CH), cr2((size_t)CW * CH);
    for (int y = 0; y < CH; ++y) {
        int bias = 1;
        for (int x = 0; x < CW; ++x) {
            const size_t a = (size_t)(2 * y) * W16 + 2 * x, b = a + W16;
            cb2[(size_t)y * CW + x] = (uint8_t)((Cb[a] + Cb[a + 1] + Cb[b] + Cb[b + 1] + bias) >> 2);
            cr2[(size_t)y * CW + x] = (uint8_t)((Cr[a] + Cr[a + 1] + Cr[b] + Cr[b + 1] + bias) >> 2);
            bias ^= 3;
        }
    }

    // ---- headers
    std::vector<uint8_t> out;
    out.reserve((size_t)w * h / 2);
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

    // ---- entropy-coded data
    const Huff hdc[2] = {derive(t.bits[0], t.vals[0]), derive(t.bits[1], t.vals[1])};
    const Huff hac[2] = {derive(t.bits[2], t.vals[2]), derive(t.bits[3], t.vals[3])};
    BitWriter bw(out);
    int last_dc[3] = {0, 0, 0};
    const int yb_w = (w + 7) / 8, yb_h = (h + 7) / 8;                       // real luma blocks
    const int cw_real = (w + 1) / 2, ch_real = (h + 1) / 2;
    const int cb_w = (cw_real + 7) / 8, cb_h = (ch_real + 7) / 8;           // real chroma blocks
    int prev_q_dc[3] = {0, 0, 0};                                           // last quantised DC (for dummy blocks)

    auto nbits = [](int v) { int n = 0; v = v < 0 ? -v : v; while (v) { ++n; v >>= 1; } return n; };
    auto code_block = [&](const int* coef, int comp) {
        const Huff& dc = hdc[comp ? 1 : 0];
        const Huff& ac = hac[comp ? 1 : 0];
        int diff = coef[0] - last_dc[comp];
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
    auto block = [&](const uint8_t* plane, int pw, int bx, int by, int real_w, int real_h, int comp, int qi) {
        int c[64];
        if (bx >= real_w || by >= real_h) {        // dummy block: zero AC, DC copied from the previous block
            std::memset(c, 0, sizeof c);
            c[0] = prev_q_dc[comp];
        } else {
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x) c[y * 8 + x] = (int)plane[(size_t)(by * 8 + y) * pw + bx * 8 + x] - 128;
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
    for (int my = 0; my < H16 / 16; ++my)
        for (int mx = 0; mx < W16 / 16; ++mx) {
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 2; ++i) block(Y.data(), W16, mx * 2 + i, my * 2 + j, yb_w, yb_h, 0, 0);
            block(cb2.data(), CW, mx, my, cb_w, cb_h, 1, 1);
            block(cr2.data(), CW, mx, my, cb_w, cb_h, 2, 1);
        }
    bw.flush();
    out.insert(out.end(), {0xFF, 0xD9});
    return out;
}

}  // namespace f71j
