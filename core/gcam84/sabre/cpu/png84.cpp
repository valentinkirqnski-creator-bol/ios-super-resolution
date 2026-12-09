// COPIED from C:/Users/valen/gcam84_repro/sabre/src/png.cpp (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// png.cpp - see png.h
#include "png84.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sabre84 {

namespace {
struct BitWriter {
    std::vector<uint8_t> out;
    uint64_t acc = 0;
    int n = 0;
    void put(uint32_t bits, int len) {   // LSB-first
        acc |= (uint64_t)bits << n;
        n += len;
        while (n >= 8) { out.push_back((uint8_t)acc); acc >>= 8; n -= 8; }
    }
    void put_rev(uint32_t code, int len) {   // Huffman code, MSB first
        uint32_t r = 0;
        for (int i = 0; i < len; ++i) r |= ((code >> i) & 1u) << (len - 1 - i);
        put(r, len);
    }
    void flush() { if (n > 0) { out.push_back((uint8_t)acc); acc = 0; n = 0; } }
};
const int kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const int kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const int kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const int kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

void put_lit(BitWriter &bw, int sym) {   // fixed Huffman literal / length symbol
    if (sym < 144) bw.put_rev(0x30 + sym, 8);
    else if (sym < 256) bw.put_rev(0x190 + (sym - 144), 9);
    else if (sym < 280) bw.put_rev(sym - 256, 7);
    else bw.put_rev(0xc0 + (sym - 280), 8);
}
void put_match(BitWriter &bw, int len, int dist) {
    int li = 28;
    while (kLenBase[li] > len) --li;
    put_lit(bw, 257 + li);
    if (kLenExtra[li]) bw.put(len - kLenBase[li], kLenExtra[li]);
    int di = 29;
    while (kDistBase[di] > dist) --di;
    bw.put_rev(di, 5);
    if (kDistExtra[di]) bw.put(dist - kDistBase[di], kDistExtra[di]);
}
uint32_t crc_table[256];
bool crc_init = [] {
    for (uint32_t n = 0; n < 256; ++n) {
        uint32_t c = n;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
        crc_table[n] = c;
    }
    return true;
}();
uint32_t crc32(const uint8_t *p, size_t n, uint32_t c = 0) {
    c ^= 0xffffffffu;
    for (size_t i = 0; i < n; ++i) c = crc_table[(c ^ p[i]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}
}  // namespace

std::vector<uint8_t> zlib_compress(const uint8_t *d, size_t n) {
    BitWriter bw;
    bw.out.reserve(n / 4 + 64);
    bw.out.push_back(0x78);
    bw.out.push_back(0x01);
    bw.put(1, 1);   // BFINAL
    bw.put(1, 2);   // fixed Huffman
    const int HB = 15, HS = 1 << HB, WIN = 32768, MAXCHAIN = 24;
    std::vector<int> head(HS, -1), prev(WIN, -1);
    auto hash = [&](size_t i) { return (int)((((uint32_t)d[i] << 16) ^ ((uint32_t)d[i + 1] << 8) ^ d[i + 2]) * 2654435761u >> (32 - HB)); };
    auto insert = [&](size_t i) {
        if (i + 2 >= n) return;
        const int h = hash(i);
        prev[i & (WIN - 1)] = head[h];
        head[h] = (int)i;
    };
    size_t i = 0;
    while (i < n) {
        int best = 0, bdist = 0;
        if (i + 2 < n) {
            int c = head[hash(i)], chain = 0;
            const size_t maxlen = std::min<size_t>(258, n - i);
            while (c >= 0 && (int)(i - c) <= WIN - 1 && chain++ < MAXCHAIN) {
                if (d[c + best] == d[i + best]) {
                    size_t l = 0;
                    while (l < maxlen && d[c + l] == d[i + l]) ++l;
                    if ((int)l > best) { best = (int)l; bdist = (int)(i - c); if (l == maxlen) break; }
                }
                c = prev[c & (WIN - 1)];
            }
        }
        if (best >= 3) {
            put_match(bw, best, bdist);
            for (int k = 0; k < best; ++k) insert(i + k);
            i += best;
        } else {
            put_lit(bw, d[i]);
            insert(i);
            ++i;
        }
    }
    put_lit(bw, 256);
    bw.flush();
    uint32_t a = 1, b = 0;
    for (size_t k = 0; k < n; ++k) { a = (a + d[k]) % 65521; b = (b + a) % 65521; }
    const uint32_t ad = (b << 16) | a;
    for (int s = 24; s >= 0; s -= 8) bw.out.push_back((uint8_t)(ad >> s));
    return bw.out;
}

bool write_png(const std::string &path, const uint8_t *px, int w, int h, int ch) {
    const size_t rb = (size_t)w * ch;
    std::vector<uint8_t> raw((rb + 1) * h);
    std::vector<uint8_t> cand[3] = {std::vector<uint8_t>(rb), std::vector<uint8_t>(rb), std::vector<uint8_t>(rb)};
    for (int y = 0; y < h; ++y) {
        const uint8_t *r = px + (size_t)y * rb, *u = y ? r - rb : nullptr;
        long cost[3] = {0, 0, 0};
        for (size_t x = 0; x < rb; ++x) {
            const uint8_t a = x >= (size_t)ch ? r[x - ch] : 0, b = u ? u[x] : 0;
            cand[0][x] = r[x];
            cand[1][x] = (uint8_t)(r[x] - a);
            cand[2][x] = (uint8_t)(r[x] - b);
            for (int f = 0; f < 3; ++f) cost[f] += std::abs((int)(int8_t)cand[f][x]);
        }
        int f = 0;
        for (int k = 1; k < 3; ++k) if (cost[k] < cost[f]) f = k;
        raw[(rb + 1) * y] = (uint8_t)f;
        std::memcpy(&raw[(rb + 1) * y + 1], cand[f].data(), rb);
    }
    std::vector<uint8_t> z = zlib_compress(raw.data(), raw.size());
    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    auto be32 = [](uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = (uint8_t)v; };
    auto chunk = [&](const char *type, const uint8_t *data, size_t len) {
        uint8_t hdr[8];
        be32(hdr, (uint32_t)len);
        std::memcpy(hdr + 4, type, 4);
        std::fwrite(hdr, 1, 8, fp);
        if (len) std::fwrite(data, 1, len, fp);
        uint32_t c = crc32((const uint8_t *)type, 4);
        c = crc32(data, len, c);
        uint8_t cb[4];
        be32(cb, c);
        std::fwrite(cb, 1, 4, fp);
    };
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::fwrite(sig, 1, 8, fp);
    uint8_t ihdr[13];
    be32(ihdr, (uint32_t)w);
    be32(ihdr + 4, (uint32_t)h);
    ihdr[8] = 8; ihdr[9] = ch == 3 ? 2 : 0; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    chunk("IHDR", ihdr, 13);
    chunk("IDAT", z.data(), z.size());
    chunk("IEND", nullptr, 0);
    return std::fclose(fp) == 0;
}

}  // namespace sabre84
