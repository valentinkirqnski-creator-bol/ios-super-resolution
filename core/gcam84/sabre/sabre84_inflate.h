// sabre84_inflate.h - a small zlib (RFC 1950) / deflate (RFC 1951) decoder, our own code, used to unpack the ALU blob
// (Resources/gcam84/sabre84_alu.bin) once at load and by the library importer (APK / APKM entries). The same code runs on the phone and in the PC mirror (no libz
// dependency, so the PC tests the app's exact loading path). Canonical-Huffman decoding by code-length counts; every
// read is bounds-checked; the Adler-32 of the output is verified.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sabre84 {

namespace inflate_detail {

struct Bits {
    const uint8_t *in = nullptr;
    size_t n = 0, pos = 0;
    uint32_t buf = 0;
    int cnt = 0;
    bool err = false;
    uint32_t get(int need) {   // need <= 25 bits, LSB first
        while (cnt < need) {
            if (pos >= n) { err = true; return 0; }
            buf |= (uint32_t)in[pos++] << cnt;
            cnt += 8;
        }
        const uint32_t v = buf & ((need == 32) ? 0xffffffffu : ((1u << need) - 1u));
        buf >>= need;
        cnt -= need;
        return v;
    }
};

struct Huff {
    short count[16];
    short symbol[320];
};

// builds the decoding tables from code lengths; false if over-subscribed (an incomplete code is allowed: deflate's
// single-distance-code case; a symbol outside it is then reported by decode)
inline bool build(Huff &h, const short *len, int n) {
    for (int i = 0; i < 16; ++i) h.count[i] = 0;
    for (int s = 0; s < n; ++s) h.count[len[s]]++;
    if (h.count[0] == n) return true;
    int left = 1;
    for (int i = 1; i < 16; ++i) {
        left <<= 1;
        left -= h.count[i];
        if (left < 0) return false;
    }
    short offs[16];
    offs[1] = 0;
    for (int i = 1; i < 15; ++i) offs[i + 1] = (short)(offs[i] + h.count[i]);
    for (int s = 0; s < n; ++s)
        if (len[s] != 0) h.symbol[offs[len[s]]++] = (short)s;
    return true;
}

inline int decode(Bits &b, const Huff &h) {
    int code = 0, first = 0, index = 0;
    for (int l = 1; l < 16; ++l) {
        code |= (int)b.get(1);
        if (b.err) return -1;
        const int count = h.count[l];
        if (code - count < first) return h.symbol[index + (code - first)];
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

inline bool codes(Bits &b, const Huff &lit, const Huff &dist, uint8_t *out, size_t cap, size_t &o) {
    static const short lbase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const short lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const short dbase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
                                    4097, 6145, 8193, 12289, 16385, 24577};
    static const short dext[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    for (;;) {
        int sym = decode(b, lit);
        if (sym < 0) return false;
        if (sym < 256) {
            if (o >= cap) return false;
            out[o++] = (uint8_t)sym;
        } else if (sym == 256) {
            return true;
        } else {
            sym -= 257;
            if (sym >= 29) return false;
            const size_t len = (size_t)lbase[sym] + b.get(lext[sym]);
            const int ds = decode(b, dist);
            if (ds < 0 || ds >= 30) return false;
            const size_t d = (size_t)dbase[ds] + b.get(dext[ds]);
            if (b.err || d > o || o + len > cap) return false;
            for (size_t i = 0; i < len; ++i, ++o) out[o] = out[o - d];
        }
    }
}

}  // namespace inflate_detail

inline uint32_t adler32(const uint8_t *p, size_t n) {
    uint32_t a = 1, b = 0;
    while (n > 0) {
        size_t k = n < 5552 ? n : 5552;
        n -= k;
        while (k--) { a += *p++; b += a; }
        a %= 65521u;
        b %= 65521u;
    }
    return (b << 16) | a;
}

// raw deflate stream (RFC 1951, as in ZIP entries) in[0..in_len) -> out[0..cap); *out_len = bytes written,
// *in_used = input bytes consumed (byte aligned after the last block). False on any error.
inline bool raw_inflate(const uint8_t *in, size_t in_len, uint8_t *out, size_t cap, size_t *out_len,
                        size_t *in_used = nullptr) {
    using namespace inflate_detail;
    if (out_len) *out_len = 0;
    Bits b;
    b.in = in;
    b.n = in_len;
    size_t o = 0;
    int last = 0;
    // the tables live on the heap-free stack of this function: ~1.3 KB each (fine for 512 KB worker stacks)
    Huff lit, dist;
    do {
        last = (int)b.get(1);
        const int type = (int)b.get(2);
        if (b.err) return false;
        if (type == 0) {   // stored
            b.buf = 0;
            b.cnt = 0;
            if (b.pos + 4 > b.n) return false;
            const unsigned len = b.in[b.pos] | (b.in[b.pos + 1] << 8), nlen = b.in[b.pos + 2] | (b.in[b.pos + 3] << 8);
            b.pos += 4;
            if (len != (~nlen & 0xffffu) || b.pos + len > b.n || o + len > cap) return false;
            std::memcpy(out + o, b.in + b.pos, len);
            b.pos += len;
            o += len;
        } else if (type == 1) {   // fixed Huffman
            short len[288];
            int s = 0;
            for (; s < 144; ++s) len[s] = 8;
            for (; s < 256; ++s) len[s] = 9;
            for (; s < 280; ++s) len[s] = 7;
            for (; s < 288; ++s) len[s] = 8;
            build(lit, len, 288);
            for (s = 0; s < 30; ++s) len[s] = 5;
            build(dist, len, 30);
            if (!codes(b, lit, dist, out, cap, o)) return false;
        } else if (type == 2) {   // dynamic Huffman
            static const short order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            const int nlen = (int)b.get(5) + 257, ndist = (int)b.get(5) + 1, ncode = (int)b.get(4) + 4;
            if (b.err || nlen > 286 || ndist > 30) return false;
            short lengths[320];
            for (int i = 0; i < 19; ++i) lengths[order[i]] = i < ncode ? (short)b.get(3) : (short)0;
            if (b.err || !build(lit, lengths, 19)) return false;
            int idx = 0;
            while (idx < nlen + ndist) {
                int sym = decode(b, lit);
                if (sym < 0) return false;
                if (sym < 16) { lengths[idx++] = (short)sym; continue; }
                short v = 0;
                int rep;
                if (sym == 16) {
                    if (idx == 0) return false;
                    v = lengths[idx - 1];
                    rep = 3 + (int)b.get(2);
                } else if (sym == 17) rep = 3 + (int)b.get(3);
                else rep = 11 + (int)b.get(7);
                if (b.err || idx + rep > nlen + ndist) return false;
                while (rep--) lengths[idx++] = v;
            }
            if (lengths[256] == 0) return false;
            if (!build(lit, lengths, nlen) || !build(dist, lengths + nlen, ndist)) return false;
            if (!codes(b, lit, dist, out, cap, o)) return false;
        } else {
            return false;
        }
        if (b.err) return false;
    } while (!last);
    if (out_len) *out_len = o;
    if (in_used) *in_used = b.pos;
    return true;
}

// zlib stream in[0..in_len) -> out[0..cap); *out_len = bytes written. False on any error (bad header, preset
// dictionary, malformed block, output larger than cap, wrong Adler-32).
inline bool zlib_inflate(const uint8_t *in, size_t in_len, uint8_t *out, size_t cap, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (in_len < 6) return false;
    const unsigned cmf = in[0], flg = in[1];
    if ((cmf & 15) != 8 || (cmf >> 4) > 7 || ((cmf << 8) | flg) % 31 != 0 || (flg & 0x20)) return false;
    size_t o = 0, used = 0;
    if (!raw_inflate(in + 2, in_len - 2, out, cap, &o, &used)) return false;
    // Adler-32 (big-endian) after the deflate data, byte aligned
    const size_t at = 2 + used;
    if (at + 4 > in_len) return false;
    const uint32_t want = ((uint32_t)in[at] << 24) | ((uint32_t)in[at + 1] << 16) | ((uint32_t)in[at + 2] << 8) | in[at + 3];
    if (adler32(out, o) != want) return false;
    if (out_len) *out_len = o;
    return true;
}

}  // namespace sabre84
