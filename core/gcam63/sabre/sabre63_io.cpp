// sabre63_io.cpp - see sabre63_io.h
#include "sabre63_io.h"

#include <algorithm>
#include <iterator>
#include <cstring>
#include <map>

#if defined(__APPLE__)
#include <zlib.h>
#define SB_HAVE_ZLIB 1
#endif

namespace sabre63 {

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

uint32_t crc32_png(const uint8_t *p, size_t n, uint32_t c = 0xffffffffu) {
    static uint32_t tab[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t v = i;
            for (int k = 0; k < 8; ++k) v = (v & 1) ? 0xedb88320u ^ (v >> 1) : v >> 1;
            tab[i] = v;
        }
        init = true;
    }
    for (size_t i = 0; i < n; ++i) c = tab[(c ^ p[i]) & 255] ^ (c >> 8);
    return c;
}
void be32(std::vector<uint8_t> &b, uint32_t v) { for (int i = 3; i >= 0; --i) b.push_back((uint8_t)(v >> (8 * i))); }
void png_chunk(std::vector<uint8_t> &out, const char *type, const std::vector<uint8_t> &data) {
    be32(out, (uint32_t)data.size());
    const size_t s = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    be32(out, crc32_png(&out[s], out.size() - s) ^ 0xffffffffu);
}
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
    static const uint16_t want[] = {271, 272, 274, 50708, 50721, 50722, 50778, 50779, 50964, 50965, 50727, 50728,
                                    50730, 50731, 50732, 50734, 50936, 50941, 50827};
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

void dng_preview_size(int W, int H, int max_side, int &PW, int &PH) {
    const double k = std::min(1.0, (double)max_side / (double)std::max(W, H));
    PW = std::max(1, (int)(W * k + 0.5));
    PH = std::max(1, (int)(H * k + 0.5));
}

AdobeDngWriter::~AdobeDngWriter() { abort(); }

void AdobeDngWriter::abort() {
    if (f_) {
        std::fclose(f_);
        f_ = nullptr;
        std::remove(path_.c_str());
    }
}

bool AdobeDngWriter::open(const std::string &path, int W, int H, int PW, int PH, const std::vector<DngTag> &tags, int black,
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

bool AdobeDngWriter::write_rows(const uint16_t *rgb, int rows) {
    if (!f_ || rows <= 0 || rows_done_ + rows > H_) return false;
    const size_t n = (size_t)rows * (size_t)W_ * 3;
    // little-endian samples (every target of this app is little-endian; checked at run time)
    const uint16_t probe = 1;
    if (*(const uint8_t *)&probe != 1) return false;
    if (std::fwrite(rgb, 2, n, f_) != n) { abort(); return false; }
    rows_done_ += rows;
    return true;
}

bool AdobeDngWriter::close(const uint8_t *preview) {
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

bool write_png_gray8(const std::string &path, const uint8_t *px, int w, int h) {
    std::vector<uint8_t> raw;
    raw.reserve((size_t)(w + 1) * h);
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);   // filter: none
        raw.insert(raw.end(), px + (size_t)y * w, px + (size_t)(y + 1) * w);
    }
    std::vector<uint8_t> z;
#if defined(SB_HAVE_ZLIB)
    uLongf zl = compressBound((uLong)raw.size());
    z.resize(zl);
    if (compress2(z.data(), &zl, raw.data(), (uLong)raw.size(), 6) != Z_OK) return false;
    z.resize(zl);
#else
    // zlib stream of stored (uncompressed) deflate blocks
    z.push_back(0x78);
    z.push_back(0x01);
    size_t pos = 0;
    do {
        const size_t len = std::min<size_t>(65535, raw.size() - pos);
        z.push_back(pos + len == raw.size() ? 1 : 0);
        z.push_back((uint8_t)len); z.push_back((uint8_t)(len >> 8));
        z.push_back((uint8_t)~len); z.push_back((uint8_t)(~len >> 8));
        z.insert(z.end(), raw.begin() + (long)pos, raw.begin() + (long)(pos + len));
        pos += len;
    } while (pos < raw.size());
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) { a = (a + c) % 65521u; b = (b + a) % 65521u; }
    be32(z, (b << 16) | a);
#endif
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    std::vector<uint8_t> ihdr;
    be32(ihdr, (uint32_t)w);
    be32(ihdr, (uint32_t)h);
    ihdr.push_back(8);   // bit depth
    ihdr.push_back(0);   // grayscale
    ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    png_chunk(out, "IHDR", ihdr);
    png_chunk(out, "IDAT", z);
    png_chunk(out, "IEND", {});
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
    ok = (std::fclose(f) == 0) && ok;
    return ok;
}

}  // namespace sabre63
