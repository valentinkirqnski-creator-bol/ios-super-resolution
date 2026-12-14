// zip_extract.cpp - see zip_extract.h
#include "zip_extract.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "rcam84/mfm/mfm84_inflate.h"   // raw_inflate (header-only)

namespace hhsr {

namespace {

uint32_t le16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
uint32_t le32(const uint8_t *p) { return le16(p) | le16(p + 2) << 16; }

struct ZEntry {
    std::string name;
    uint32_t method = 0, flags = 0, csize = 0, usize = 0, lho = 0;
};

bool fread_at(FILE *f, uint64_t off, void *dst, size_t n) {
    if (std::fseek(f, (long)off, SEEK_SET) != 0) return false;
    return n == 0 || std::fread(dst, 1, n, f) == n;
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
    const uint32_t n_entries = le16(&t[(size_t)eocd + 10]), cd_size = le32(&t[(size_t)eocd + 12]),
                   cd_off = le32(&t[(size_t)eocd + 16]);
    if (cd_off == 0xffffffffu || (uint64_t)cd_off + cd_size > size) return false;
    std::vector<uint8_t> cd(cd_size);
    if (!fread_at(f, cd_off, cd.data(), cd.size())) return false;
    size_t p = 0;
    for (uint32_t i = 0; i < n_entries; ++i) {
        if (p + 46 > cd.size() || le32(&cd[p]) != 0x02014b50u) return false;
        ZEntry en;
        en.flags = le16(&cd[p + 8]);
        en.method = le16(&cd[p + 10]);
        en.csize = le32(&cd[p + 20]);
        en.usize = le32(&cd[p + 24]);
        const uint32_t nlen = le16(&cd[p + 28]), xlen = le16(&cd[p + 30]), clen = le16(&cd[p + 32]);
        en.lho = le32(&cd[p + 42]);
        if (p + 46 + nlen > cd.size()) return false;
        en.name.assign((const char *)&cd[p + 46], nlen);
        p += 46 + (size_t)nlen + xlen + clen;
        out.push_back(en);
    }
    return true;
}

bool entry_data(FILE *f, const ZEntry &en, std::vector<uint8_t> &out) {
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
    if (en.usize == 0) return true;
    size_t got = 0;
    return mfm84::raw_inflate(comp.data(), comp.size(), out.data(), out.size(), &got) && got == en.usize;
}

bool safe_name(const std::string &n) {
    if (n.empty() || n[0] == '/' || n.find('\\') != std::string::npos || n.find(':') != std::string::npos) return false;
    size_t a = 0;
    while (a <= n.size()) {
        size_t b = n.find('/', a);
        if (b == std::string::npos) b = n.size();
        if (n.compare(a, b - a, "..") == 0 && b - a == 2) return false;
        a = b + 1;
    }
    return true;
}

}  // namespace

bool zip_extract_all(const std::string &zip_path, const std::string &dst_dir, std::string *why) {
    namespace fs = std::filesystem;
    auto fail = [&](const std::string &m) {
        if (why) *why = m;
        return false;
    };
    FILE *f = std::fopen(zip_path.c_str(), "rb");
    if (!f) return fail("cannot open the file");
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::vector<ZEntry> ents;
    if (size <= 0 || !zip_list(f, (uint64_t)size, ents) || ents.empty()) {
        std::fclose(f);
        return fail("not a zip file (or an unsupported one)");
    }
    std::error_code ec;
    fs::create_directories(dst_dir, ec);
    std::vector<uint8_t> buf;
    for (const ZEntry &en : ents) {
        if (en.name.rfind("__MACOSX/", 0) == 0) continue;
        const size_t slash = en.name.rfind('/', en.name.size() > 1 ? en.name.size() - 2 : 0);
        const std::string base = slash == std::string::npos ? en.name : en.name.substr(slash + 1);
        if (base.rfind("._", 0) == 0) continue;
        if (!safe_name(en.name)) { std::fclose(f); return fail("unsafe entry name: " + en.name); }
        if (en.flags & 1u) { std::fclose(f); return fail("encrypted entry: " + en.name); }
        const fs::path dst = fs::path(dst_dir) / fs::path(en.name);
        if (en.name.back() == '/') { fs::create_directories(dst, ec); continue; }
        if (!entry_data(f, en, buf)) { std::fclose(f); return fail("cannot unpack " + en.name); }
        fs::create_directories(dst.parent_path(), ec);
        FILE *o = std::fopen(dst.string().c_str(), "wb");
        const bool ok = o && (buf.empty() || std::fwrite(buf.data(), 1, buf.size(), o) == buf.size());
        if (o && std::fclose(o) != 0) { std::fclose(f); return fail("cannot write " + en.name); }
        if (!ok) { std::fclose(f); return fail("cannot write " + en.name); }
    }
    std::fclose(f);
    return true;
}

}  // namespace hhsr
