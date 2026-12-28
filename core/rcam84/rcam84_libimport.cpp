// rcam84_libimport.cpp - see rcam84_libimport.h
#include "rcam84_libimport.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "finish/f84_lib.h"
#include "../rcam61/mfm/mfm61_inflate.h"

namespace rcam84 {

namespace {
// the library inside an APK: the arm64 .so entry of exactly the wanted library's size (its md5 is checked after)
const char *kLibDir = "lib/arm64-v8a/";
struct Build { const char *name; uint32_t size; const char *md5; };
constexpr Build kLib84 = {"8.4.167", 99141544u, "f5e5c600084a1f5cbd2214ad9884e179"};   // = f84_lib.cpp kLibMd5
constexpr Build kLib71 = {"7.1.015", 37564528u, "7c27ee64010d96106f4673ebcb68b5b1"};   // = f71_lib.cpp kLibMd5
constexpr uint32_t kMaxEntry = 512u << 20;                             // sanity cap of one inflated entry

uint32_t le16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
uint32_t le32(const uint8_t *p) { return le16(p) | le16(p + 2) << 16; }

// random-access byte source: a file on disk or a buffer in memory (an APK inflated out of an APKM)
struct Src {
    FILE *f = nullptr;
    const uint8_t *mem = nullptr;
    uint64_t size = 0;
    bool read(uint64_t off, void *dst, size_t n) const {
        if (off > size || n > size - off) return false;
        if (mem) { std::memcpy(dst, mem + off, n); return true; }
        if (std::fseek(f, (long)off, SEEK_SET) != 0) return false;
        return std::fread(dst, 1, n, f) == n;
    }
};

struct Entry {
    std::string name;
    uint32_t method = 0, csize = 0, usize = 0, lho = 0;
};

// ZIP central directory (no ZIP64: every archive here is < 4 GB)
bool zip_list(const Src &s, std::vector<Entry> &out, std::string *why) {
    if (s.size < 22) { if (why) *why = "not a ZIP"; return false; }
    const uint64_t tail = s.size < 66000 ? s.size : 66000;
    std::vector<uint8_t> t((size_t)tail);
    if (!s.read(s.size - tail, t.data(), t.size())) { if (why) *why = "read error"; return false; }
    long eocd = -1;
    for (long i = (long)tail - 22; i >= 0; --i)
        if (le32(&t[(size_t)i]) == 0x06054b50u) { eocd = i; break; }
    if (eocd < 0) { if (why) *why = "no ZIP directory"; return false; }
    const uint32_t n_entries = le16(&t[(size_t)eocd + 10]), cd_size = le32(&t[(size_t)eocd + 12]),
                   cd_off = le32(&t[(size_t)eocd + 16]);
    if (cd_off == 0xffffffffu || (uint64_t)cd_off + cd_size > s.size) { if (why) *why = "ZIP64 / bad directory"; return false; }
    std::vector<uint8_t> cd(cd_size);
    if (!s.read(cd_off, cd.data(), cd.size())) { if (why) *why = "read error"; return false; }
    size_t p = 0;
    for (uint32_t e = 0; e < n_entries && p + 46 <= cd.size(); ++e) {
        if (le32(&cd[p]) != 0x02014b50u) break;
        Entry en;
        en.method = le16(&cd[p + 10]);
        en.csize = le32(&cd[p + 20]);
        en.usize = le32(&cd[p + 24]);
        const uint32_t nlen = le16(&cd[p + 28]), xlen = le16(&cd[p + 30]), clen = le16(&cd[p + 32]);
        en.lho = le32(&cd[p + 42]);
        if (p + 46 + nlen > cd.size()) break;
        en.name.assign((const char *)&cd[p + 46], nlen);
        p += 46 + (size_t)nlen + xlen + clen;
        out.push_back(en);
    }
    return true;
}

// one entry's bytes (stored or deflate), into memory
bool zip_extract(const Src &s, const Entry &en, std::vector<uint8_t> &out, std::string *why) {
    uint8_t lh[30];
    if (!s.read(en.lho, lh, 30) || le32(lh) != 0x04034b50u) { if (why) *why = "bad local header"; return false; }
    const uint64_t data_off = (uint64_t)en.lho + 30 + le16(lh + 26) + le16(lh + 28);
    if (en.csize > kMaxEntry || en.usize > kMaxEntry) { if (why) *why = "entry too large: " + en.name; return false; }
    if (en.method == 0) {
        out.resize(en.csize);
        if (!s.read(data_off, out.data(), out.size())) { if (why) *why = "read error"; return false; }
        return true;
    }
    if (en.method != 8) { if (why) *why = "unsupported ZIP compression"; return false; }
    std::vector<uint8_t> comp(en.csize);
    if (!s.read(data_off, comp.data(), comp.size())) { if (why) *why = "read error"; return false; }
    out.assign(en.usize, 0);
    size_t got = 0;
    const bool ok = mfm61::raw_inflate(comp.data(), comp.size(), out.data(), out.size(), &got);
    if (!ok || got != en.usize) { out.clear(); if (why) *why = "deflate error in " + en.name; return false; }
    return true;
}

bool ends_with(const std::string &s, const char *suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_library(const Entry &e, const Build &b) {
    return e.usize == b.size && e.name.compare(0, std::strlen(kLibDir), kLibDir) == 0 && ends_with(e.name, ".so");
}

// the library out of an APK (directly) or an APKM (an APK inside: base.apk first, then the other *.apk)
bool extract_library(const Src &s, const Build &b, std::vector<uint8_t> &lib, std::string *why) {
    std::vector<Entry> ents;
    if (!zip_list(s, ents, why)) return false;
    for (const Entry &e : ents)
        if (is_library(e, b)) return zip_extract(s, e, lib, why);
    std::vector<const Entry *> apks;
    for (const Entry &e : ents)
        if (e.name == "base.apk") apks.push_back(&e);
    for (const Entry &e : ents)
        if (e.name != "base.apk" && ends_with(e.name, ".apk")) apks.push_back(&e);
    for (const Entry *e : apks) {
        std::vector<uint8_t> apk;
        if (!zip_extract(s, *e, apk, why)) return false;
        Src inner;
        inner.mem = apk.data();
        inner.size = apk.size();
        std::vector<Entry> in_ents;
        std::string w2;
        if (!zip_list(inner, in_ents, &w2)) continue;
        for (const Entry &ie : in_ents)
            if (is_library(ie, b)) return zip_extract(inner, ie, lib, why);
    }
    if (why) *why = std::string("no ") + b.name + " library (arm64 .so of " + std::to_string(b.size) + " bytes) in the archive" + (apks.empty() ? "" : " or its APKs");
    return false;
}

bool read_file(const std::string &path, std::vector<uint8_t> &b) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0 || (unsigned long)n > kMaxEntry) { std::fclose(f); return false; }
    b.resize((size_t)n);
    const bool ok = std::fread(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    return ok;
}

std::string build_status(const std::string &path, const Build &want, bool *ok) {
    if (ok) *ok = false;
    std::vector<uint8_t> b;
    if (!read_file(path, b)) return "not installed";
    const std::string m = f84::md5_hex(b.data(), b.size());
    if (m != want.md5) return "wrong file (md5 " + m + ")";
    if (ok) *ok = true;
    return "installed (md5 OK)";
}

LibImportResult import_build(const std::string &src, const std::string &dst, const Build &want, std::string *status) {
    auto st = [&](const std::string &s) { if (status) *status = s; };
    FILE *f = std::fopen(src.c_str(), "rb");
    if (!f) { st("not imported: cannot open the file"); return LibImportResult::Error; }
    uint8_t magic[4] = {0, 0, 0, 0};
    const size_t got = std::fread(magic, 1, 4, f);
    std::vector<uint8_t> lib;
    std::string why;
    bool ok;
    if (got == 4 && magic[0] == 'P' && magic[1] == 'K') {
        Src s;
        s.f = f;
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        s.size = n > 0 ? (uint64_t)n : 0;
        ok = extract_library(s, want, lib, &why);
        std::fclose(f);
    } else {
        std::fclose(f);
        ok = read_file(src, lib);
        if (!ok) why = "read error";
    }
    if (!ok) { st("not imported: " + why); return why.rfind("no ", 0) == 0 ? LibImportResult::NotFound : LibImportResult::Error; }
    const std::string m = f84::md5_hex(lib.data(), lib.size());
    if (m != want.md5) {
        st("wrong file (md5 " + m + ", expected the " + want.name + " library " + want.md5 + ")");
        return LibImportResult::WrongFile;
    }
    const std::string tmp = dst + ".tmp";
    FILE *o = std::fopen(tmp.c_str(), "wb");
    bool w = o && std::fwrite(lib.data(), 1, lib.size(), o) == lib.size();
    if (o) w = (std::fclose(o) == 0) && w;
    if (!w || std::rename(tmp.c_str(), dst.c_str()) != 0) {
        std::remove(tmp.c_str());
        st("not imported: cannot write the library");
        return LibImportResult::Error;
    }
    st("installed (md5 OK)");
    return LibImportResult::Installed;
}
}  // namespace

std::string library_status(const std::string &path, bool *ok) { return build_status(path, kLib84, ok); }
std::string library71_status(const std::string &path, bool *ok) { return build_status(path, kLib71, ok); }
LibImportResult import_library(const std::string &src, const std::string &dst, std::string *status) {
    return import_build(src, dst, kLib84, status);
}
LibImportResult import_library71(const std::string &src, const std::string &dst, std::string *status) {
    return import_build(src, dst, kLib71, status);
}

}  // namespace rcam84
