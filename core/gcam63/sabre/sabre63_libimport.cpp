// sabre63_libimport.cpp - see sabre63_libimport.h
#include "sabre63_libimport.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/libdata.h"   // kLibGcamMd5
#include "cpu/md5.h"

#if defined(__APPLE__) || defined(SB_HAVE_ZLIB_IMPORT)
#include <zlib.h>
#define SB_IMPORT_ZLIB 1
#endif

namespace sabre63 {

namespace {
const char *kEntry = "lib/arm64-v8a/libgcam_jni.so";

bool read_at(FILE *f, uint64_t off, void *dst, size_t n) {
    if (std::fseek(f, (long)off, SEEK_SET) != 0) return false;
    return std::fread(dst, 1, n, f) == n;
}
uint32_t le16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
uint32_t le32(const uint8_t *p) { return le16(p) | le16(p + 2) << 16; }

// the APK's lib/arm64-v8a/libgcam_jni.so (ZIP: end of central directory -> central directory -> local header)
bool extract_from_zip(FILE *f, std::vector<uint8_t> &out, std::string *why) {
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    if (size < 22) { if (why) *why = "not a ZIP"; return false; }
    const long tail = size < 66000 ? size : 66000;
    std::vector<uint8_t> t((size_t)tail);
    if (!read_at(f, (uint64_t)(size - tail), t.data(), t.size())) { if (why) *why = "read error"; return false; }
    long eocd = -1;
    for (long i = tail - 22; i >= 0; --i)
        if (le32(&t[(size_t)i]) == 0x06054b50u) { eocd = i; break; }
    if (eocd < 0) { if (why) *why = "no ZIP directory"; return false; }
    const uint32_t n_entries = le16(&t[(size_t)eocd + 10]), cd_size = le32(&t[(size_t)eocd + 12]), cd_off = le32(&t[(size_t)eocd + 16]);
    if (cd_off == 0xffffffffu || (long)cd_off + (long)cd_size > size) { if (why) *why = "ZIP64 / bad directory"; return false; }
    std::vector<uint8_t> cd(cd_size);
    if (!read_at(f, cd_off, cd.data(), cd.size())) { if (why) *why = "read error"; return false; }
    size_t p = 0;
    for (uint32_t e = 0; e < n_entries && p + 46 <= cd.size(); ++e) {
        if (le32(&cd[p]) != 0x02014b50u) break;
        const uint32_t method = le16(&cd[p + 10]), csize = le32(&cd[p + 20]), usize = le32(&cd[p + 24]);
        const uint32_t nlen = le16(&cd[p + 28]), xlen = le16(&cd[p + 30]), clen = le16(&cd[p + 32]), lho = le32(&cd[p + 42]);
        const std::string name((const char *)&cd[p + 46], nlen);
        p += 46 + nlen + xlen + clen;
        if (name != kEntry) continue;
        uint8_t lh[30];
        if (!read_at(f, lho, lh, 30) || le32(lh) != 0x04034b50u) { if (why) *why = "bad local header"; return false; }
        const uint64_t data_off = (uint64_t)lho + 30 + le16(lh + 26) + le16(lh + 28);
        std::vector<uint8_t> comp(csize);
        if (!read_at(f, data_off, comp.data(), comp.size())) { if (why) *why = "read error"; return false; }
        if (method == 0) { out.swap(comp); return true; }
        if (method != 8) { if (why) *why = "unsupported ZIP compression"; return false; }
#if defined(SB_IMPORT_ZLIB)
        out.assign(usize, 0);
        z_stream zs;
        std::memset(&zs, 0, sizeof zs);
        if (inflateInit2(&zs, -15) != Z_OK) { if (why) *why = "zlib"; return false; }
        zs.next_in = comp.data();
        zs.avail_in = (uInt)comp.size();
        zs.next_out = out.data();
        zs.avail_out = (uInt)out.size();
        const int r = inflate(&zs, Z_FINISH);
        inflateEnd(&zs);
        if (r != Z_STREAM_END || zs.total_out != usize) { if (why) *why = "deflate error"; return false; }
        return true;
#else
        (void)usize;
        if (why) *why = "deflate needs zlib";
        return false;
#endif
    }
    if (why) *why = std::string("no ") + kEntry + " in the archive";
    return false;
}
}  // namespace

std::string gcam_library_status(const std::string &path, bool *ok) {
    if (ok) *ok = false;
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return "not installed";
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b(n > 0 ? (size_t)n : 0);
    const bool rd = n > 0 && std::fread(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    if (!rd) return "not installed";
    const std::string m = md5_hex(b.data(), b.size());
    if (m != kLibGcamMd5) return "wrong file (md5 " + m + ")";
    if (ok) *ok = true;
    return "installed (md5 OK)";
}

LibImportResult import_gcam_library(const std::string &src, const std::string &dst, std::string *status) {
    auto st = [&](const std::string &s) { if (status) *status = s; };
    FILE *f = std::fopen(src.c_str(), "rb");
    if (!f) { st("cannot open the file"); return LibImportResult::Error; }
    uint8_t magic[4] = {0, 0, 0, 0};
    const size_t got = std::fread(magic, 1, 4, f);
    std::vector<uint8_t> lib;
    std::string why;
    bool ok;
    if (got == 4 && magic[0] == 'P' && magic[1] == 'K') {
        ok = extract_from_zip(f, lib, &why);
    } else {
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        lib.resize(n > 0 ? (size_t)n : 0);
        ok = n > 0 && std::fread(lib.data(), 1, lib.size(), f) == lib.size();
        if (!ok) why = "read error";
    }
    std::fclose(f);
    if (!ok) { st("not imported: " + why); return why.rfind("no ", 0) == 0 ? LibImportResult::NotFound : LibImportResult::Error; }
    const std::string m = md5_hex(lib.data(), lib.size());
    if (m != kLibGcamMd5) { st("wrong file (md5 " + m + ")"); return LibImportResult::WrongFile; }
    const std::string tmp = dst + ".tmp";
    FILE *o = std::fopen(tmp.c_str(), "wb");
    bool w = o && std::fwrite(lib.data(), 1, lib.size(), o) == lib.size();
    if (o) w = (std::fclose(o) == 0) && w;
    if (!w || std::rename(tmp.c_str(), dst.c_str()) != 0) {
        std::remove(tmp.c_str());
        st("cannot write the library");
        return LibImportResult::Error;
    }
    st("installed (md5 OK)");
    return LibImportResult::Installed;
}

}  // namespace sabre63
