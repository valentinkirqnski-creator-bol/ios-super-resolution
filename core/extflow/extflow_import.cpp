// extflow_import.cpp - see extflow_import.h
#include "extflow_import.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <map>
#include <system_error>

#include "../rcam84/mfm/mfm84_inflate.h"

namespace extflow {
namespace fs = std::filesystem;
namespace {

const std::string kExt = ".mlmodelc";

// ---- the one flow model the app accepts: every file of its compiled folder, by md5 (the model is never in the app)
struct ModelFile { const char *rel, *md5; uint64_t size; };
const ModelFile kModel[] = {
    {"analytics/coremldata.bin", "af29754bda13d1a30ebbcd9c5b120a22", 243},
    {"coremldata.bin", "3e8cba982153be6fa1afa422120755af", 357},
    {"metadata.json", "5233ddfb07bc165f548c8485f0026554", 2696},
    {"model.mil", "738e37aa24d082aa982637cbbcfb8260", 251941},
    {"weights/weight.bin", "c20b093c338368e9a1c24c5d7a7461b3", 21268864},
};

// ---- MD5 (RFC 1321)
struct Md5 {
    uint32_t a = 0x67452301u, b = 0xefcdab89u, c = 0x98badcfeu, d = 0x10325476u;
    uint64_t len = 0;
    uint8_t buf[64];
    size_t n = 0;
    static uint32_t rol(uint32_t x, int s) { return (x << s) | (x >> (32 - s)); }
    void block(const uint8_t *p) {
        static const uint32_t K[64] = {
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af,
            0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
            0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8,
            0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97,
            0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
            0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};
        static const int S[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
                                  5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21,
                                  6, 10, 15, 21, 6, 10, 15, 21};
        uint32_t M[16];
        for (int i = 0; i < 16; ++i) M[i] = (uint32_t)p[4 * i] | (uint32_t)p[4 * i + 1] << 8 | (uint32_t)p[4 * i + 2] << 16 | (uint32_t)p[4 * i + 3] << 24;
        uint32_t A = a, B = b, C = c, D = d;
        for (int i = 0; i < 64; ++i) {
            uint32_t F;
            int g;
            if (i < 16) { F = (B & C) | (~B & D); g = i; }
            else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) % 16; }
            else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) % 16; }
            else { F = C ^ (B | ~D); g = (7 * i) % 16; }
            const uint32_t t = D;
            D = C;
            C = B;
            B = B + rol(A + F + K[i] + M[g], S[i]);
            A = t;
        }
        a += A; b += B; c += C; d += D;
    }
    void add(const uint8_t *p, size_t m) {
        len += m;
        while (m > 0) {
            const size_t k = std::min(m, (size_t)64 - n);
            std::memcpy(buf + n, p, k);
            n += k; p += k; m -= k;
            if (n == 64) { block(buf); n = 0; }
        }
    }
    std::string hex() {
        const uint64_t bits = len * 8;
        const uint8_t one = 0x80, zero = 0;
        add(&one, 1);
        while (n != 56) add(&zero, 1);
        uint8_t l[8];
        for (int i = 0; i < 8; ++i) l[i] = (uint8_t)(bits >> (8 * i));
        add(l, 8);
        static const char *H = "0123456789abcdef";
        std::string s;
        for (uint32_t v : {a, b, c, d})
            for (int i = 0; i < 4; ++i) { const uint8_t x = (uint8_t)(v >> (8 * i)); s += H[x >> 4]; s += H[x & 15]; }
        return s;
    }
};
std::string md5_of(const std::string &data) {
    Md5 m;
    m.add((const uint8_t *)data.data(), data.size());
    return m.hex();
}

bool ends_with_ci(const std::string &s, const std::string &e) {
    if (s.size() < e.size()) return false;
    for (size_t i = 0; i < e.size(); ++i)
        if (std::tolower((unsigned char)s[s.size() - e.size() + i]) != std::tolower((unsigned char)e[i])) return false;
    return true;
}

// ---- metadata.json: the "name" strings inside the array after key (string-aware bracket matching, no full JSON parse)
std::vector<std::string> schema_names(const std::string &js, const std::string &key) {
    std::vector<std::string> out;
    const size_t k = js.find("\"" + key + "\"");
    if (k == std::string::npos) return out;
    size_t i = js.find('[', k);
    if (i == std::string::npos) return out;
    int depth = 0;
    bool in_str = false;
    std::string cur;
    std::vector<std::string> strs;   // every string token inside the array, in order
    for (; i < js.size(); ++i) {
        const char c = js[i];
        if (in_str) {
            if (c == '\\' && i + 1 < js.size()) { cur += js[++i]; continue; }
            if (c == '"') { in_str = false; strs.push_back(cur); cur.clear(); }
            else cur += c;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '[' || c == '{') ++depth;
        else if (c == ']' || c == '}') { if (--depth == 0) break; }
    }
    for (size_t j = 0; j + 1 < strs.size(); ++j)
        if (strs[j] == "name") out.push_back(strs[j + 1]);
    return out;
}

bool meets_contract(const std::string &metadata) {
    const std::vector<std::string> in = schema_names(metadata, "inputSchema"), out = schema_names(metadata, "outputSchema");
    auto has = [](const std::vector<std::string> &v, const char *n) { return std::find(v.begin(), v.end(), n) != v.end(); };
    return has(in, "image_base") && has(in, "image") && has(out, "offsets");
}

bool read_file(const fs::path &p, std::string &s) {
    FILE *f = std::fopen(p.string().c_str(), "rb");
    if (!f) return false;
    s.clear();
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    return true;
}

// ---- ZIP (stored / deflate entries, 32-bit sizes; an .ipa is one)
uint32_t le16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
uint32_t le32(const uint8_t *p) { return le16(p) | le16(p + 2) << 16; }
struct ZEntry {
    std::string name;
    uint32_t method = 0, csize = 0, usize = 0, lho = 0;
};
bool seek(FILE *f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long)off, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t)off, SEEK_SET) == 0;
#endif
}
bool read_at(FILE *f, uint64_t off, void *dst, size_t n) { return seek(f, off) && std::fread(dst, 1, n, f) == n; }
bool zip_list(FILE *f, std::vector<ZEntry> &out, std::string *why) {
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    const uint64_t size = (uint64_t)_ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    const uint64_t size = (uint64_t)ftello(f);
#endif
    if (size < 22) { *why = "not a ZIP archive"; return false; }
    const uint64_t tail = std::min<uint64_t>(size, 66000);
    std::vector<uint8_t> t((size_t)tail);
    if (!read_at(f, size - tail, t.data(), t.size())) { *why = "cannot read the archive"; return false; }
    long eocd = -1;
    for (long i = (long)tail - 22; i >= 0; --i)
        if (le32(&t[(size_t)i]) == 0x06054b50u) { eocd = i; break; }
    if (eocd < 0) { *why = "not a ZIP archive (no end record)"; return false; }
    const uint32_t n = le16(&t[(size_t)eocd + 10]), cd_size = le32(&t[(size_t)eocd + 12]), cd_off = le32(&t[(size_t)eocd + 16]);
    if (cd_off == 0xffffffffu || n == 0xffffu || (uint64_t)cd_off + cd_size > size) { *why = "ZIP64 archives are not supported"; return false; }
    std::vector<uint8_t> cd(cd_size);
    if (!read_at(f, cd_off, cd.data(), cd.size())) { *why = "cannot read the archive directory"; return false; }
    size_t p = 0;
    for (uint32_t i = 0; i < n && p + 46 <= cd.size(); ++i) {
        if (le32(&cd[p]) != 0x02014b50u) break;
        ZEntry e;
        e.method = le16(&cd[p + 10]);
        e.csize = le32(&cd[p + 20]);
        e.usize = le32(&cd[p + 24]);
        const uint32_t nl = le16(&cd[p + 28]), xl = le16(&cd[p + 30]), cl = le16(&cd[p + 32]);
        e.lho = le32(&cd[p + 42]);
        if (p + 46 + nl > cd.size()) break;
        e.name.assign((const char *)&cd[p + 46], nl);
        std::replace(e.name.begin(), e.name.end(), '\\', '/');
        p += 46 + (size_t)nl + xl + cl;
        out.push_back(std::move(e));
    }
    return true;
}
bool zip_read(FILE *f, const ZEntry &e, std::string &out) {
    uint8_t lh[30];
    if (!read_at(f, e.lho, lh, 30) || le32(lh) != 0x04034b50u) return false;
    const uint64_t off = (uint64_t)e.lho + 30 + le16(lh + 26) + le16(lh + 28);
    std::vector<uint8_t> comp(e.csize);
    if (!read_at(f, off, comp.data(), comp.size())) return false;
    if (e.method == 0) { out.assign((const char *)comp.data(), comp.size()); return e.csize == e.usize; }
    if (e.method != 8) return false;
    out.assign(e.usize, '\0');
    size_t got = 0;
    return mfm84::raw_inflate(comp.data(), comp.size(), (uint8_t *)&out[0], out.size(), &got) && got == e.usize;
}
// a relative path that stays inside its destination
bool safe_rel(const std::string &r) {
    if (r.empty() || r[0] == '/' || r.find(':') != std::string::npos) return false;
    size_t s = 0;
    while (s <= r.size()) {
        const size_t e = std::min(r.find('/', s), r.size());
        if (r.compare(s, e - s, "..") == 0 && e - s == 2) return false;
        s = e + 1;
    }
    return true;
}

// candidates: model folder name -> (archive prefix "a/b/X.mlmodelc/" or directory path)
struct Cand { std::string name, where; };

bool zip_candidates(FILE *f, const std::vector<ZEntry> &es, std::vector<Cand> &out) {
    std::map<std::string, bool> seen;
    for (const ZEntry &e : es) {
        // the outermost "*.mlmodelc/" component of the entry
        size_t s = 0;
        while (s < e.name.size()) {
            const size_t sl = e.name.find('/', s);
            if (sl == std::string::npos) break;
            if (ends_with_ci(e.name.substr(s, sl - s), kExt)) {
                const std::string pre = e.name.substr(0, sl + 1);
                if (!seen.count(pre)) seen[pre] = false;
                break;
            }
            s = sl + 1;
        }
    }
    for (auto &kv : seen) {
        const std::string &pre = kv.first;
        for (const ZEntry &e : es)
            if (e.name == pre + "metadata.json") {
                std::string js;
                if (zip_read(f, e, js) && meets_contract(js)) {
                    const std::string folder = pre.substr(0, pre.size() - 1);
                    out.push_back({folder.substr(folder.rfind('/') == std::string::npos ? 0 : folder.rfind('/') + 1), pre});
                }
                break;
            }
    }
    return true;
}

void dir_candidates(const fs::path &src, std::vector<Cand> &out) {
    std::error_code ec;
    auto consider = [&](const fs::path &p) {
        std::string js;
        if (read_file(p / "metadata.json", js) && meets_contract(js)) out.push_back({p.filename().string(), p.string()});
    };
    if (ends_with_ci(src.filename().string(), kExt)) { consider(src); return; }
    std::vector<fs::path> found;
    for (fs::recursive_directory_iterator it(src, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec))
        if (it->is_directory(ec) && ends_with_ci(it->path().filename().string(), kExt)) {
            found.push_back(it->path());
            it.disable_recursion_pending();
        }
    std::sort(found.begin(), found.end());
    for (const fs::path &p : found) consider(p);
}

bool candidates(const std::string &src, std::vector<Cand> &out, std::string *why) {
    std::error_code ec;
    if (fs::is_directory(src, ec)) {
        dir_candidates(src, out);
        return true;
    }
    FILE *f = std::fopen(src.c_str(), "rb");
    if (!f) { *why = "cannot open " + src; return false; }
    std::vector<ZEntry> es;
    const bool ok = zip_list(f, es, why) && zip_candidates(f, es, out);
    std::fclose(f);
    return ok;
}

}  // namespace

bool list_flow_models(const std::string &src, std::vector<std::string> &names, std::string *why) {
    std::vector<Cand> c;
    std::string w;
    if (!candidates(src, c, &w)) { if (why) *why = w; return false; }
    for (const Cand &x : c) names.push_back(x.name);
    return true;
}

void remove_flow_models(const std::string &dst_dir) {
    std::error_code ec;
    for (fs::directory_iterator it(dst_dir, ec), end; !ec && it != end; it.increment(ec))
        if (ends_with_ci(it->path().filename().string(), kExt)) fs::remove_all(it->path(), ec);
}

std::string find_flow_model(const std::string &dir) {
    std::error_code ec;
    std::string one;
    int n = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
        if (it->is_directory(ec) && ends_with_ci(it->path().filename().string(), kExt)) { one = it->path().string(); ++n; }
    return n == 1 ? one : std::string();
}

namespace {

// the candidate's files (relative path -> content), from its folder or the archive
bool candidate_files(const std::string &src, const Cand &m, std::map<std::string, std::string> &files, std::string *why) {
    std::error_code ec;
    files.clear();
    if (fs::is_directory(m.where, ec)) {
        for (fs::recursive_directory_iterator it(m.where, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            std::string rel = fs::relative(it->path(), m.where, ec).generic_string(), data;
            if (!read_file(it->path(), data)) { *why = "cannot read " + it->path().string(); return false; }
            files[rel] = std::move(data);
        }
        return true;
    }
    FILE *f = std::fopen(src.c_str(), "rb");
    if (!f) { *why = "cannot open " + src; return false; }
    std::vector<ZEntry> es;
    if (!zip_list(f, es, why)) { std::fclose(f); return false; }
    for (const ZEntry &e : es) {
        if (e.name.compare(0, m.where.size(), m.where) != 0) continue;
        const std::string rel = e.name.substr(m.where.size());
        if (rel.empty() || rel.back() == '/') continue;   // directory entries
        if (!safe_rel(rel)) { std::fclose(f); *why = "archive entry outside its folder: " + e.name; return false; }
        std::string data;
        if (!zip_read(f, e, data)) { std::fclose(f); *why = "cannot extract " + e.name; return false; }
        files[rel] = std::move(data);
    }
    std::fclose(f);
    return true;
}

// exactly the expected files, each with its size and md5
bool files_match(const std::map<std::string, std::string> &files, std::string *why) {
    if (files.size() != sizeof kModel / sizeof kModel[0]) {
        *why = std::to_string(files.size()) + " files instead of " + std::to_string(sizeof kModel / sizeof kModel[0]);
        return false;
    }
    for (const ModelFile &mf : kModel) {
        auto it = files.find(mf.rel);
        if (it == files.end()) { *why = std::string("no ") + mf.rel; return false; }
        const std::string h = md5_of(it->second);
        if (it->second.size() != mf.size || h != mf.md5) { *why = std::string(mf.rel) + " md5 " + h + " (expected " + mf.md5 + ")"; return false; }
    }
    return true;
}

}  // namespace

bool verify_flow_model(const std::string &model_dir, std::string *why) {
    std::map<std::string, std::string> files;
    std::string w;
    const Cand c{fs::path(model_dir).filename().string(), model_dir};
    if (!candidate_files(model_dir, c, files, &w) || !files_match(files, &w)) { if (why) *why = w; return false; }
    return true;
}

bool import_flow_model(const std::string &src, const std::string &dst_dir, std::string *name, std::string *why) {
    std::string w;
    auto fail = [&](const std::string &m) { if (why) *why = m; return false; };
    std::vector<Cand> c;
    if (!candidates(src, c, &w)) return fail(w);
    if (c.empty()) return fail("no Core ML flow model found in what was picked");
    // the first candidate whose files are exactly the expected ones (md5)
    std::map<std::string, std::string> files;
    const Cand *m = nullptr;
    std::string first_why;
    for (const Cand &x : c) {
        std::string e;
        if (candidate_files(src, x, files, &e) && files_match(files, &e)) { m = &x; break; }
        if (first_why.empty()) first_why = x.name + ": " + e;
    }
    if (!m) return fail("not the expected flow model (md5 check failed: " + first_why + ")");
    std::error_code ec;
    fs::create_directories(dst_dir, ec);
    const fs::path tmp = fs::path(dst_dir) / ".import_tmp", staged = tmp / m->name, final_path = fs::path(dst_dir) / m->name;
    fs::remove_all(tmp, ec);
    fs::create_directories(staged, ec);
    if (ec) return fail("cannot create " + staged.string());
    for (const auto &kv : files) {
        const fs::path out = staged / fs::path(kv.first);
        fs::create_directories(out.parent_path(), ec);
        FILE *o = std::fopen(out.string().c_str(), "wb");
        const bool wrote = o && std::fwrite(kv.second.data(), 1, kv.second.size(), o) == kv.second.size();
        if (o) std::fclose(o);
        if (!wrote) { fs::remove_all(tmp, ec); return fail("cannot write " + out.string()); }
    }
    if (!verify_flow_model(staged.string(), &w)) { fs::remove_all(tmp, ec); return fail("the written copy does not verify: " + w); }
    remove_flow_models(dst_dir);
    fs::rename(staged, final_path, ec);
    fs::remove_all(tmp, ec);
    if (!fs::is_directory(final_path)) return fail("could not move the model into place");
    if (name) *name = m->name;
    return true;
}

}  // namespace extflow
