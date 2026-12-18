// extflow98_import.cpp - see extflow98_import.h
#include "extflow98_import.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <system_error>

#include "mfm98_inflate.h"

namespace mfm98 {
namespace fs = std::filesystem;
namespace {

const std::string kExt = ".mlmodelc";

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
    return raw_inflate(comp.data(), comp.size(), (uint8_t *)&out[0], out.size(), &got) && got == e.usize;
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

bool list_flow_models98(const std::string &src, std::vector<std::string> &names, std::string *why) {
    std::vector<Cand> c;
    std::string w;
    if (!candidates(src, c, &w)) { if (why) *why = w; return false; }
    for (const Cand &x : c) names.push_back(x.name);
    return true;
}

void remove_flow_models98(const std::string &dst_dir) {
    std::error_code ec;
    for (fs::directory_iterator it(dst_dir, ec), end; !ec && it != end; it.increment(ec))
        if (ends_with_ci(it->path().filename().string(), kExt)) fs::remove_all(it->path(), ec);
}

std::string find_flow_model98(const std::string &dir) {
    std::error_code ec;
    std::string one;
    int n = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
        if (it->is_directory(ec) && ends_with_ci(it->path().filename().string(), kExt)) { one = it->path().string(); ++n; }
    return n == 1 ? one : std::string();
}

bool import_flow_model98(const std::string &src, const std::string &dst_dir, std::string *name, std::string *why) {
    std::string w;
    auto fail = [&](const std::string &m) { if (why) *why = m; return false; };
    std::vector<Cand> c;
    if (!candidates(src, c, &w)) return fail(w);
    if (c.empty()) return fail("no compiled Core ML flow model found (a .mlmodelc folder with inputs \"image_base\", \"image\" and output \"offsets\")");
    const Cand &m = c.front();
    std::error_code ec;
    fs::create_directories(dst_dir, ec);
    const fs::path tmp = fs::path(dst_dir) / ".import_tmp", final_path = fs::path(dst_dir) / m.name;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    if (ec) return fail("cannot create " + tmp.string());
    const fs::path staged = tmp / m.name;
    if (fs::is_directory(m.where, ec)) {
        fs::copy(m.where, staged, fs::copy_options::recursive, ec);
        if (ec) { fs::remove_all(tmp, ec); return fail("copy failed: " + ec.message()); }
    } else {
        FILE *f = std::fopen(src.c_str(), "rb");
        if (!f) return fail("cannot open " + src);
        std::vector<ZEntry> es;
        if (!zip_list(f, es, &w)) { std::fclose(f); return fail(w); }
        int files = 0;
        for (const ZEntry &e : es) {
            if (e.name.compare(0, m.where.size(), m.where) != 0) continue;
            const std::string rel = e.name.substr(m.where.size());
            if (rel.empty() || rel.back() == '/') continue;   // directory entries
            if (!safe_rel(rel)) { std::fclose(f); fs::remove_all(tmp, ec); return fail("archive entry outside its folder: " + e.name); }
            std::string data;
            if (!zip_read(f, e, data)) { std::fclose(f); fs::remove_all(tmp, ec); return fail("cannot extract " + e.name); }
            const fs::path out = staged / fs::path(rel);
            fs::create_directories(out.parent_path(), ec);
            FILE *o = std::fopen(out.string().c_str(), "wb");
            const bool wrote = o && std::fwrite(data.data(), 1, data.size(), o) == data.size();
            if (o) std::fclose(o);
            if (!wrote) { std::fclose(f); fs::remove_all(tmp, ec); return fail("cannot write " + out.string()); }
            ++files;
        }
        std::fclose(f);
        if (files == 0) { fs::remove_all(tmp, ec); return fail("the model folder in the archive is empty"); }
    }
    remove_flow_models98(dst_dir);
    fs::rename(staged, final_path, ec);
    fs::remove_all(tmp, ec);
    if (!fs::is_directory(final_path)) return fail("could not move the model into place");
    if (name) *name = m.name;
    return true;
}

}  // namespace mfm98
