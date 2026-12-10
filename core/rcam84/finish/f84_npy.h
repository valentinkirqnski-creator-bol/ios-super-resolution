// Minimal .npy reader / writer (C-order, little-endian, numeric dtypes) for the CLI and tests.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace f84 {

struct Npy {
    std::string descr;            // e.g. "<u2", "|u1", "<i2"
    std::vector<size_t> shape;
    std::vector<uint8_t> data;
    size_t count() const { size_t n = 1; for (size_t s : shape) n *= s; return n; }
};

inline bool npy_read(const std::string& path, Npy& a, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char magic[8];
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        std::fclose(f); err = "not a .npy file: " + path; return false;
    }
    uint32_t hl = 0;
    if (magic[6] == 1) { uint16_t h16; if (std::fread(&h16, 2, 1, f) != 1) { std::fclose(f); return false; } hl = h16; }
    else if (std::fread(&hl, 4, 1, f) != 1) { std::fclose(f); return false; }
    std::string hdr(hl, '\0');
    if (std::fread(&hdr[0], 1, hl, f) != hl) { std::fclose(f); err = "short header"; return false; }
    auto val = [&](const char* key) -> std::string {
        size_t p = hdr.find(key);
        if (p == std::string::npos) return "";
        p = hdr.find(':', p) + 1;
        while (hdr[p] == ' ') ++p;
        if (hdr[p] == '\'') { size_t q = hdr.find('\'', p + 1); return hdr.substr(p + 1, q - p - 1); }
        if (hdr[p] == '(') { size_t q = hdr.find(')', p); return hdr.substr(p + 1, q - p - 1); }
        size_t q = hdr.find_first_of(",}", p);
        return hdr.substr(p, q - p);
    };
    a.descr = val("'descr'");
    if (val("'fortran_order'").find("True") != std::string::npos) { std::fclose(f); err = "fortran order"; return false; }
    a.shape.clear();
    std::string sh = val("'shape'");
    size_t p = 0;
    while (p < sh.size()) {
        while (p < sh.size() && (sh[p] == ' ' || sh[p] == ',')) ++p;
        if (p >= sh.size()) break;
        a.shape.push_back((size_t)std::stoull(sh.substr(p)));
        while (p < sh.size() && sh[p] != ',') ++p;
    }
    size_t isz = (size_t)std::atoi(a.descr.c_str() + 2);
    a.data.resize(a.count() * isz);
    const size_t got = std::fread(a.data.data(), 1, a.data.size(), f);
    std::fclose(f);
    if (got != a.data.size()) { err = "short data " + path; return false; }
    return true;
}

inline bool npy_write(const std::string& path, const char* descr, const std::vector<size_t>& shape, const void* data,
                      size_t nbytes) {
    std::string sh;
    for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
    std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + sh + "), }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint16_t hl = (uint16_t)hdr.size();
    std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    std::fwrite(&hl, 2, 1, f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    std::fwrite(data, 1, nbytes, f);
    std::fclose(f);
    return true;
}

}  // namespace f84
