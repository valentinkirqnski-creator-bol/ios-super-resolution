// npy.h - minimal .npy reader / writer (little-endian, C order)
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

struct Npy {
    std::string dtype;            // e.g. "<f2", "|u1", "<f4", "<u2"
    std::vector<size_t> shape;
    std::vector<uint8_t> data;
    size_t count() const { size_t n = 1; for (auto s : shape) n *= s; return n; }
    template <class T> const T *as() const { return reinterpret_cast<const T *>(data.data()); }
};

inline bool npy_load(const std::string &path, Npy &out) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    if (std::fread(magic, 1, 8, f) != 8) { std::fclose(f); return false; }
    uint32_t hl = 0;
    if (magic[6] == 1) { uint16_t h; std::fread(&h, 2, 1, f); hl = h; }
    else std::fread(&hl, 4, 1, f);
    std::string hdr(hl, ' ');
    std::fread(&hdr[0], 1, hl, f);
    auto p = hdr.find("'descr'");
    auto q1 = hdr.find('\'', p + 7), q2 = hdr.find('\'', q1 + 1);
    out.dtype = hdr.substr(q1 + 1, q2 - q1 - 1);
    p = hdr.find("'shape'");
    auto a = hdr.find('(', p), b = hdr.find(')', a);
    std::string sh = hdr.substr(a + 1, b - a - 1);
    out.shape.clear();
    size_t i = 0;
    while (i < sh.size()) {
        while (i < sh.size() && (sh[i] < '0' || sh[i] > '9')) ++i;
        if (i >= sh.size()) break;
        size_t v = 0;
        while (i < sh.size() && sh[i] >= '0' && sh[i] <= '9') v = v * 10 + (sh[i++] - '0');
        out.shape.push_back(v);
    }
    size_t es = (size_t)std::stoi(out.dtype.substr(2));
    out.data.resize(out.count() * es);
    size_t got = std::fread(out.data.data(), 1, out.data.size(), f);
    std::fclose(f);
    return got == out.data.size();
}

inline bool npy_save(const std::string &path, const std::string &dtype, const std::vector<size_t> &shape,
                     const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
    sh += ")";
    std::string hdr = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t tot = 10 + hdr.size() + 1;
    hdr += std::string((64 - tot % 64) % 64, ' ') + "\n";
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    std::fwrite(magic, 1, 8, f);
    uint16_t hl = (uint16_t)hdr.size();
    std::fwrite(&hl, 2, 1, f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
    return true;
}

}  // namespace rcam71m
