// Minimal .npy (float32, C order) reader/writer for the parity tests.
#pragma once
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace npy {

struct Array {
    std::vector<size_t> shape;
    std::vector<float> data;
    size_t size() const {
        size_t n = 1;
        for (size_t s : shape) n *= s;
        return n;
    }
};

inline Array load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[6];
    unsigned char ver[2];
    if (std::fread(magic, 1, 6, f) != 6 || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("not npy");
    std::fread(ver, 1, 2, f);
    size_t hl = 0;
    if (ver[0] == 1) {
        unsigned short h;
        std::fread(&h, 2, 1, f);
        hl = h;
    } else {
        unsigned int h;
        std::fread(&h, 4, 1, f);
        hl = h;
    }
    std::string hdr(hl, ' ');
    std::fread(&hdr[0], 1, hl, f);
    if (hdr.find("'<f4'") == std::string::npos) throw std::runtime_error(path + ": not float32");
    if (hdr.find("'fortran_order': False") == std::string::npos) throw std::runtime_error(path + ": fortran order");
    Array a;
    const size_t p0 = hdr.find('(') + 1, p1 = hdr.find(')');
    std::string sh = hdr.substr(p0, p1 - p0);
    size_t pos = 0;
    while (pos < sh.size()) {
        while (pos < sh.size() && (sh[pos] == ' ' || sh[pos] == ',')) ++pos;
        if (pos >= sh.size()) break;
        size_t e = pos;
        while (e < sh.size() && sh[e] >= '0' && sh[e] <= '9') ++e;
        a.shape.push_back(std::stoul(sh.substr(pos, e - pos)));
        pos = e;
    }
    a.data.resize(a.size());
    if (std::fread(a.data.data(), 4, a.data.size(), f) != a.data.size()) throw std::runtime_error(path + ": short");
    std::fclose(f);
    return a;
}

inline void save(const std::string& path, const float* d, const std::vector<size_t>& shape) {
    std::string s = "(";
    size_t n = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        s += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
        n *= shape[i];
    }
    s += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + s + ", }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    unsigned short hl = (unsigned short)hdr.size();
    std::fwrite(&hl, 2, 1, f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    std::fwrite(d, 4, n, f);
    std::fclose(f);
}

}  // namespace npy
