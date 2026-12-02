// Minimal .npy reader for the PC tests (C order, little-endian).
#pragma once
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct PcNpy {
    std::string descr;
    std::vector<size_t> shape;
    std::vector<uint8_t> data;
};

inline bool pc_read_npy(const std::string& path, PcNpy& n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (std::string(magic, 6) != "\x93NUMPY") return false;
    uint32_t hl = 0;
    if (magic[6] == 1) { uint16_t h; f.read((char*)&h, 2); hl = h; } else { f.read((char*)&hl, 4); }
    std::string hdr(hl, ' ');
    f.read(&hdr[0], hl);
    const size_t p = hdr.find("'descr'");
    const size_t q1 = hdr.find('\'', hdr.find(':', p) + 1), q2 = hdr.find('\'', q1 + 1);
    n.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    const size_t s0 = hdr.find('(', hdr.find("'shape'")), s1 = hdr.find(')', s0);
    std::stringstream ss(hdr.substr(s0 + 1, s1 - s0 - 1));
    std::string tok;
    size_t cnt = 1;
    while (std::getline(ss, tok, ','))
        if (tok.find_first_of("0123456789") != std::string::npos) { n.shape.push_back(std::stoull(tok)); cnt *= n.shape.back(); }
    n.data.resize(cnt * std::stoul(n.descr.substr(2)));
    f.read((char*)n.data.data(), (std::streamsize)n.data.size());
    return (bool)f;
}

inline bool pc_read_file(const std::string& path, std::vector<uint8_t>& d) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    d.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}
