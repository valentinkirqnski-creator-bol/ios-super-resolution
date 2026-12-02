// sabre63_alu.h - loads Resources/gcam63/sabre63_alu.bin (the GPU-model tables of sb_gpu_model.h): memory-mapped
// read-only on Apple platforms (clean, file-backed pages that do not count as dirty memory), read on the PC.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "gpu/sb_gpu_model.h"

namespace sabre63 {

class AluBlob {
public:
    ~AluBlob() { unload(); }
    bool load(const std::string &path, std::string *why) {
        unload();
#if defined(__APPLE__)
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { if (why) *why = "cannot open " + path; return false; }
        struct stat st;
        if (::fstat(fd, &st) != 0 || st.st_size < 256) { ::close(fd); if (why) *why = "bad ALU blob"; return false; }
        const size_t page = (size_t)::getpagesize();
        map_bytes_ = ((size_t)st.st_size + page - 1) / page * page;   // whole pages (newBufferWithBytesNoCopy)
        // private copy-on-write mapping: the pages stay clean (never written) and can back a no-copy MTLBuffer
        void *p = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) { map_bytes_ = 0; if (why) *why = "cannot map " + path; return false; }
        data_ = (const uint8_t *)p;
        bytes_ = (size_t)st.st_size;
#else
        FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) { if (why) *why = "cannot open " + path; return false; }
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        own_.resize(n > 0 ? (size_t)n : 0);
        const bool ok = n >= 256 && std::fread(own_.data(), 1, own_.size(), f) == own_.size();
        std::fclose(f);
        if (!ok) { own_.clear(); if (why) *why = "cannot read " + path; return false; }
        data_ = own_.data();
        bytes_ = own_.size();
#endif
        int32_t h[4];
        std::memcpy(h, data_, sizeof h);
        if ((uint32_t)h[0] != SB_ALU_MAGIC0 || (uint32_t)h[1] != SB_ALU_MAGIC1 || h[2] != 1 || (size_t)h[3] != bytes_ ||
            bytes_ < (size_t)SB_ALU_EXP_UP) {
            unload();
            if (why) *why = "sabre63_alu.bin: wrong format";
            return false;
        }
        return true;
    }
    void unload() {
#if defined(__APPLE__)
        if (map_bytes_) ::munmap((void *)data_, map_bytes_);
        map_bytes_ = 0;
#endif
        std::vector<uint8_t>().swap(own_);
        data_ = nullptr;
        bytes_ = 0;
    }
    const uint8_t *data() const { return data_; }
    size_t bytes() const { return bytes_; }
    size_t mapped_bytes() const { return map_bytes_ ? map_bytes_ : bytes_; }   // page-rounded on Apple platforms
private:
    const uint8_t *data_ = nullptr;
    size_t bytes_ = 0, map_bytes_ = 0;
    std::vector<uint8_t> own_;
};

}  // namespace sabre63
