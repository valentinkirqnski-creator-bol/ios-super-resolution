// GCam 8.4.167 finishing reproduction: run-time reader of Google's library libgcastartup.so
// (8.4.167, md5 f5e5c600084a1f5cbd2214ad9884e179). Every Google table / constant / training set used by the
// finishing reproduction is read from this file at run time by ELF virtual address; none is stored in our sources.
// Address mapping: .rodata/.text/.data.rel.ro: file offset == vaddr; .data (vaddr >= 0x2ea5600): offset = vaddr-0x1000.
// Pointers stored in .data.rel.ro / .data are R_AARCH64_RELATIVE relocated: use reloc_ptr() to read them.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>

namespace f84 {

class Lib {
public:
    // Opens and md5-checks the library (check skipped when verify_md5 == false). Thread-compatible (read-only after open).
    bool open(const std::string& path, std::string& err, bool verify_md5 = true);
    bool ok() const { return !img_.empty(); }
    const std::string& path() const { return path_; }

    // Raw bytes at a virtual address. Returns false (and zero-fills) when out of range.
    bool read(uint64_t vaddr, void* dst, size_t n) const;
    template <class T> T at(uint64_t vaddr) const { T v{}; read(vaddr, &v, sizeof v); return v; }
    template <class T> std::vector<T> vec(uint64_t vaddr, size_t count) const {
        std::vector<T> v(count); read(vaddr, v.data(), count * sizeof(T)); return v;
    }
    // 64-bit pointer slot (applies the RELATIVE relocation addend if the slot has one, else the stored value)
    uint64_t reloc_ptr(uint64_t slot_vaddr) const;
    // 32-bit instruction word
    uint32_t insn(uint64_t vaddr) const { return at<uint32_t>(vaddr); }
    // ---- AArch64 immediate decoding helpers (for constants the compiler materialised in code)
    // FMOV (scalar, immediate) single precision -> float; returns false if not an FMOV imm
    static bool fmov_imm(uint32_t insn, float& out);
    // value of a MOVZ/MOVN [+ MOVK...] sequence (32 or 64-bit) given the instruction addresses in order
    uint64_t mov_seq(const std::vector<uint64_t>& addrs) const;
    // target of an ADRP at a and the ADD/LDR #imm12 that follows at b (page + low 12 bits, ldr scaled by size)
    uint64_t adrp_target(uint64_t adrp_addr, uint64_t add_or_ldr_addr) const;

    size_t size() const { return img_.size(); }
    const uint8_t* image() const { return img_.data(); }

private:
    uint64_t off(uint64_t vaddr) const { return vaddr >= 0x2ea5600ull ? vaddr - 0x1000ull : vaddr; }
    std::vector<uint8_t> img_;
    std::string path_;
    mutable std::unordered_map<uint64_t, int64_t> rel_;   // RELATIVE relocs: slot -> addend (built lazily)
    mutable bool rel_built_ = false;
};

// Process-wide cached instance (opened once per path). nullptr + err on failure.
const Lib* lib_get(const std::string& path, std::string& err);

std::string md5_hex(const uint8_t* data, size_t n);

}  // namespace f84
