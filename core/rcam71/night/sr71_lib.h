// sr71_lib.h - read-only access to libgcastartup.so 7.1.015 (md5 7c27ee64...; vaddr == file offset in every PT_LOAD) and the
// instruction-immediate decoders the 7.1 frame-selection / RAW-prep stages use to read Google's constants at run time.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace sr71lib {

struct Lib {
    std::vector<uint8_t> d;
    std::string path;
    bool load(const std::string& p, std::string& err);
    uint32_t u32(uint32_t va) const { uint32_t v; std::memcpy(&v, &d[va], 4); return v; }
    float f32(uint32_t va) const { float v; std::memcpy(&v, &d[va], 4); return v; }
    double f64(uint32_t va) const { double v; std::memcpy(&v, &d[va], 8); return v; }
    // MOVZ (32/64-bit) at va: value = imm16 << shift
    bool movz(uint32_t va, uint64_t& v) const;
    // MOVK at va applied to v
    bool movk(uint32_t va, uint64_t& v) const;
    // MOV (wide immediate) / MOVZ / MOVN of a W or X register at va
    bool mov_imm(uint32_t va, int64_t& v) const;
    // FMOV sN/dN, #imm at va
    bool fmov_imm(uint32_t va, double& v) const;
    // "cmp wN, #imm" (SUBS wzr, wN, #imm) at va
    bool cmp_imm(uint32_t va, int& v) const;
    // ADRP xN, page at va + "LDR dM/sM/xM, [xN, #off]" at va2: target address
    bool adrp_ldr_target(uint32_t va_adrp, uint32_t va_ldr, uint32_t& target) const;
    // R_AARCH64_RELATIVE relocation of a GOT slot (the address the loader writes there), from the ELF section table
    bool reloc_target(uint64_t slot, uint64_t& target) const;
    // MOV of a register via MOVZ/MOVN or ORR Rd, ZR, #bitmask (logical immediate) at va
    bool mov_any(uint32_t va, int64_t& v) const;
    // FMOV sN, wzr (+0.0) or FMOV sN/dN, #imm at va
    bool fmov_imm_or_zero(uint32_t va, double& v) const;
};

// the library, loaded once per path (thread-safe after the first call)
const Lib* get(const std::string& path, std::string& err);
// app: frees the cached library images (end of a shot; pointers from get() are invalid afterwards)
void release_all();

}  // namespace sr71lib
