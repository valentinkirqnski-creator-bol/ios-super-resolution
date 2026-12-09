// COPIED from C:/Users/valen/gcam84_repro/night/ns/src (2026-12-09) for the app (core/nightsight84_app.h); change:
// release_all().
// ns84_lib.h - read-only access to libgcastartup.so 8.4.167 (vaddr == file offset for .text / .rodata) and the
// instruction-immediate decoders the Night Sight stages use to read Google's constants at run time.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ns84lib {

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
};

// the library, loaded once per path (thread-safe after the first call)
const Lib* get(const std::string& path, std::string& err);
// APP CHANGE: frees every cached library (pointers from get() become invalid; the next get() reloads)
void release_all();
// md5 check of the 8.4.167 library
bool is_84167(const Lib& L);

}  // namespace ns84lib
