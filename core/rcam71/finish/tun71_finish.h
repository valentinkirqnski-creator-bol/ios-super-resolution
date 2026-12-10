// RCam 7.1.015 (libgcastartup.so md5 7c27ee64010d96106f4673ebcb68b5b1): run-time decode of the RawFinishParams
// tuning that GetTuning 0xc02d78 produces for a device and that FinishImage copies into FinishRawParams
// (FRP builder 0xe47764: FRP ctor 0xe495c4, then RawFinishParams copy 0xc0258c(FRP + 0x20, Tuning + 0x190)).
// Nothing is embedded: every value is reconstructed from the library's instruction words and rodata.
//
// Method.  GetTuning materialises the tables in code (MOVZ/MOVK/FMOV/MOVI immediates, ADRP+LDR q/d/s literals,
// outlined helpers 0x127d944 / 0x127d964, nextafterf, std::sort with comparators, initializer-list staging on the
// stack + operator new + stores / memcpy into the vector buffers), selects the device by comparing
// md5-hex("<make lower>|<device lower>") keys (0x199b130 / 0xe7259c) against keys built by 0x199af40, and
// applies per-device settings with inheritance (blueline -> 4 parent levels; the base level calls the Pixel 3
// setter 0x12601e8 that builds all seven vectors).  Rather than copying values out of specific instructions, the
// decoder executes Tuning::Tuning 0xc02aa4 and GetTuning 0xc02d78 itself in a small AArch64 interpreter over the
// library image (tun71_finish.cpp): every instruction is decoded from the .so; an unknown encoding, a load / store
// outside the modelled memory (library image, stack, heap, Tuning, StaticMetadata, TLS), a branch outside .text,
// an unmodelled import or the use of an undefined register / flags fails with an error.  Imports are resolved by
// name through .rela.plt (memcpy, memmove, memset, memcmp, strlen, snprintf, nextafterf; operator new / delete
// are checked to call malloc / branch to free).  Pointers loaded from .data.rel.ro get their RELATIVE relocation.
// FRP+0x10 is not part of the Tuning: it comes from the FRP ctor (0xe495cc mov w20, #imm; 0xe495d8 str w20,
// [x0, #0x10]), decoded with opcode checks.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace f71 {

class Lib;

struct FinishTuning {
    // ---- FinishRawParams offsets (RawFinishParams = FRP + 0x20 = Tuning + 0x190)
    float revert_scale = 0.0f;                // FRP+0x10  (FRP ctor; multiplies the luma revert factors)
    std::vector<float> yuv_param_pairs;       // FRP+0x20  4  pairs (snr, v)
    std::vector<float> luma_recs;             // FRP+0x38  45 records of 9: snr, luma strength[4], luma revert[4]
    std::vector<float> chroma_recs;           // FRP+0x50  27 records of 9: snr, chroma strength[4], 4 more
    std::vector<float> luma0_scale_pairs;     // FRP+0x68  8  pairs (frp_6fc, multiplier of luma strength[0])
    std::vector<float> sharpen_recs;          // FRP+0x80  100 records of 25: snr, 3 curves x 4 knots x (x, y)
    std::vector<float> sharpen_blend_pairs;   // FRP+0x98  6  pairs (frp_6fc, blend)
    std::vector<float> vec_b0;                // FRP+0xb0  6  pairs (not consumed by the 3-channel path)
    uint64_t color_functor_vtable = 0;        // FRP+0xd0  __func vtable of the std::function (inline storage)
    bool default_color_functor = false;       // its operator() (vtable + 0x30) is Google's lambda 0x126209c
    float sat_lo = 0.0f, sat_hi = 0.0f;       // FRP+0x100, +0x104 (Tuning+0x270)
    int32_t frp_140 = 0;                      // FRP+0x140 (Tuning+0x2b0); the FRP builder also copies it to +0x6d0

    // RawFinishParams (FRP+0x20 .. +0x150) as GetTuning left it: vector begin / end / cap slots replaced by the
    // element count, pointers into the Tuning by their offset from the Tuning; rfp_defined = bytes written
    std::vector<uint8_t> rfp_bytes, rfp_defined;
    // provenance of every vector element: PC of the instruction that produced the value, or (1 << 62) | address
    // of the rodata byte it was loaded from (index = vector order above: 0x20, 0x38, 0x50, 0x68, 0x80, 0x98, 0xb0)
    std::vector<uint64_t> origin[7];
    uint64_t setter = 0;                      // 0x12601e8 if the Pixel 3 setter ran
    uint64_t steps = 0;                       // interpreted instructions
};

// device / make / sensor id: the StaticMetadata strings (+0x30, +0x0) and int (+0x60) GetTuning reads
bool decode_finish_tuning(const Lib& lib, FinishTuning* out, std::string* err,
                          const std::string& device = "blueline", const std::string& make = "Google",
                          int sensor_id = 0);

// the 7 vectors of FinishTuning in FRP order with their offsets
inline const std::vector<float>* finish_tuning_vec(const FinishTuning& t, int i) {
    const std::vector<float>* v[7] = {&t.yuv_param_pairs, &t.luma_recs, &t.chroma_recs, &t.luma0_scale_pairs,
                                      &t.sharpen_recs, &t.sharpen_blend_pairs, &t.vec_b0};
    return v[i];
}
constexpr int kFinishTuningVecOff[7] = {0x20, 0x38, 0x50, 0x68, 0x80, 0x98, 0xb0};

}  // namespace f71
