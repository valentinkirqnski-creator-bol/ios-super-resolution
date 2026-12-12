// COPIED from C:/Users/valen/rcam84_repro/mfm/src/ rawio.cpp (the reference program, our own clean-room C++), wrapped in
// namespace mfm84 for the app; see core/rcam84/mfm/README.md for every change.
// rawio.cpp - see rawio.h
#include "rawio.h"

#include <memory>

#include "../../../devnoise.h"   // APP: Settings > Noise Model

#include <libraw/libraw.h>   // APP: angle brackets as core/raw_io.cpp (vendor/LibRaw header search path)
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace mfm84 {

namespace {
struct Tiff {
    std::vector<uint8_t> b;
    bool le = true;
    uint32_t u16(size_t o) const { return o + 2 > b.size() ? 0 : (le ? (b[o] | b[o + 1] << 8) : (b[o] << 8 | b[o + 1])); }
    uint32_t u32(size_t o) const {
        if (o + 4 > b.size()) return 0;
        return le ? (uint32_t)b[o] | (uint32_t)b[o + 1] << 8 | (uint32_t)b[o + 2] << 16 | (uint32_t)b[o + 3] << 24
                  : (uint32_t)b[o] << 24 | (uint32_t)b[o + 1] << 16 | (uint32_t)b[o + 2] << 8 | (uint32_t)b[o + 3];
    }
    double f64(size_t o) const {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t)b[o + (le ? i : 7 - i)] << (8 * i);
        double d; std::memcpy(&d, &v, 8); return d;
    }
    // returns entry offset or 0
    size_t find(uint32_t ifd, uint32_t tag) const {
        uint32_t n = u16(ifd);
        for (uint32_t i = 0; i < n; ++i) {
            size_t e = ifd + 2 + (size_t)i * 12;
            if (u16(e) == tag) return e;
        }
        return 0;
    }
    size_t valoff(size_t e, size_t bytes) const { return bytes <= 4 ? e + 8 : u32(e + 8); }
};
}  // namespace

bool read_raw_frame(const std::string &path, RawFrame &f) {
    {
        // LibRaw is several hundred KB: on the heap, never on a worker thread's 512 KB stack.
        std::unique_ptr<LibRaw> lr_owner(new LibRaw());
        LibRaw &lr = *lr_owner;
        if (lr.open_file(path.c_str()) != LIBRAW_SUCCESS) return false;
        if (lr.unpack() != LIBRAW_SUCCESS || !lr.imgdata.rawdata.raw_image) return false;
        const auto &S = lr.imgdata.rawdata.sizes;
        f.w = S.width; f.h = S.height;
        const int pitch = S.raw_pitch / 2;
        f.px.resize((size_t)f.w * f.h);
        for (int y = 0; y < f.h; ++y)
            std::memcpy(&f.px[(size_t)y * f.w], lr.imgdata.rawdata.raw_image + (size_t)(y + S.top_margin) * pitch + S.left_margin,
                        (size_t)f.w * 2);
        const libraw_colordata_t &C = lr.imgdata.rawdata.color;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                int c = lr.COLOR(i, j);
                f.cfa[i][j] = c == 3 ? 1 : c;
                f.black[i * 2 + j] = (float)(C.black + C.cblack[c]);
            }
        f.white = (int)C.maximum;
        // APP: Settings > Noise Model -- the device's calibrated model per CFA site (off / unknown camera: unchanged)
        hhsr::devnoise::Eval ev;
        const std::string cam = std::string(C.UniqueCameraModel) + " " + lr.imgdata.idata.make + " " + lr.imgdata.idata.model;
        if (hhsr::devnoise::lookup(cam, lr.imgdata.lens.Lens, lr.imgdata.other.iso_speed, ev)) {
            f.nz4 = true;
            for (int k = 0; k < 4; ++k) { f.nz_s[k] = ev.scale[k]; f.nz_o[k] = ev.offset[k]; }
        }
    }
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    Tiff t;
    t.b.resize(1 << 20);
    t.b.resize(std::fread(t.b.data(), 1, t.b.size(), fp));
    std::fclose(fp);
    t.le = t.b[0] == 'I';
    uint32_t ifd0 = t.u32(4);
    if (size_t e = t.find(ifd0, 0xC628)) {
        size_t o = t.u32(e + 8);
        for (int i = 0; i < 3; ++i) f.neutral[i] = (double)t.u32(o + 8 * i) / (double)t.u32(o + 8 * i + 4);
    }
    if (size_t e = t.find(ifd0, 0xC761)) {
        size_t o = t.u32(e + 8);
        f.noise_s = t.f64(o); f.noise_o = t.f64(o + 8);
    }
    if (size_t e = t.find(ifd0, 0x8769)) {
        uint32_t ex = t.u32(e + 8);
        if (size_t q = t.find(ex, 0x829A)) { size_t o = t.u32(q + 8); f.exp_s = (double)t.u32(o) / (double)t.u32(o + 4); }
        if (size_t q = t.find(ex, 0x8827)) f.iso = (int)t.u16(q + 8);
    }
    if (f.nz4) {   // APP: Settings > Noise Model -- the single pair = the device model's green mean (as the capture path)
        float S, O;
        green_noise(f, S, O);
        f.noise_s = S; f.noise_o = O;
    }
    return true;
}

}  // namespace mfm84
