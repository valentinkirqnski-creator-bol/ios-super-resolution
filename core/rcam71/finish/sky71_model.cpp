// SkySegmenter model loader: TOC lookup in libgcastartup.so + minimal TFLite flatbuffer reader (schema v3 tables:
// Model, OperatorCode, SubGraph, Tensor, Buffer, Operator, *Options).  See sky71_model.h.  Copied from the RCam 8.4 replica (n84_sky_model.cpp); only the TOC entry differs.
#include "sky71_model.h"
#include <cmath>
#include <cstring>
#include <map>

namespace f71 {
namespace sky {
namespace {

// TOC entry of the model in 7.1.015 (0x28-byte entries: name ptr, data ptr, size, 2 hash words): name 0x21afea,
// data 0x1f90380, size 0x31a4b0 (the same 3 253 424-byte flatbuffer as in 8.4.167).
constexpr uint64_t kTocEntry = 0x238ae80;
constexpr const char* kModelName = "fluid_ladder_residual_bottleneck_v2_float16.tflite";

struct FB {
    const uint8_t* b; size_t n;
    bool ok = true;
    uint32_t u32(size_t o) { if (o + 4 > n) { ok = false; return 0; } uint32_t v; std::memcpy(&v, b + o, 4); return v; }
    int32_t i32(size_t o) { return (int32_t)u32(o); }
    uint16_t u16(size_t o) { if (o + 2 > n) { ok = false; return 0; } uint16_t v; std::memcpy(&v, b + o, 2); return v; }
    // table at position t: returns absolute position of field i, or 0 if absent
    size_t field(size_t t, int i) {
        const size_t vt = t - (size_t)(int64_t)i32(t);
        const uint16_t vlen = u16(vt);
        if (4 + 2 * i + 2 > vlen) return 0;
        const uint16_t off = u16(vt + 4 + 2 * i);
        return off ? t + off : 0;
    }
    size_t ref(size_t p) { return p + u32(p); }
    size_t sub(size_t t, int i) { size_t p = field(t, i); return p ? ref(p) : 0; }
    // vector: returns (start of elements, count)
    bool vec(size_t t, int i, size_t& start, uint32_t& cnt) {
        size_t p = field(t, i);
        if (!p) { start = 0; cnt = 0; return false; }
        size_t v = ref(p);
        cnt = u32(v); start = v + 4;
        return true;
    }
    std::string str(size_t t, int i) {
        size_t s; uint32_t c;
        if (!vec(t, i, s, c) || s + c > n) return std::string();
        return std::string((const char*)b + s, c);
    }
    template <class T> T scal(size_t t, int i, T dflt) {
        size_t p = field(t, i);
        if (!p || p + sizeof(T) > n) return dflt;
        T v; std::memcpy(&v, b + p, sizeof(T)); return v;
    }
    std::vector<int> ivec(size_t t, int i) {
        size_t s; uint32_t c; std::vector<int> r;
        if (!vec(t, i, s, c)) return r;
        for (uint32_t k = 0; k < c; ++k) r.push_back(i32(s + 4 * k));
        return r;
    }
    std::vector<size_t> tabvec(size_t t, int i) {
        size_t s; uint32_t c; std::vector<size_t> r;
        if (!vec(t, i, s, c)) return r;
        for (uint32_t k = 0; k < c; ++k) r.push_back(ref(s + 4 * k));
        return r;
    }
};

// IEEE binary16 -> binary32 (exact; what TFLite's DEQUANTIZE kFloat16 does)
float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {                                   // subnormal: normalise
            int e = -1;
            do { ++e; man <<= 1; } while (!(man & 0x400));
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}

enum Builtin { kAdd = 0, kConv = 3, kDepthwise = 4, kDequantize = 6, kLogistic = 14, kMaxPool = 17, kMul = 18,
               kResizeBilinear = 23, kPad = 34 };
enum TType { kF32 = 0, kF16 = 1, kI32 = 2 };

}  // namespace

bool parse_tflite(const uint8_t* buf, size_t size, Model& m, std::string& err) {
    FB fb{buf, size};
    if (size < 8 || std::memcmp(buf + 4, "TFL3", 4) != 0) { err = "sky model: not a TFLite flatbuffer"; return false; }
    const size_t root = fb.ref(0);
    m.description = fb.str(root, 3);
    std::vector<int> codes;
    for (size_t oc : fb.tabvec(root, 1)) {
        const int dep = fb.scal<int8_t>(oc, 0, 0), bc = fb.scal<int32_t>(oc, 3, 0);
        codes.push_back(bc > dep ? bc : dep);
    }
    const std::vector<size_t> subs = fb.tabvec(root, 2), bufs = fb.tabvec(root, 4);
    if (subs.size() != 1) { err = "sky model: expected one subgraph"; return false; }
    const size_t sg = subs[0];
    const std::vector<size_t> ts = fb.tabvec(sg, 0);
    m.tensors.assign(ts.size(), Tensor());
    std::vector<int> ttype(ts.size()), tbuf(ts.size());
    std::vector<std::pair<size_t, uint32_t>> tdata(ts.size(), {0, 0});
    for (size_t k = 0; k < ts.size(); ++k) {
        Tensor& t = m.tensors[k];
        t.name = fb.str(ts[k], 3);
        t.shape = fb.ivec(ts[k], 0);
        ttype[k] = fb.scal<int8_t>(ts[k], 1, 0);
        const uint32_t bi = fb.scal<uint32_t>(ts[k], 2, 0);
        if (bi < bufs.size()) {
            size_t s; uint32_t c;
            if (fb.vec(bufs[bi], 0, s, c) && c) tdata[k] = {s, c};
        }
        if (tdata[k].second) {
            t.is_const = true;
            const size_t s = tdata[k].first, c = tdata[k].second;
            if (s + c > size) { err = "sky model: buffer out of range"; return false; }
            if (ttype[k] == kF32) { t.f.resize(c / 4); std::memcpy(t.f.data(), buf + s, c); }
            else if (ttype[k] == kI32) { t.i.resize(c / 4); std::memcpy(t.i.data(), buf + s, c); }
            else if (ttype[k] == kF16) {
                t.f.resize(c / 2);
                for (size_t q = 0; q < c / 2; ++q) { uint16_t h; std::memcpy(&h, buf + s + 2 * q, 2); t.f[q] = half_to_float(h); }
            } else { err = "sky model: unsupported constant tensor type"; return false; }
        }
    }
    const std::vector<int> gin = fb.ivec(sg, 1), gout = fb.ivec(sg, 2);
    if (gin.size() != 1 || gout.size() != 1) { err = "sky model: expected 1 input / 1 output"; return false; }
    m.input = gin[0]; m.output = gout[0];
    const std::vector<size_t> ops = fb.tabvec(sg, 3);
    for (size_t oi = 0; oi < ops.size(); ++oi) {
        const size_t o = ops[oi];
        const uint32_t ci = fb.scal<uint32_t>(o, 0, 0);
        if (ci >= codes.size()) { err = "sky model: bad opcode index"; return false; }
        const int code = codes[ci];
        const std::vector<int> ins = fb.ivec(o, 1), outs = fb.ivec(o, 2);
        const size_t opt = fb.sub(o, 4);
        if (outs.size() != 1 || ins.empty()) { err = "sky model: unexpected op arity"; return false; }
        if (code == kDequantize) {             // constant float16 -> float32: fold into the output tensor
            Tensor& dst = m.tensors[outs[0]];
            const Tensor& src = m.tensors[ins[0]];
            if (!src.is_const) { err = "sky model: non-constant DEQUANTIZE"; return false; }
            dst.is_const = true; dst.f = src.f;
            continue;
        }
        Node n;
        n.tflite_index = (int)oi;
        n.in0 = ins[0]; n.in1 = ins.size() > 1 ? ins[1] : -1; n.in2 = ins.size() > 2 ? ins[2] : -1;
        n.out = outs[0];
        switch (code) {
            case kAdd: n.op = Op::Add; n.relu = opt && fb.scal<int8_t>(opt, 0, 0) == 1; break;
            case kMul: n.op = Op::Mul; n.relu = opt && fb.scal<int8_t>(opt, 0, 0) == 1; break;
            case kConv:
                n.op = Op::Conv2D;
                n.same_padding = fb.scal<int8_t>(opt, 0, 0) == 0;
                n.stride = fb.scal<int32_t>(opt, 2, 1);
                if (fb.scal<int32_t>(opt, 1, 1) != n.stride) { err = "sky model: anisotropic stride"; return false; }
                n.relu = fb.scal<int8_t>(opt, 3, 0) == 1;
                break;
            case kDepthwise:
                n.op = Op::DepthwiseConv2D;
                n.same_padding = fb.scal<int8_t>(opt, 0, 0) == 0;
                n.stride = fb.scal<int32_t>(opt, 2, 1);
                if (fb.scal<int32_t>(opt, 1, 1) != n.stride) { err = "sky model: anisotropic stride"; return false; }
                n.depth_multiplier = fb.scal<int32_t>(opt, 3, 1);
                n.relu = fb.scal<int8_t>(opt, 4, 0) == 1;
                break;
            case kMaxPool:
                n.op = Op::MaxPool2D;
                n.same_padding = fb.scal<int8_t>(opt, 0, 0) == 0;
                n.stride = fb.scal<int32_t>(opt, 2, 1);
                n.pool = fb.scal<int32_t>(opt, 4, 1);
                if (fb.scal<int32_t>(opt, 3, 1) != n.pool || fb.scal<int32_t>(opt, 1, 1) != n.stride) {
                    err = "sky model: anisotropic pool"; return false;
                }
                n.relu = fb.scal<int8_t>(opt, 5, 0) == 1;
                break;
            case kResizeBilinear:
                n.op = Op::ResizeBilinear;
                n.align_corners = opt && fb.scal<uint8_t>(opt, 2, 0) != 0;
                n.half_pixel = opt && fb.scal<uint8_t>(opt, 3, 0) != 0;
                break;
            case kPad: n.op = Op::Pad; break;
            case kLogistic: n.op = Op::Logistic; break;
            default: err = "sky model: unsupported builtin op " + std::to_string(code); return false;
        }
        // fused activations other than NONE / RELU are not used by this model
        m.nodes.push_back(n);
    }
    if (!fb.ok) { err = "sky model: flatbuffer read out of range"; return false; }
    return true;
}

bool load_model(const Lib& lib, Model& m, std::string& err) {
    const uint64_t nm = lib.reloc_ptr(kTocEntry), dat = lib.reloc_ptr(kTocEntry + 8);
    const uint64_t sz = lib.at<uint64_t>(kTocEntry + 0x10);
    std::string name;
    for (uint64_t q = nm; nm && name.size() < 200; ++q) { const char c = lib.at<char>(q); if (!c) break; name.push_back(c); }
    if (name != kModelName || !dat || sz < 8 || sz > (64u << 20)) {
        err = "sky model: TOC entry not found (expected " + std::string(kModelName) + ")";
        return false;
    }
    std::vector<uint8_t> buf(sz);
    if (!lib.read(dat, buf.data(), sz)) { err = "sky model: read failed"; return false; }
    m.file_vaddr = dat; m.file_size = sz;
    return parse_tflite(buf.data(), buf.size(), m, err);
}

}  // namespace sky
}  // namespace f71
