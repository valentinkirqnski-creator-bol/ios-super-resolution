// See tun71_finish.h.  Our own C++17; no the reference value is stored here, only code addresses and instruction shapes.
#include "tun71_finish.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <unordered_map>

#include "f71_lib.h"

namespace f71 {
namespace {

// ------------------------------------------------------------------------------------------------ addresses
constexpr uint64_t kGetTuning = 0xc02d78;      // GetTuning(const StaticMetadata&, bool, Tuning*)
constexpr uint64_t kTuningCtor = 0xc02aa4;     // Tuning::Tuning()
constexpr uint64_t kSetter = 0x12601e8;        // RawFinishParams setter (reported, not required)
constexpr uint64_t kOpNew = 0x1a814bc, kOpDelete = 0x1a8157c;
constexpr uint64_t kFrpCtor = 0xe495c4;        // mov w20, #imm at +8, str w20, [x0, #0x10] at +0x14
constexpr uint64_t kFrpBuilder = 0xe47764;     // bl kFrpCtor at +0x3c; add x1, x19, #0x190; add x0, x21, #0x20; bl kRfpCopy
constexpr uint64_t kRfpCopy = 0xc0258c;        // RawFinishParams copy-assign (FRP + 0x20 <- Tuning + 0x190)
constexpr uint64_t kFunctorCall = 0x126209c;   // the reference's default colour lambda operator()
constexpr uint64_t kTextLo = 0xb2e000, kTextHi = 0xb2e000 + 0xf61c00;

constexpr uint64_t kLibTag = 1ull << 62;
constexpr uint64_t kSentinel = 0x7fff00000000ull;
constexpr uint64_t kTunBase = 0x500000000000ull, kTunSize = 0x1000;
constexpr uint64_t kHeapBase = 0x600000000000ull, kHeapSize = 0x100000;
constexpr uint64_t kStackTop = 0x700000000000ull, kStackSize = 0x100000;
constexpr uint64_t kStaticBase = 0x510000000000ull, kStaticSize = 0x400;   // StaticMetadata
constexpr uint64_t kTlsBase = 0x520000000000ull, kTlsSize = 0x100;         // tpidr_el0 block (stack guard at +0x28)

uint32_t f2b(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
float b2f(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
uint64_t d2b(double d) { uint64_t b; std::memcpy(&b, &d, 8); return b; }
double b2d(uint64_t b) { double d; std::memcpy(&d, &b, 8); return d; }
int64_t sext(uint64_t v, int bits) { return (int64_t)(v << (64 - bits)) >> (64 - bits); }

bool fail(std::string* err, const std::string& m) { if (err) *err = m; return false; }
std::string hx(uint64_t v) { char b[32]; std::snprintf(b, sizeof b, "%#llx", (unsigned long long)v); return b; }

// ------------------------------------------------------------------------------------------------ ELF imports
// GOT slot -> symbol name of every R_AARCH64_JUMP_SLOT relocation (.rela.plt via PT_DYNAMIC)
bool plt_slots(const Lib& lib, std::unordered_map<uint64_t, std::string>* out, std::string* err) {
    if (lib.at<uint32_t>(0) != 0x464c457fu) return fail(err, "not an ELF file");
    const uint64_t phoff = lib.at<uint64_t>(0x20);
    const uint16_t phentsize = lib.at<uint16_t>(0x36), phnum = lib.at<uint16_t>(0x38);
    uint64_t dyn = 0, dynsz = 0;
    for (int i = 0; i < phnum; ++i) {
        const uint64_t p = phoff + (uint64_t)i * phentsize;
        if (lib.at<uint32_t>(p) == 2) { dyn = lib.at<uint64_t>(p + 0x10); dynsz = lib.at<uint64_t>(p + 0x28); }
    }
    if (!dyn) return fail(err, "no PT_DYNAMIC");
    uint64_t jmprel = 0, pltrelsz = 0, symtab = 0, strtab = 0;
    for (uint64_t p = dyn; p + 16 <= dyn + dynsz; p += 16) {
        const int64_t tag = lib.at<int64_t>(p);
        const uint64_t val = lib.at<uint64_t>(p + 8);
        if (tag == 23) jmprel = val;
        else if (tag == 2) pltrelsz = val;
        else if (tag == 6) symtab = val;
        else if (tag == 5) strtab = val;
        else if (tag == 0) break;
    }
    if (!jmprel || !pltrelsz || !symtab || !strtab) return fail(err, "incomplete dynamic section");
    for (uint64_t r = jmprel; r + 24 <= jmprel + pltrelsz; r += 24) {
        const uint64_t off = lib.at<uint64_t>(r), info = lib.at<uint64_t>(r + 8);
        if ((info & 0xffffffffu) != 1026) continue;   // R_AARCH64_JUMP_SLOT
        const uint32_t name = lib.at<uint32_t>(symtab + (info >> 32) * 24);
        std::string s;
        for (uint64_t a = strtab + name; s.size() < 256; ++a) {
            const char c = lib.at<char>(a);
            if (!c) break;
            s += c;
        }
        (*out)[off] = s;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ interpreter
struct Region {
    uint64_t base = 0;
    std::vector<uint8_t> b, def;
    std::vector<uint64_t> org;
};

class Interp {
public:
    explicit Interp(const Lib& lib) : lib_(lib) {
        tun_.base = kTunBase; tun_.b.assign(kTunSize, 0); tun_.def.assign(kTunSize, 0); tun_.org.assign(kTunSize, 0);
        st_.base = kStaticBase; st_.b.assign(kStaticSize, 0); st_.def.assign(kStaticSize, 1); st_.org.assign(kStaticSize, 0);
        tls_.base = kTlsBase; tls_.b.assign(kTlsSize, 0); tls_.def.assign(kTlsSize, 1); tls_.org.assign(kTlsSize, 0);
        for (int i = 0; i < 8; ++i) tls_.b[0x28 + i] = (uint8_t)(0x5a + i);   // stack guard value
        heap_.base = kHeapBase; heap_.b.assign(kHeapSize, 0); heap_.def.assign(kHeapSize, 0); heap_.org.assign(kHeapSize, 0);
        stack_.base = kStackTop - kStackSize; stack_.b.assign(kStackSize, 0); stack_.def.assign(kStackSize, 0);
        stack_.org.assign(kStackSize, 0);
        std::memset(x_, 0, sizeof x_); std::memset(xd_, 0, sizeof xd_); std::memset(xo_, 0, sizeof xo_);
        std::memset(v_, 0, sizeof v_); std::memset(vd_, 0, sizeof vd_); std::memset(vo_, 0, sizeof vo_);
        setx(31, kStackTop - 0x1000, true, 0, true);
    }
    bool init(std::string* err) { return plt_slots(lib_, &slots_, err); }

    // ---- registers (r == 31: SP when sp, else XZR)
    void setx(unsigned r, uint64_t v, bool sf, uint64_t org, bool sp = false) {
        if (r == 31 && !sp) return;
        x_[r] = sf ? v : (v & 0xffffffffull); xd_[r] = true; xo_[r] = org;
    }
    bool getx(unsigned r, bool sp, uint64_t* v) {
        if (r == 31 && !sp) { *v = 0; return true; }
        if (!xd_[r]) return bad("use of undefined x" + std::to_string(r));
        *v = x_[r];
        return true;
    }
    uint64_t xorg(unsigned r, bool sp = false) const { return (r == 31 && !sp) ? 0 : xo_[r]; }

    // ---- memory
    Region* region(uint64_t a, uint64_t n) {
        for (Region* r : {&tun_, &heap_, &stack_, &st_, &tls_})
            if (a >= r->base && a + n <= r->base + r->b.size()) return r;
        return nullptr;
    }
    bool load(uint64_t a, unsigned n, uint8_t* out, uint8_t* d, uint64_t* o) {
        if (Region* r = region(a, n)) {
            const uint64_t k = a - r->base;
            for (unsigned i = 0; i < n; ++i) { out[i] = r->b[k + i]; d[i] = r->def[k + i]; o[i] = r->org[k + i]; }
            return true;
        }
        if (a + n <= lib_.size()) {
            lib_.read(a, out, n);
            // pointer slots of .data.rel.ro / .data hold R_AARCH64_RELATIVE addends (the library is mapped at 0)
            for (uint64_t slot = a & ~7ull; slot < a + n; slot += 8) {
                const uint64_t v = lib_.reloc_ptr(slot);
                uint8_t vb[8];
                std::memcpy(vb, &v, 8);
                for (int i = 0; i < 8; ++i)
                    if (slot + i >= a && slot + i < a + n) out[slot + i - a] = vb[i];
            }
            for (unsigned i = 0; i < n; ++i) { d[i] = 1; o[i] = kLibTag | (a + i); }
            return true;
        }
        return bad("load outside the modelled memory at " + hx(a));
    }
    bool store(uint64_t a, unsigned n, const uint8_t* in, const uint8_t* d, const uint64_t* o) {
        Region* r = region(a, n);
        if (!r) return bad("store outside the modelled memory at " + hx(a));
        const uint64_t k = a - r->base;
        for (unsigned i = 0; i < n; ++i) { r->b[k + i] = in[i]; r->def[k + i] = d[i]; r->org[k + i] = o[i]; }
        return true;
    }
    bool loadx(uint64_t a, unsigned n, uint64_t* v, uint64_t* org) {
        uint8_t b[8], d[8]; uint64_t o[8];
        if (!load(a, n, b, d, o)) return false;
        for (unsigned i = 0; i < n; ++i) if (!d[i]) return bad("load of undefined bytes at " + hx(a));
        *v = 0; std::memcpy(v, b, n);
        *org = o[0];
        return true;
    }
    uint64_t alloc(uint64_t n) {
        const uint64_t a = kHeapBase + hp_;
        hp_ += (n + 15) & ~15ull;
        return hp_ <= kHeapSize ? a : 0;
    }

    // ---- run from pc until pc == stop (or a ret to kSentinel)
    bool run(uint64_t pc, uint64_t stop, uint64_t max_steps) {
        pc_ = pc;
        for (;;) {
            if (pc_ == stop || pc_ == kSentinel) return true;
            if (pc_ == watch) watch_hit = true;
            if (++steps_ > max_steps) return bad("step limit exceeded");
            if (pc_ < kTextLo || pc_ >= kTextHi || (pc_ & 3)) return bad("pc outside .text: " + hx(pc_));
            const uint32_t ins = lib_.insn(pc_);
            if (!exec(ins)) {
                if (err_.find(" at pc ") == std::string::npos) err_ += " at pc " + hx(pc_) + " (insn " + hx(ins) + ")";
                return false;
            }
        }
    }
    const std::string& error() const { return err_; }
    uint64_t steps() const { return steps_; }
    Region& tun() { return tun_; }
    Region& stat() { return st_; }
    std::vector<std::pair<uint64_t, std::string>> calls;   // (call site, import name) of modelled imports
    uint64_t watch = 0;                                     // address whose execution sets watch_hit
    bool watch_hit = false;

private:
    bool bad(const std::string& m) { if (err_.empty()) err_ = m; return false; }

    // condition evaluation on NZCV
    bool cond(unsigned c) const {
        bool r;
        switch (c >> 1) {
            case 0: r = Z; break;
            case 1: r = C; break;
            case 2: r = N; break;
            case 3: r = V; break;
            case 4: r = C && !Z; break;
            case 5: r = N == V; break;
            case 6: r = (N == V) && !Z; break;
            default: r = true; break;
        }
        if ((c & 1) && c != 15) r = !r;
        return r;
    }
    bool flags_ok() { return fd_ ? true : bad("use of undefined flags"); }

    uint64_t addsub(uint64_t a, uint64_t b, bool sub, bool sf, bool setflags) {
        const uint64_t mask = sf ? ~0ull : 0xffffffffull;
        a &= mask; b &= mask;
        if (sub) b = (~b) & mask;
        const uint64_t cin = sub ? 1 : 0;
        uint64_t r;
        bool carry;
        if (sf) {
            const unsigned __int128 s = (unsigned __int128)a + b + cin;
            r = (uint64_t)s; carry = (s >> 64) != 0;
        } else {
            const uint64_t s = a + b + cin;
            r = s & mask; carry = (s >> 32) != 0;
        }
        if (setflags) {
            const int bits = sf ? 64 : 32;
            const bool sa = (a >> (bits - 1)) & 1, sb = (b >> (bits - 1)) & 1, sr = (r >> (bits - 1)) & 1;
            N = sr; Z = r == 0; C = carry; V = (sa == sb) && (sr != sa); fd_ = true;
        }
        return r;
    }
    static uint64_t shiftv(uint64_t v, unsigned type, unsigned amt, bool sf) {
        const unsigned w = sf ? 64 : 32;
        const uint64_t mask = sf ? ~0ull : 0xffffffffull;
        v &= mask;
        amt %= w;
        switch (type) {
            case 0: return (v << amt) & mask;
            case 1: return v >> amt;
            case 2: return (uint64_t)(sf ? ((int64_t)v >> amt) : (uint64_t)(uint32_t)((int32_t)(uint32_t)v >> amt)) & mask;
            default: return amt ? (((v >> amt) | (v << (w - amt))) & mask) : v;
        }
    }
    static bool decode_bitmask(unsigned n, unsigned immr, unsigned imms, bool sf, uint64_t* out) {
        const unsigned comb = (n << 6) | ((~imms) & 63);
        int len = 6;
        while (len >= 0 && !((comb >> len) & 1)) --len;
        if (len < 1) return false;
        const unsigned esize = 1u << len, levels = esize - 1, s = imms & levels, r = immr & levels;
        if (s == levels) return false;
        const uint64_t emask = esize == 64 ? ~0ull : ((1ull << esize) - 1);
        uint64_t welem = (s + 1 >= 64) ? ~0ull : ((1ull << (s + 1)) - 1);
        if (r) welem = ((welem >> r) | (welem << (esize - r))) & emask;
        uint64_t o = 0;
        for (unsigned i = 0; i < 64; i += esize) o |= welem << i;
        *out = sf ? o : (o & 0xffffffffull);
        return true;
    }
    // ---- vector registers
    void setv(unsigned r, const uint8_t* b, unsigned n, const uint8_t* d, const uint64_t* o) {
        for (unsigned i = 0; i < 16; ++i) {
            v_[r][i] = i < n ? b[i] : 0;
            vd_[r][i] = i < n ? d[i] : 1;
            vo_[r][i] = i < n ? o[i] : 0;
        }
    }
    bool vdef(unsigned r, unsigned n) {
        for (unsigned i = 0; i < n; ++i) if (!vd_[r][i]) return bad("use of undefined v" + std::to_string(r));
        return true;
    }
    void setfp(unsigned r, uint64_t bits, unsigned n, uint64_t org) {
        uint8_t b[8], d[8]; uint64_t o[8];
        std::memcpy(b, &bits, 8);
        for (int i = 0; i < 8; ++i) { d[i] = 1; o[i] = org; }
        setv(r, b, n, d, o);
    }
    uint64_t fpbits(unsigned r, unsigned n) const { uint64_t b = 0; std::memcpy(&b, v_[r], n); return b; }

    static uint64_t vfp_expand(unsigned imm8, bool dbl) {
        const uint64_t sign = imm8 >> 7, b6 = (imm8 >> 6) & 1, low = imm8 & 0x3f;
        if (!dbl) {
            const uint32_t exp = ((b6 ^ 1) << 7) | (b6 ? 0x7c : 0) | ((low >> 4) & 3);
            return (sign << 31) | ((uint64_t)exp << 23) | ((low & 0xf) << 19);
        }
        const uint64_t exp = ((b6 ^ 1) << 10) | (b6 ? 0x3fc : 0) | ((low >> 4) & 3);
        return (sign << 63) | (exp << 52) | ((low & 0xf) << 48);
    }

    template <class T> static T fmaxnm(T a, T b) {
        if (std::isnan(a) && !std::isnan(b)) return b;
        if (std::isnan(b) && !std::isnan(a)) return a;
        if (a == 0 && b == 0) return std::signbit(a) ? b : a;
        return a > b ? a : b;
    }
    template <class T> static T fminnm(T a, T b) {
        if (std::isnan(a) && !std::isnan(b)) return b;
        if (std::isnan(b) && !std::isnan(a)) return a;
        if (a == 0 && b == 0) return std::signbit(a) ? a : b;
        return a < b ? a : b;
    }
    template <class T> void fcmp(T a, T b) {
        fd_ = true;
        if (std::isnan(a) || std::isnan(b)) { N = false; Z = false; C = true; V = true; }
        else if (a == b) { N = false; Z = true; C = true; V = false; }
        else if (a < b) { N = true; Z = false; C = false; V = false; }
        else { N = false; Z = false; C = true; V = false; }
    }

    // PLT stub: adrp x16, P; ldr x17, [x16, #o]; add x16, x16, #o; br x17
    bool is_plt_stub(uint64_t t) const {
        const uint32_t i0 = lib_.insn(t), i1 = lib_.insn(t + 4), i2 = lib_.insn(t + 8), i3 = lib_.insn(t + 12);
        return (i0 & 0x9f00001f) == 0x90000010 && (i1 & 0xffc003ff) == 0xf9400211 &&
               (i2 & 0xffc003ff) == 0x91000210 && i3 == 0xd61f0220;
    }
    // ---- calls
    bool call(uint64_t target, uint64_t ret) {
        if (target == kOpNew) {
            uint64_t n;
            if (!getx(0, false, &n)) return false;
            const uint64_t a = alloc(n ? n : 1);
            if (!a) return bad("heap exhausted");
            setx(0, a, true, pc_);
            calls.push_back({pc_, "operator new"});
            pc_ = ret;
            return true;
        }
        if (target == kOpDelete) { calls.push_back({pc_, "operator delete"}); pc_ = ret; return true; }
        if (is_plt_stub(target)) {
            const uint64_t slot = lib_.adrp_target(target, target + 4);
            auto it = slots_.find(slot);
            if (it == slots_.end()) return bad("PLT stub " + hx(target) + " without a JUMP_SLOT relocation");
            const std::string& nm = it->second;
            calls.push_back({pc_, nm});
            if (nm == "memcpy" || nm == "memmove" || nm == "memset") {
                uint64_t d, s, n;
                if (!getx(0, false, &d) || !getx(1, false, &s) || !getx(2, false, &n)) return false;
                if (n > (1u << 20)) return bad(nm + " too large");
                std::vector<uint8_t> b(n), df(n);
                std::vector<uint64_t> o(n);
                if (nm == "memset") {
                    for (uint64_t i = 0; i < n; ++i) { b[i] = (uint8_t)s; df[i] = 1; o[i] = pc_; }
                } else if (n && !load(s, (unsigned)n, b.data(), df.data(), o.data())) {
                    return false;
                }
                if (n && !store(d, (unsigned)n, b.data(), df.data(), o.data())) return false;
                setx(0, d, true, pc_);
            } else if (nm == "memcmp") {
                uint64_t p, q, n;
                if (!getx(0, false, &p) || !getx(1, false, &q) || !getx(2, false, &n)) return false;
                int r = 0;
                for (uint64_t i = 0; i < n && !r; ++i) {
                    uint64_t x, y;
                    if (!loadx(p + i, 1, &x, &org_) || !loadx(q + i, 1, &y, &org_)) return false;
                    r = (int)x - (int)y;
                }
                setx(0, (uint64_t)(int64_t)r, false, pc_);
            } else if (nm == "strlen") {
                uint64_t p, c = 1, n = 0;
                if (!getx(0, false, &p)) return false;
                for (; n < 4096; ++n) { if (!loadx(p + n, 1, &c, &org_)) return false; if (!c) break; }
                if (c) return bad("strlen: unterminated string");
                setx(0, n, true, pc_);
            } else if (nm == "snprintf") {
                if (!snprintf_stub()) return false;
            } else if (nm == "nextafterf") {
                if (!vdef(0, 4) || !vdef(1, 4)) return false;
                const float r = std::nextafterf(b2f((uint32_t)fpbits(0, 4)), b2f((uint32_t)fpbits(1, 4)));
                setfp(0, f2b(r), 4, pc_);
            } else if (nm == "__android_log_print") {
                return bad("the library logs an error (__android_log_print): device not supported by GetTuning?");
            } else {
                return bad("call of unmodelled import " + nm);
            }
            pc_ = ret;
            return true;
        }
        if (target < kTextLo || target >= kTextHi) return bad("call outside .text: " + hx(target));
        setx(30, ret, true, pc_);
        pc_ = target;
        return true;
    }

    // snprintf(dst, n, fmt, ...) for integer conversions (%[0][width][l]d/u/x/c) and %s from x3..x7
    bool snprintf_stub() {
        uint64_t dst, cap, fmt;
        if (!getx(0, false, &dst) || !getx(1, false, &cap) || !getx(2, false, &fmt)) return false;
        std::string f, o;
        for (uint64_t i = 0; i < 1024; ++i) {
            uint64_t c;
            if (!loadx(fmt + i, 1, &c, &org_)) return false;
            if (!c) break;
            f += (char)c;
        }
        unsigned arg = 3;
        for (size_t i = 0; i < f.size(); ++i) {
            if (f[i] != '%') { o += f[i]; continue; }
            if (++i >= f.size()) return bad("snprintf: bad format");
            if (f[i] == '%') { o += '%'; continue; }
            std::string spec = "%";
            while (i < f.size() && std::strchr("0-+ #", f[i])) spec += f[i++];
            while (i < f.size() && f[i] >= '0' && f[i] <= '9') spec += f[i++];
            bool lng = false;
            while (i < f.size() && f[i] == 'l') { lng = true; ++i; }
            if (i >= f.size() || !std::strchr("duxXcs", f[i])) return bad("snprintf: unsupported conversion in '" + f + "'");
            if (arg > 7) return bad("snprintf: too many arguments");
            uint64_t v;
            if (!getx(arg++, false, &v)) return false;
            char buf[128];
            const char cv = f[i];
            if (cv == 's') {
                std::string t;
                for (uint64_t k = 0; k < 1024; ++k) {
                    uint64_t c;
                    if (!loadx(v + k, 1, &c, &org_)) return false;
                    if (!c) break;
                    t += (char)c;
                }
                std::snprintf(buf, sizeof buf, (spec + "s").c_str(), t.c_str());
            } else if (cv == 'c') {
                std::snprintf(buf, sizeof buf, (spec + "c").c_str(), (int)(v & 0xff));
            } else if (cv == 'd') {
                std::snprintf(buf, sizeof buf, (spec + "lld").c_str(), lng ? (long long)v : (long long)(int32_t)v);
            } else {
                std::snprintf(buf, sizeof buf, (spec + "ll" + cv).c_str(),
                              lng ? (unsigned long long)v : (unsigned long long)(uint32_t)v);
            }
            o += buf;
        }
        if (cap) {
            const size_t n = std::min<size_t>(o.size(), (size_t)cap - 1);
            std::vector<uint8_t> b(o.begin(), o.begin() + n), d(n + 1, 1);
            b.push_back(0);
            std::vector<uint64_t> og(n + 1, pc_);
            if (!store(dst, (unsigned)(n + 1), b.data(), d.data(), og.data())) return false;
        }
        setx(0, o.size(), false, pc_);
        return true;
    }

    // ---- loads / stores of a register (gp or vector) of n bytes
    bool ld_reg(bool vec, unsigned rt, uint64_t a, unsigned n, int sx, bool sf) {
        uint8_t b[16], d[16]; uint64_t o[16];
        if (!load(a, n, b, d, o)) return false;
        if (vec) { setv(rt, b, n, d, o); return true; }
        for (unsigned i = 0; i < n; ++i) if (!d[i]) {
            // undefined bytes may be loaded only into a register that is never used: mark it undefined
            if (rt != 31) { xd_[rt] = false; xo_[rt] = 0; }
            return true;
        }
        uint64_t v = 0; std::memcpy(&v, b, n);
        if (sx) v = (uint64_t)sext(v, 8 * n);
        setx(rt, v, sf, o[0]);
        return true;
    }
    bool st_reg(bool vec, unsigned rt, uint64_t a, unsigned n) {
        uint8_t b[16], d[16]; uint64_t o[16];
        if (vec) {
            std::memcpy(b, v_[rt], n);
            for (unsigned i = 0; i < n; ++i) { d[i] = vd_[rt][i]; o[i] = vo_[rt][i]; }
        } else {
            uint64_t v = 0;
            const bool def = (rt == 31) || xd_[rt];
            if (def) getx(rt, false, &v);
            std::memcpy(b, &v, 8);
            for (unsigned i = 0; i < n; ++i) { d[i] = def; o[i] = rt == 31 ? pc_ : xorg(rt); }
        }
        return store(a, n, b, d, o);
    }

    bool exec(uint32_t ins) {
        const uint64_t pc = pc_;
        const unsigned rd = ins & 31, rn = (ins >> 5) & 31, rm = (ins >> 16) & 31;
        const bool sf = (ins >> 31) & 1;
        uint64_t a, b;
        // ---------------- branches
        if ((ins & 0x7c000000) == 0x14000000) {
            const uint64_t t = pc + (uint64_t)(sext(ins & 0x3ffffff, 26) * 4);
            if (ins >> 31) return call(t, pc + 4);
            // tail call into a modelled import / operator delete
            if (t == kOpDelete || t == kOpNew || is_plt_stub(t)) {
                uint64_t ret;
                if (!getx(30, false, &ret)) return false;
                return call(t, ret);
            }
            pc_ = t; return true;
        }
        if ((ins & 0xff000010) == 0x54000000) {
            if (!flags_ok()) return false;
            pc_ = cond(ins & 15) ? pc + (uint64_t)(sext((ins >> 5) & 0x7ffff, 19) * 4) : pc + 4;
            return true;
        }
        if ((ins & 0x7e000000) == 0x34000000) {
            if (!getx(rd, false, &a)) return false;
            if (!sf) a &= 0xffffffffull;
            const bool nz = (ins >> 24) & 1;
            pc_ = ((a == 0) != nz) ? pc + (uint64_t)(sext((ins >> 5) & 0x7ffff, 19) * 4) : pc + 4;
            return true;
        }
        if ((ins & 0x7e000000) == 0x36000000) {
            if (!getx(rd, false, &a)) return false;
            const unsigned bit = ((ins >> 31) << 5) | ((ins >> 19) & 31);
            const bool nz = (ins >> 24) & 1;
            pc_ = ((((a >> bit) & 1) != 0) == nz) ? pc + (uint64_t)(sext((ins >> 5) & 0x3fff, 14) * 4) : pc + 4;
            return true;
        }
        if ((ins & 0xfffffc1f) == 0xd61f0000 || (ins & 0xfffffc1f) == 0xd63f0000 || (ins & 0xfffffc1f) == 0xd65f0000) {
            if (!getx(rn, false, &a)) return false;
            if ((ins & 0xfffffc1f) == 0xd63f0000) return call(a, pc + 4);
            pc_ = a; return true;
        }
        // ---------------- data processing (immediate)
        if ((ins & 0x1f000000) == 0x10000000) {   // ADR / ADRP
            const int64_t imm = sext((((ins >> 5) & 0x7ffff) << 2) | ((ins >> 29) & 3), 21);
            const uint64_t v = (ins >> 31) ? ((pc & ~0xfffull) + (uint64_t)(imm << 12)) : pc + (uint64_t)imm;
            setx(rd, v, true, pc);
            return next();
        }
        if ((ins & 0x1f000000) == 0x11000000) {   // ADD/SUB immediate
            const bool sub = (ins >> 30) & 1, s = (ins >> 29) & 1;
            if ((ins >> 23) & 1) return bad("bad add/sub imm");
            uint64_t imm = (ins >> 10) & 0xfff;
            if ((ins >> 22) & 1) imm <<= 12;
            if (!getx(rn, true, &a)) return false;
            const uint64_t r = addsub(a, imm, sub, sf, s);
            setx(rd, r, sf, pc, !s);
            return next();
        }
        if ((ins & 0x1f800000) == 0x12000000) {   // logical immediate
            const unsigned opc = (ins >> 29) & 3;
            uint64_t imm;
            if (!decode_bitmask((ins >> 22) & 1, (ins >> 16) & 63, (ins >> 10) & 63, sf, &imm))
                return bad("bad bitmask");
            if (!sf && ((ins >> 22) & 1)) return bad("bad logical imm");
            if (!getx(rn, false, &a)) return false;
            uint64_t r = opc == 1 ? (a | imm) : opc == 2 ? (a ^ imm) : (a & imm);
            if (!sf) r &= 0xffffffffull;
            if (opc == 3) { N = (r >> (sf ? 63 : 31)) & 1; Z = r == 0; C = false; V = false; fd_ = true; }
            setx(rd, r, sf, pc, opc != 3);
            return next();
        }
        if ((ins & 0x1f800000) == 0x12800000) {   // move wide
            const unsigned opc = (ins >> 29) & 3, hw = (ins >> 21) & 3;
            const uint64_t imm = (uint64_t)((ins >> 5) & 0xffff) << (16 * hw);
            if (opc == 1 || (!sf && hw > 1)) return bad("bad move wide");
            if (opc == 0) setx(rd, ~imm, sf, pc);
            else if (opc == 2) setx(rd, imm, sf, pc);
            else {
                if (!getx(rd, false, &a)) return false;
                setx(rd, (a & ~(0xffffull << (16 * hw))) | imm, sf, pc);
            }
            return next();
        }
        if ((ins & 0x1f800000) == 0x13000000) {   // bitfield
            const unsigned opc = (ins >> 29) & 3, r = (ins >> 16) & 63, s = (ins >> 10) & 63;
            const unsigned w = sf ? 64 : 32;
            if (opc == 3 || ((ins >> 22) & 1) != (unsigned)sf || r >= w || s >= w) return bad("bad bitfield");
            if (!getx(rn, false, &a)) return false;
            if (!sf) a &= 0xffffffffull;
            auto mask = [](unsigned n) { return n >= 64 ? ~0ull : ((1ull << n) - 1); };
            uint64_t dst = 0;
            if (opc == 1) { if (!getx(rd, false, &dst)) return false; }
            uint64_t res;
            if (s >= r) {
                const unsigned width = s - r + 1;
                uint64_t field = (a >> r) & mask(width);
                if (opc == 0) res = (uint64_t)sext(field, width);
                else if (opc == 2) res = field;
                else res = (dst & ~mask(width)) | field;
            } else {
                const unsigned width = s + 1, pos = w - r;
                uint64_t field = (a & mask(width)) << pos;
                if (opc == 0) res = (uint64_t)sext(field, pos + width);
                else if (opc == 2) res = field;
                else res = (dst & ~(mask(width) << pos)) | field;
            }
            setx(rd, res, sf, pc);
            return next();
        }
        // ---------------- data processing (register)
        if ((ins & 0x1f000000) == 0x0a000000) {   // logical shifted register
            const unsigned opc = (ins >> 29) & 3;
            if (!getx(rn, false, &a) || !getx(rm, false, &b)) return false;
            b = shiftv(b, (ins >> 22) & 3, (ins >> 10) & 63, sf);
            if ((ins >> 21) & 1) b = ~b;
            uint64_t r = opc == 1 ? (a | b) : opc == 2 ? (a ^ b) : (a & b);
            if (!sf) r &= 0xffffffffull;
            if (opc == 3) { N = (r >> (sf ? 63 : 31)) & 1; Z = r == 0; C = false; V = false; fd_ = true; }
            // mov xd, xm keeps the origin of xm
            const uint64_t org = (opc == 1 && rn == 31 && !((ins >> 21) & 1) && ((ins >> 10) & 63) == 0) ? xorg(rm) : pc;
            setx(rd, r, sf, org);
            return next();
        }
        if ((ins & 0x1f200000) == 0x0b000000) {   // add/sub shifted register
            const bool sub = (ins >> 30) & 1, s = (ins >> 29) & 1;
            if (!getx(rn, false, &a) || !getx(rm, false, &b)) return false;
            b = shiftv(b, (ins >> 22) & 3, (ins >> 10) & 63, sf);
            setx(rd, addsub(a, b, sub, sf, s), sf, pc);
            return next();
        }
        if ((ins & 0x1f200000) == 0x0b200000) {   // add/sub extended register
            const bool sub = (ins >> 30) & 1, s = (ins >> 29) & 1;
            const unsigned opt = (ins >> 13) & 7, sh = (ins >> 10) & 7;
            if (!getx(rn, true, &a) || !getx(rm, false, &b)) return false;
            switch (opt) {
                case 0: b &= 0xff; break;
                case 1: b &= 0xffff; break;
                case 2: b &= 0xffffffffull; break;
                case 4: b = (uint64_t)(int8_t)b; break;
                case 5: b = (uint64_t)(int16_t)b; break;
                case 6: b = (uint64_t)(int32_t)b; break;
                default: break;
            }
            b <<= sh;
            setx(rd, addsub(a, b, sub, sf, s), sf, pc, !s);
            return next();
        }
        if ((ins & 0x1fe00000) == 0x1a800000) {   // conditional select
            if (!flags_ok() || !getx(rn, false, &a) || !getx(rm, false, &b)) return false;
            const unsigned op = (ins >> 30) & 1, op2 = (ins >> 10) & 3;
            if (op2 > 1 || ((ins >> 29) & 1)) return bad("bad csel");
            uint64_t r;
            if (cond((ins >> 12) & 15)) r = a;
            else if (!op && !op2) r = b;
            else if (!op && op2) r = b + 1;
            else if (op && !op2) r = ~b;
            else r = (uint64_t)(-(int64_t)b);
            setx(rd, r, sf, pc);
            return next();
        }
        if ((ins & 0x1fe00800) == 0x1a400000 || (ins & 0x1fe00800) == 0x1a400800) {   // CCMP / CCMN
            if (!flags_ok() || !getx(rn, false, &a)) return false;
            if ((ins >> 11) & 1) b = rm; else if (!getx(rm, false, &b)) return false;
            if (cond((ins >> 12) & 15)) addsub(a, b, (ins >> 30) & 1, sf, true);
            else { const unsigned f = ins & 15; N = f & 8; Z = f & 4; C = f & 2; V = f & 1; fd_ = true; }
            return next();
        }
        if ((ins & 0x1f000000) == 0x1b000000) {   // 3-source
            const unsigned op31 = (ins >> 21) & 7, ra = (ins >> 10) & 31;
            const bool o0 = (ins >> 15) & 1;
            uint64_t c;
            if (!getx(rn, false, &a) || !getx(rm, false, &b) || !getx(ra, false, &c)) return false;
            uint64_t r;
            if (op31 == 0) r = o0 ? c - a * b : c + a * b;
            else if (op31 == 1 && sf) r = o0 ? c - (uint64_t)((int64_t)(int32_t)a * (int64_t)(int32_t)b)
                                             : c + (uint64_t)((int64_t)(int32_t)a * (int64_t)(int32_t)b);
            else if (op31 == 5 && sf) r = o0 ? c - (a & 0xffffffffull) * (b & 0xffffffffull)
                                             : c + (a & 0xffffffffull) * (b & 0xffffffffull);
            else if (op31 == 2 && sf) r = (uint64_t)(((__int128)(int64_t)a * (int64_t)b) >> 64);
            else if (op31 == 6 && sf) r = (uint64_t)(((unsigned __int128)a * b) >> 64);
            else return bad("bad 3-source");
            setx(rd, r, sf, pc);
            return next();
        }
        if ((ins & 0x5fe00000) == 0x1ac00000) {   // 2-source
            const unsigned op = (ins >> 10) & 63;
            if (!getx(rn, false, &a) || !getx(rm, false, &b)) return false;
            const uint64_t mask = sf ? ~0ull : 0xffffffffull;
            a &= mask; b &= mask;
            uint64_t r;
            if (op == 2) r = b ? a / b : 0;
            else if (op == 3) {
                if (!b) r = 0;
                else if (sf) r = (uint64_t)((int64_t)a / (int64_t)b);
                else r = (uint64_t)(uint32_t)((int32_t)a / (int32_t)b);
            } else if (op >= 8 && op <= 11) r = shiftv(a, op - 8, (unsigned)b, sf);
            else return bad("bad 2-source");
            setx(rd, r, sf, pc);
            return next();
        }
        // ---------------- loads / stores
        if ((ins & 0x3b000000) == 0x18000000) {   // LDR literal
            const unsigned opc = ins >> 30;
            const bool vec = (ins >> 26) & 1;
            const uint64_t addr = pc + (uint64_t)(sext((ins >> 5) & 0x7ffff, 19) * 4);
            if (vec) return ld_reg(true, rd, addr, 4u << opc, 0, true) && next();
            if (opc == 3) return next();   // prfm
            return ld_reg(false, rd, addr, opc == 0 ? 4 : 8, opc == 2, opc != 0) && next();
        }
        if ((ins & 0x3a000000) == 0x28000000) {   // load/store pair
            const unsigned opc = ins >> 30, mode = (ins >> 23) & 3;
            const bool vec = (ins >> 26) & 1, ld = (ins >> 22) & 1;
            const unsigned rt2 = (ins >> 10) & 31;
            unsigned n;
            bool sx = false;
            if (vec) { if (opc == 3) return bad("bad ldp"); n = 4u << opc; }
            else if (opc == 0) n = 4;
            else if (opc == 2) n = 8;
            else if (opc == 1 && ld) { n = 4; sx = true; }
            else return bad("bad ldp");
            if (!getx(rn, true, &a)) return false;
            const int64_t off = sext((ins >> 15) & 0x7f, 7) * n;
            const uint64_t addr = (mode == 1) ? a : a + (uint64_t)off;
            const bool sfx = n == 8 || sx;
            if (ld) {
                if (!ld_reg(vec, rd, addr, n, sx, sfx) || !ld_reg(vec, rt2, addr + n, n, sx, sfx)) return false;
            } else {
                if (!st_reg(vec, rd, addr, n) || !st_reg(vec, rt2, addr + n, n)) return false;
            }
            if (mode == 1 || mode == 3) setx(rn, a + (uint64_t)off, true, xorg(rn, true), true);
            return next();
        }
        if ((ins & 0x3b000000) == 0x39000000 || (ins & 0x3b200000) == 0x38000000 ||
            (ins & 0x3b200c00) == 0x38200800) {   // single register
            const unsigned size = ins >> 30, opc = (ins >> 22) & 3;
            const bool vec = (ins >> 26) & 1;
            unsigned n;
            bool ld, sx = false, sfx;
            if (vec) {
                const unsigned scale = size | ((opc & 2) << 1);
                if (scale > 4) return bad("bad simd ldr/str");
                n = 1u << scale; ld = opc & 1; sfx = true;
            } else {
                n = 1u << size;
                if (opc == 0) { ld = false; sfx = size == 3; }
                else if (opc == 1) { ld = true; sfx = size == 3; }
                else if (opc == 2) { if (size == 3) return next(); ld = true; sx = true; sfx = true; }
                else { if (size >= 2) return bad("bad ldrs"); ld = true; sx = true; sfx = false; }
            }
            if (!getx(rn, true, &a)) return false;
            uint64_t addr, wb = 0;
            bool writeback = false;
            if ((ins & 0x3b000000) == 0x39000000) {
                addr = a + (((ins >> 10) & 0xfff) * n);
            } else if ((ins & 0x3b200c00) == 0x38200800) {
                const unsigned opt = (ins >> 13) & 7;
                const bool s = (ins >> 12) & 1;
                if (!getx(rm, false, &b)) return false;
                if (opt == 2) b &= 0xffffffffull;
                else if (opt == 6) b = (uint64_t)(int64_t)(int32_t)b;
                else if (opt != 3 && opt != 7) return bad("bad register offset");
                unsigned sh = 0;
                if (s) { sh = 0; while ((1u << sh) < n) ++sh; }
                addr = a + (b << sh);
            } else {
                const int64_t imm = sext((ins >> 12) & 0x1ff, 9);
                const unsigned m = (ins >> 10) & 3;
                if (m == 2) return bad("unprivileged ldr/str");
                if (m == 0) addr = a + (uint64_t)imm;
                else if (m == 1) { addr = a; wb = a + (uint64_t)imm; writeback = true; }
                else { addr = a + (uint64_t)imm; wb = addr; writeback = true; }
            }
            if (ld) { if (!ld_reg(vec, rd, addr, n, sx, sfx)) return false; }
            else if (!st_reg(vec, rd, addr, n)) return false;
            if (writeback) setx(rn, wb, true, xorg(rn, true), true);
            return next();
        }
        // ---------------- floating point / SIMD
        if ((ins & 0xff201fe0) == 0x1e201000) {   // FMOV scalar immediate
            const unsigned type = (ins >> 22) & 3;
            if (type > 1) return bad("bad fmov imm");
            setfp(rd, vfp_expand((ins >> 13) & 0xff, type == 1), type == 1 ? 8 : 4, pc);
            return next();
        }
        if ((ins & 0x5f20fc00) == 0x1e200000) {   // FP <-> integer
            const unsigned type = (ins >> 22) & 3, rmode = (ins >> 19) & 3, opcode = (ins >> 16) & 7;
            if (type > 1) return bad("bad fp/int type");
            const unsigned fn = type == 1 ? 8 : 4;
            if (rmode == 0 && (opcode == 6 || opcode == 7)) {   // FMOV gp <-> fp
                if ((unsigned)sf != type) return bad("bad fmov gp/fp");
                if (opcode == 7) {
                    if (!getx(rn, false, &a)) return false;
                    setfp(rd, a, fn, rn == 31 ? pc : xorg(rn));
                } else {
                    if (!vdef(rn, fn)) return false;
                    setx(rd, fpbits(rn, fn), sf, vo_[rn][0]);
                }
                return next();
            }
            if (rmode == 0 && (opcode == 2 || opcode == 3)) {   // SCVTF / UCVTF
                if (!getx(rn, false, &a)) return false;
                if (!sf) a &= 0xffffffffull;
                if (type == 0) {
                    const float f = opcode == 2 ? (sf ? (float)(int64_t)a : (float)(int32_t)a) : (float)a;
                    setfp(rd, f2b(f), 4, pc);
                } else {
                    const double f = opcode == 2 ? (sf ? (double)(int64_t)a : (double)(int32_t)a) : (double)a;
                    setfp(rd, d2b(f), 8, pc);
                }
                return next();
            }
            if (rmode == 3 && (opcode == 0 || opcode == 1)) {   // FCVTZS / FCVTZU
                if (!vdef(rn, fn)) return false;
                const double f = type == 0 ? (double)b2f((uint32_t)fpbits(rn, 4)) : b2d(fpbits(rn, 8));
                const double t = std::trunc(f);
                uint64_t r;
                if (opcode == 0) {
                    const double lo = sf ? -9223372036854775808.0 : -2147483648.0;
                    const double hi = sf ? 9223372036854775808.0 : 2147483648.0;
                    int64_t q;
                    if (std::isnan(t)) q = 0;
                    else if (t < lo) q = sf ? INT64_MIN : INT32_MIN;
                    else if (t >= hi) q = sf ? INT64_MAX : INT32_MAX;
                    else q = (int64_t)t;
                    r = (uint64_t)q;
                } else {
                    const double hi = sf ? 18446744073709551616.0 : 4294967296.0;
                    if (std::isnan(t) || t <= 0) r = 0;
                    else if (t >= hi) r = sf ? ~0ull : 0xffffffffull;
                    else r = (uint64_t)t;
                }
                setx(rd, r, sf, pc);
                return next();
            }
            return bad("unhandled fp/int conversion");
        }
        if ((ins & 0xff207c00) == 0x1e204000) {   // FP 1-source
            const unsigned type = (ins >> 22) & 3, op = (ins >> 15) & 63;
            if (type > 1) return bad("bad fp1 type");
            const unsigned fn = type == 1 ? 8 : 4;
            if (!vdef(rn, fn)) return false;
            if (op == 0) {   // FMOV register: keeps origin
                uint8_t bb[16], dd[16]; uint64_t oo[16];
                std::memcpy(bb, v_[rn], 16); std::memcpy(dd, vd_[rn], 16); std::memcpy(oo, vo_[rn], sizeof oo);
                setv(rd, bb, fn, dd, oo);
                return next();
            }
            if (type == 0) {
                const float f = b2f((uint32_t)fpbits(rn, 4));
                float r;
                if (op == 1) r = std::fabs(f); else if (op == 2) r = -f; else if (op == 3) r = std::sqrt(f);
                else if (op == 5) { setfp(rd, d2b((double)f), 8, pc); return next(); }
                else return bad("bad fp1 op");
                setfp(rd, f2b(r), 4, pc);
            } else {
                const double f = b2d(fpbits(rn, 8));
                double r;
                if (op == 1) r = std::fabs(f); else if (op == 2) r = -f; else if (op == 3) r = std::sqrt(f);
                else if (op == 4) { setfp(rd, f2b((float)f), 4, pc); return next(); }
                else return bad("bad fp1 op");
                setfp(rd, d2b(r), 8, pc);
            }
            return next();
        }
        if ((ins & 0xff200c00) == 0x1e200800) {   // FP 2-source
            const unsigned type = (ins >> 22) & 3, op = (ins >> 12) & 15;
            if (type > 1 || op > 8) return bad("bad fp2");
            const unsigned fn = type == 1 ? 8 : 4;
            if (!vdef(rn, fn) || !vdef(rm, fn)) return false;
            if (type == 0) {
                const float x = b2f((uint32_t)fpbits(rn, 4)), y = b2f((uint32_t)fpbits(rm, 4));
                float r;
                switch (op) {
                    case 0: r = x * y; break;
                    case 1: r = x / y; break;
                    case 2: r = x + y; break;
                    case 3: r = x - y; break;
                    case 6: r = fmaxnm(x, y); break;
                    case 7: r = fminnm(x, y); break;
                    case 8: r = -(x * y); break;
                    default: return bad("fmax/fmin not modelled");
                }
                setfp(rd, f2b(r), 4, pc);
            } else {
                const double x = b2d(fpbits(rn, 8)), y = b2d(fpbits(rm, 8));
                double r;
                switch (op) {
                    case 0: r = x * y; break;
                    case 1: r = x / y; break;
                    case 2: r = x + y; break;
                    case 3: r = x - y; break;
                    case 6: r = fmaxnm(x, y); break;
                    case 7: r = fminnm(x, y); break;
                    case 8: r = -(x * y); break;
                    default: return bad("fmax/fmin not modelled");
                }
                setfp(rd, d2b(r), 8, pc);
            }
            return next();
        }
        if ((ins & 0xff20fc07) == 0x1e202000) {   // FCMP / FCMPE
            const unsigned type = (ins >> 22) & 3;
            const bool zero = (ins >> 3) & 1;
            if (type > 1) return bad("bad fcmp");
            const unsigned fn = type == 1 ? 8 : 4;
            if (!vdef(rn, fn) || (!zero && !vdef(rm, fn))) return false;
            if (type == 0) fcmp(b2f((uint32_t)fpbits(rn, 4)), zero ? 0.0f : b2f((uint32_t)fpbits(rm, 4)));
            else fcmp(b2d(fpbits(rn, 8)), zero ? 0.0 : b2d(fpbits(rm, 8)));
            return next();
        }
        if ((ins & 0xff200c00) == 0x1e200c00) {   // FCSEL
            const unsigned type = (ins >> 22) & 3;
            if (type > 1) return bad("bad fcsel");
            const unsigned fn = type == 1 ? 8 : 4;
            if (!flags_ok()) return false;
            const unsigned src = cond((ins >> 12) & 15) ? rn : rm;
            if (!vdef(src, fn)) return false;
            uint8_t bb[16], dd[16]; uint64_t oo[16];
            std::memcpy(bb, v_[src], 16); std::memcpy(dd, vd_[src], 16); std::memcpy(oo, vo_[src], sizeof oo);
            setv(rd, bb, fn, dd, oo);
            return next();
        }
        if ((ins & 0x9ff80400) == 0x0f000400) {   // SIMD modified immediate
            const bool q = (ins >> 30) & 1, op = (ins >> 29) & 1;
            const unsigned cmode = (ins >> 12) & 15;
            const unsigned imm8 = (((ins >> 16) & 7) << 5) | ((ins >> 5) & 31);
            uint64_t imm64;
            bool orrbic = false;
            switch (cmode >> 1) {
                case 0: case 1: case 2: case 3: {
                    const uint64_t v32 = (uint64_t)imm8 << (8 * (cmode >> 1));
                    imm64 = v32 | (v32 << 32); orrbic = cmode & 1; break;
                }
                case 4: case 5: {
                    const uint64_t v16 = (uint64_t)imm8 << (8 * ((cmode >> 1) & 1));
                    imm64 = v16 | (v16 << 16) | (v16 << 32) | (v16 << 48); orrbic = cmode & 1; break;
                }
                case 6: {
                    const uint64_t v32 = (cmode & 1) ? (((uint64_t)imm8 << 16) | 0xffff) : (((uint64_t)imm8 << 8) | 0xff);
                    imm64 = v32 | (v32 << 32); break;
                }
                default:
                    if (cmode == 14 && !op) { imm64 = 0; for (int i = 0; i < 8; ++i) imm64 |= (uint64_t)imm8 << (8 * i); }
                    else if (cmode == 14) { imm64 = 0; for (int i = 0; i < 8; ++i) if ((imm8 >> i) & 1) imm64 |= 0xffull << (8 * i); }
                    else if (!op) { const uint64_t v32 = vfp_expand(imm8, false); imm64 = v32 | (v32 << 32); }
                    else { if (!q) return bad("bad fmov .2d"); imm64 = vfp_expand(imm8, true); }
                    break;
            }
            uint8_t bb[16], dd[16]; uint64_t oo[16];
            const unsigned n = q ? 16 : 8;
            if (orrbic) {
                if (!vdef(rd, n)) return false;
                for (unsigned i = 0; i < n; ++i) {
                    const uint8_t m = (uint8_t)(imm64 >> (8 * (i & 7)));
                    bb[i] = op ? (v_[rd][i] & ~m) : (v_[rd][i] | m); dd[i] = 1; oo[i] = pc;
                }
            } else {
                const uint64_t val = (op && cmode != 14 && cmode != 15) ? ~imm64 : imm64;
                for (unsigned i = 0; i < n; ++i) { bb[i] = (uint8_t)(val >> (8 * (i & 7))); dd[i] = 1; oo[i] = pc; }
            }
            setv(rd, bb, n, dd, oo);
            return next();
        }
        if ((ins & 0xbfe0fc00) == 0x0ea01c00) {   // ORR (vector) / MOV v.16b
            const unsigned n = ((ins >> 30) & 1) ? 16 : 8;
            uint8_t bb[16], dd[16]; uint64_t oo[16];
            for (unsigned i = 0; i < n; ++i) {
                bb[i] = v_[rn][i] | v_[rm][i];
                dd[i] = vd_[rn][i] && vd_[rm][i];
                oo[i] = rn == rm ? vo_[rn][i] : pc;
            }
            setv(rd, bb, n, dd, oo);
            return next();
        }
        if ((ins & 0xffe0fc00) == 0x4e001c00 || (ins & 0xffe0fc00) == 0x0e001c00) {   // INS (general)
            const unsigned imm5 = (ins >> 16) & 31;
            unsigned sz = 0;
            while (sz < 4 && !((imm5 >> sz) & 1)) ++sz;
            if (sz == 4) return bad("bad ins");
            const unsigned idx = imm5 >> (sz + 1), n = 1u << sz;
            if (!getx(rn, false, &a)) return false;
            for (unsigned i = 0; i < n; ++i) {
                v_[rd][idx * n + i] = (uint8_t)(a >> (8 * i)); vd_[rd][idx * n + i] = 1; vo_[rd][idx * n + i] = xorg(rn);
            }
            return next();
        }
        if ((ins & 0xffe08400) == 0x6e000400) {   // INS (element)
            const unsigned imm5 = (ins >> 16) & 31, imm4 = (ins >> 11) & 15;
            unsigned sz = 0;
            while (sz < 4 && !((imm5 >> sz) & 1)) ++sz;
            if (sz == 4) return bad("bad ins elem");
            const unsigned di = imm5 >> (sz + 1), si = imm4 >> sz, n = 1u << sz;
            for (unsigned i = 0; i < n; ++i) {
                v_[rd][di * n + i] = v_[rn][si * n + i]; vd_[rd][di * n + i] = vd_[rn][si * n + i];
                vo_[rd][di * n + i] = vo_[rn][si * n + i];
            }
            return next();
        }
        if ((ins & 0xbfe0fc00) == 0x0e003c00) {   // UMOV / mov w, v.s[i]
            const unsigned imm5 = (ins >> 16) & 31;
            unsigned sz = 0;
            while (sz < 4 && !((imm5 >> sz) & 1)) ++sz;
            if (sz == 4) return bad("bad umov");
            const unsigned idx = imm5 >> (sz + 1), n = 1u << sz;
            if (!vdef(rn, 16)) return false;
            uint64_t r = 0;
            std::memcpy(&r, &v_[rn][idx * n], n);
            setx(rd, r, (ins >> 30) & 1, vo_[rn][idx * n]);
            return next();
        }
        if ((ins & 0xffffffe0) == 0xd53bd040) {   // mrs xT, tpidr_el0
            setx(rd, kTlsBase, true, pc);
            return next();
        }
        return bad("unhandled instruction");
    }
    bool next() { pc_ += 4; return true; }

    const Lib& lib_;
    std::unordered_map<uint64_t, std::string> slots_;
    Region tun_, heap_, stack_, st_, tls_;
    uint64_t hp_ = 0;
    uint64_t x_[32]; bool xd_[32]; uint64_t xo_[32];
    uint8_t v_[32][16]; uint8_t vd_[32][16]; uint64_t vo_[32][16];
    bool N = false, Z = false, C = false, V = false, fd_ = false;
    uint64_t pc_ = 0, steps_ = 0, org_ = 0;
    std::string err_;

public:
    // helpers for the driver
    void set_reg(unsigned r, uint64_t v) { setx(r, v, true, 0, r == 31); }
    uint64_t reg(unsigned r) const { return x_[r]; }
    bool read_mem(uint64_t a, unsigned n, uint8_t* out, uint8_t* d, uint64_t* o) { return load(a, n, out, d, o); }
};


// ------------------------------------------------------------------------------------------------ pattern checks
bool is_bl(uint32_t w, uint64_t at, uint64_t to) {
    return (w & 0xfc000000) == 0x94000000 && at + (uint64_t)(sext(w & 0x3ffffff, 26) * 4) == to;
}
uint64_t br_target(uint32_t w, uint64_t at) { return at + (uint64_t)(sext(w & 0x3ffffff, 26) * 4); }
// mov wD, #imm (MOVZ, or ORR-immediate from wzr); returns false if neither
bool mov_w_imm(uint32_t w, unsigned* rd, uint32_t* v) {
    *rd = w & 31;
    if ((w & 0xff800000) == 0x52800000) { *v = ((w >> 5) & 0xffff) << (16 * ((w >> 21) & 3)); return true; }
    if ((w & 0xffc00000) == 0x32000000 && ((w >> 5) & 31) == 31) {
        const unsigned immr = (w >> 16) & 63, imms = (w >> 10) & 63;
        const unsigned comb = (~imms) & 63;
        int len = 5;
        while (len >= 0 && !((comb >> len) & 1)) --len;
        if (len < 1) return false;
        const unsigned esize = 1u << len, levels = esize - 1, s = imms & levels, r = immr & levels;
        if (s == levels) return false;
        uint64_t welem = (1ull << (s + 1)) - 1;
        const uint64_t emask = esize == 64 ? ~0ull : ((1ull << esize) - 1);
        if (r) welem = ((welem >> r) | (welem << (esize - r))) & emask;
        uint64_t o = 0;
        for (unsigned i = 0; i < 32; i += esize) o |= welem << i;
        *v = (uint32_t)o;
        return true;
    }
    return false;
}
// str wT, [xN, #off] (32-bit, unsigned offset)
bool is_str_w(uint32_t w, unsigned rt, unsigned rn, uint32_t off) {
    return (w & 0xffc00000) == 0xb9000000 && (w & 31) == rt && ((w >> 5) & 31) == rn && ((w >> 10) & 0xfff) * 4 == off;
}
// instruction classes that write general register Rd (used to check that nothing intervenes)
bool writes_gp(uint32_t w, unsigned r) {
    const bool cls = (w & 0x1f000000) == 0x11000000 || (w & 0x1f800000) == 0x12800000 ||
                     (w & 0x1f000000) == 0x10000000 || (w & 0x1f000000) == 0x0a000000 ||
                     (w & 0x1f800000) == 0x12000000 || (w & 0x1f800000) == 0x13000000 ||
                     (w & 0x1f000000) == 0x0b000000 || (w & 0x1fe00000) == 0x1a800000 ||
                     ((w & 0x3b000000) == 0x39000000 && ((w >> 22) & 3) != 0) ||
                     ((w & 0x3b200000) == 0x38000000 && ((w >> 22) & 3) != 0) ||
                     ((w & 0x3a000000) == 0x28000000 && ((w >> 22) & 1) && (((w >> 10) & 31) == r)) ||
                     (w & 0xfff00000) == 0xd5300000 || (w & 0x7c000000) == 0x14000000;
    return cls && (w & 31) == r;
}

bool verify_op_new_delete(const Lib& lib, const std::unordered_map<uint64_t, std::string>& slots, std::string* err) {
    // operator new 0x1a814bc: ... bl malloc at +0x20 (new-handler loop); operator delete 0x1a8157c: b free
    auto plt_name = [&](uint64_t t) -> std::string {
        auto it = slots.find(lib.adrp_target(t, t + 4));
        return it == slots.end() ? std::string() : it->second;
    };
    const uint32_t wn = lib.insn(kOpNew + 0x20);
    if ((wn & 0xfc000000) != 0x94000000 || plt_name(br_target(wn, kOpNew + 0x20)) != "malloc")
        return fail(err, "operator new " + hx(kOpNew) + " does not call malloc");
    const uint32_t wd = lib.insn(kOpDelete);
    if ((wd & 0xfc000000) != 0x14000000 || plt_name(br_target(wd, kOpDelete)) != "free")
        return fail(err, "operator delete " + hx(kOpDelete) + " does not branch to free");
    return true;
}

void put_short_string(Region& r, uint64_t off, const std::string& s) {   // libc++ short std::string
    r.b[off] = (uint8_t)(s.size() << 1);
    for (size_t i = 0; i < s.size(); ++i) r.b[off + 1 + i] = (uint8_t)s[i];
}

}  // namespace

bool decode_finish_tuning(const Lib& lib, FinishTuning* out, std::string* err, const std::string& device,
                          const std::string& make, int sensor_id) {
    *out = FinishTuning();
    std::unordered_map<uint64_t, std::string> slots;
    if (!plt_slots(lib, &slots, err)) return false;
    if (!verify_op_new_delete(lib, slots, err)) return false;
    if (device.size() > 22 || make.size() > 22) return fail(err, "device / make string too long");

    // ---- Tuning ctor 0xc02aa4(tun); GetTuning 0xc02d78(&static, 1, tun) in the interpreter
    Interp in(lib);
    if (!in.init(err)) return false;
    Region& st = in.stat();   // StaticMetadata as night71.py builds it: zeros, make / model / device, sensor id
    put_short_string(st, 0x00, make);
    put_short_string(st, 0x30, device);
    std::memcpy(&st.b[0x60], &sensor_id, 4);
    const uint64_t sp0 = kStackTop - 0x1000;
    in.set_reg(31, sp0);
    in.set_reg(0, kTunBase);
    in.set_reg(30, kSentinel);
    if (!in.run(kTuningCtor, kSentinel, 4000000)) return fail(err, "Tuning ctor interpretation: " + in.error());
    in.watch = kSetter;
    in.set_reg(31, sp0);
    in.set_reg(0, kStaticBase);
    in.set_reg(1, 1);
    in.set_reg(2, kTunBase);
    in.set_reg(30, kSentinel);
    if (!in.run(kGetTuning, kSentinel, 4000000)) return fail(err, "GetTuning interpretation: " + in.error());
    if (!(in.reg(0) & 1)) return fail(err, "GetTuning returned false for device '" + device + "'");
    out->steps = in.steps();
    if (in.watch_hit) out->setter = kSetter;

    // ---- RawFinishParams = Tuning + 0x190
    Region& t = in.tun();
    auto written = [&](uint64_t off, unsigned n) {
        for (unsigned i = 0; i < n; ++i) if (!t.def[off + i]) return false;
        return true;
    };
    for (int k = 0; k < 7; ++k) {
        const uint64_t off = 0x190 + (uint64_t)(kFinishTuningVecOff[k] - 0x20);
        if (!written(off, 24)) return fail(err, "vector FRP+" + hx(kFinishTuningVecOff[k]) + " undefined");
        uint64_t b, e, c;
        std::memcpy(&b, &t.b[off], 8); std::memcpy(&e, &t.b[off + 8], 8); std::memcpy(&c, &t.b[off + 16], 8);
        std::vector<float>& v = *const_cast<std::vector<float>*>(finish_tuning_vec(*out, k));
        out->origin[k].clear();
        if (!b && !e && !c) { v.clear(); continue; }
        if (b < kHeapBase || e < b || c < e || c > kHeapBase + kHeapSize || (e - b) % 4)
            return fail(err, "vector FRP+" + hx(kFinishTuningVecOff[k]) + " has a bad buffer");
        const unsigned n = (unsigned)(e - b);
        std::vector<uint8_t> bytes(n), d(n);
        std::vector<uint64_t> o(n);
        if (n && !in.read_mem(b, n, bytes.data(), d.data(), o.data())) return fail(err, in.error());
        for (unsigned i = 0; i < n; ++i)
            if (!d[i]) return fail(err, "vector FRP+" + hx(kFinishTuningVecOff[k]) + " has undefined bytes");
        v.resize(n / 4);
        if (n) std::memcpy(v.data(), bytes.data(), n);
        out->origin[k].resize(n / 4);
        for (unsigned i = 0; i < n / 4; ++i) out->origin[k][i] = o[4 * i];
    }
    if (!written(0x270, 8) || !written(0x2b0, 4) || !written(0x240, 8) || !written(0x260, 8))
        return fail(err, "RawFinishParams scalars undefined");
    std::memcpy(&out->sat_lo, &t.b[0x270], 4);
    std::memcpy(&out->sat_hi, &t.b[0x274], 4);
    std::memcpy(&out->frp_140, &t.b[0x2b0], 4);
    {   // colour functor: std::function at Tuning+0x240 (FRP+0xd0) with __f_ (Tuning+0x260) -> inline storage
        uint64_t f, vt;
        std::memcpy(&f, &t.b[0x260], 8);
        std::memcpy(&vt, &t.b[0x240], 8);
        if (f == kTunBase + 0x240) {
            out->color_functor_vtable = vt;
            out->default_color_functor = lib.reloc_ptr(vt + 0x30) == kFunctorCall;
        }
    }
    // the whole RawFinishParams with pointers made position independent (vector pointers -> element counts,
    // pointers into the Tuning -> offsets from the Tuning)
    out->rfp_bytes.assign(t.b.begin() + 0x190, t.b.begin() + 0x2c0);
    out->rfp_defined.assign(t.def.begin() + 0x190, t.def.begin() + 0x2c0);
    for (int k = 0; k < 7; ++k) {
        const size_t off = (size_t)(kFinishTuningVecOff[k] - 0x20);
        const uint64_t n = finish_tuning_vec(*out, k)->size();
        for (int j = 0; j < 3; ++j) std::memcpy(&out->rfp_bytes[off + 8 * j], &n, 8);
    }
    for (size_t off = 0; off + 8 <= out->rfp_bytes.size(); off += 8) {
        uint64_t p;
        std::memcpy(&p, &out->rfp_bytes[off], 8);
        if (p >= kTunBase && p < kTunBase + kTunSize) { p -= kTunBase; std::memcpy(&out->rfp_bytes[off], &p, 8); }
        else if (p >= kHeapBase && p < kHeapBase + kHeapSize)
            return fail(err, "RawFinishParams+" + hx(off) + " holds an unexpected heap pointer");
    }

    // ---- FRP+0x10 (outside GetTuning): FRP builder 0xe47764 -> bl FRP ctor 0xe495c4 (x0 = FRP):
    //      +0x8 mov w20, #imm; +0xc mov x19, x0; +0x10 stp xzr, xzr, [x0]; +0x14 str w20, [x0, #0x10]
    {
        if (!is_bl(lib.insn(kFrpBuilder + 0x3c), kFrpBuilder + 0x3c, kFrpCtor) ||
            lib.insn(kFrpBuilder + 0x40) != 0x91064261 /* add x1, x19, #0x190 */ ||
            lib.insn(kFrpBuilder + 0x44) != 0x910082a0 /* add x0, x21, #0x20 */ ||
            !is_bl(lib.insn(kFrpBuilder + 0x48), kFrpBuilder + 0x48, kRfpCopy))
            return fail(err, "FRP builder " + hx(kFrpBuilder) + " does not match (ctor call / RawFinishParams copy)");
        unsigned r;
        uint32_t v;
        if (!mov_w_imm(lib.insn(kFrpCtor + 8), &r, &v) || r != 20 || !is_str_w(lib.insn(kFrpCtor + 0x14), 20, 0, 0x10))
            return fail(err, "FRP ctor " + hx(kFrpCtor) + ": no mov w20, #imm / str w20, [x0, #0x10]");
        for (uint64_t a = kFrpCtor; a < kFrpCtor + 0x14; a += 4)
            if (a != kFrpCtor + 8 && (writes_gp(lib.insn(a), 20) || writes_gp(lib.insn(a), 0)))
                return fail(err, "FRP ctor: w20 / x0 redefined before the store at " + hx(a));
        std::memcpy(&out->revert_scale, &v, 4);
    }
    return true;
}

}  // namespace f71
