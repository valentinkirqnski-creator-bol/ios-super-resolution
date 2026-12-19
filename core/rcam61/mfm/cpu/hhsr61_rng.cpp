// hhsr61_rng.cpp - numpy's Generator(MT19937(seed)).standard_normal, value for value: the Handheld MFSR merge's noise
// LUT draws (hhsr61.h; MIT, see core/rcam61/mfm/LICENSE-handheld-mfsr).
//
// numpy (BSD-3-Clause): SeedSequence (bit_generator.pyx) -> 624 state words -> MT19937 with key[0] = 0x80000000 and
// the read position at 623 (_mt19937.pyx), next_uint64 = two 32-bit outputs, next_double = 53 bits from two outputs,
// and the 256-layer ziggurat of distributions.c (tables: hhsr61_zig_tables.h).
#include "hhsr61.h"

#include <cmath>
#include <cstring>

#include "hhsr61_zig_tables.h"

namespace mfm61 {
namespace hh61 {
namespace {

constexpr uint32_t kInitA = 0x43b0d7e5u, kMultA = 0x931e8875u, kInitB = 0x8b51f9ddu, kMultB = 0x58f38dedu;
constexpr uint32_t kMixL = 0xca01f9ddu, kMixR = 0x4973f715u;
constexpr int kPool = 4;

uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
    value ^= hash_const;
    hash_const *= kMultA;
    value *= hash_const;
    value ^= value >> 16;
    return value;
}
uint32_t mix(uint32_t x, uint32_t y) {
    uint32_t r = kMixL * x - kMixR * y;
    r ^= r >> 16;
    return r;
}

struct Mt {
    uint32_t key[624];
    int pos = 0;
    void gen() {
        constexpr int N = 624, M = 397;
        constexpr uint32_t A = 0x9908b0dfu, U = 0x80000000u, L = 0x7fffffffu;
        int i = 0;
        uint32_t y;
        for (; i < N - M; ++i) {
            y = (key[i] & U) | (key[i + 1] & L);
            key[i] = key[i + M] ^ (y >> 1) ^ ((0u - (y & 1u)) & A);
        }
        for (; i < N - 1; ++i) {
            y = (key[i] & U) | (key[i + 1] & L);
            key[i] = key[i + (M - N)] ^ (y >> 1) ^ ((0u - (y & 1u)) & A);
        }
        y = (key[N - 1] & U) | (key[0] & L);
        key[N - 1] = key[M - 1] ^ (y >> 1) ^ ((0u - (y & 1u)) & A);
        pos = 0;
    }
    uint32_t next32() {
        if (pos == 624) gen();
        uint32_t y = key[pos++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
    uint64_t next64() {
        const uint64_t hi = next32();
        return (hi << 32) | next32();
    }
    double next_double() {
        const int32_t a = (int32_t)(next32() >> 5), b = (int32_t)(next32() >> 6);
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }
};

double bits_d(uint64_t u) {
    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

}  // namespace

void numpy_standard_normal(uint32_t seed, size_t n, double* out) {
    // SeedSequence(seed): entropy = the seed's 32-bit words (0 -> [0]), pool of 4 words.
    uint32_t entropy[2];
    int ne = 0;
    {
        uint64_t s = seed;
        if (s == 0) entropy[ne++] = 0;
        while (s > 0) { entropy[ne++] = (uint32_t)(s & 0xffffffffu); s >>= 32; }
    }
    uint32_t pool[kPool];
    uint32_t hc = kInitA;
    for (int i = 0; i < kPool; ++i) pool[i] = hashmix(i < ne ? entropy[i] : 0u, hc);
    for (int s = 0; s < kPool; ++s)
        for (int d = 0; d < kPool; ++d)
            if (s != d) pool[d] = mix(pool[d], hashmix(pool[s], hc));
    for (int s = kPool; s < ne; ++s)
        for (int d = 0; d < kPool; ++d) pool[d] = mix(pool[d], hashmix(entropy[s], hc));
    // generate_state(624, uint32)
    Mt mt;
    uint32_t hb = kInitB;
    for (int i = 0; i < 624; ++i) {
        uint32_t v = pool[i % kPool];
        v ^= hb;
        hb *= kMultB;
        v *= hb;
        v ^= v >> 16;
        mt.key[i] = v;
    }
    mt.key[0] = 0x80000000u;
    mt.pos = 623;

    const double r = bits_d(hh61_zig_r_bits), inv_r = bits_d(hh61_zig_inv_r_bits);
    for (size_t k = 0; k < n; ++k) {
        double res;
        for (;;) {
            uint64_t rr = mt.next64();
            const int idx = (int)(rr & 0xff);
            rr >>= 8;
            const int sign = (int)(rr & 0x1);
            const uint64_t rabs = (rr >> 1) & 0x000fffffffffffffull;
            double x = (double)rabs * bits_d(hh61_zig_wi_bits[idx]);
            if (sign & 0x1) x = -x;
            if (rabs < hh61_zig_ki[idx]) { res = x; break; }
            if (idx == 0) {
                bool done = false;
                for (;;) {
                    const double xx = -inv_r * std::log1p(-mt.next_double());
                    const double yy = -std::log1p(-mt.next_double());
                    if (yy + yy > xx * xx) {
                        res = ((rabs >> 8) & 0x1) ? -(r + xx) : r + xx;
                        done = true;
                        break;
                    }
                }
                if (done) break;
            } else {
                const double fi0 = bits_d(hh61_zig_fi_bits[idx - 1]), fi1 = bits_d(hh61_zig_fi_bits[idx]);
                if (((fi0 - fi1) * mt.next_double() + fi1) < std::exp(-0.5 * x * x)) { res = x; break; }
            }
        }
        out[k] = res;
    }
}

}  // namespace hh61
}  // namespace mfm61
