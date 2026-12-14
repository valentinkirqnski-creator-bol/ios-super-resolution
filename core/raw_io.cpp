#include "raw_io.h"
#include "devnoise.h"
#include "parallel.h"
#include <random>
#include <cmath>
#include <algorithm>
#include <memory>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cstdint>

#ifdef HAVE_LIBRAW
// LibRaw pulls in <windows.h> on Windows, which defines min/max macros that
// clash with std::min/std::max. Suppress them before the include.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <libraw/libraw.h>
#endif

namespace hhsr {

// RCam robustness (core/rob63s): the DNG tags RCam 6.3 MFM takes from a frame, as the 6.3 engine's reader
// (core/rcam63/mfm/cpu/rawio.cpp) reads them: EXIF ExposureTime (0x829A, RATIONAL) as num / den in double, EXIF
// ISOSpeedRatings (0x8827, SHORT) and AsShotNeutral (0xC628, 3 RATIONALs) as num / den. LibRaw keeps only floats.
// Walks IFD0, its SubIFDs (330), the EXIF IFD (34665) and the IFD chain, IFD0 first; II and MM.
struct DngRcamTags {
    double exp_s = 0.0;
    int iso = 0;
    double neutral[3] = {0.0, 0.0, 0.0};
    bool has_exp = false, has_iso = false, has_neutral = false;
    // EXIF DateTimeOriginal (0x9003) / SubsecTimeOriginal (0x9291), ASCII: the frame's capture time (frame selection,
    // core/rcam63_frame_select)
    std::string datetime, subsec;
};
static bool read_dng_rcam_tags(const std::string& path, DngRcamTags& t) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[8];
    if (std::fread(hdr, 1, 8, f) != 8) { std::fclose(f); return false; }
    const bool le = (hdr[0] == 'I' && hdr[1] == 'I');
    if (!le && !(hdr[0] == 'M' && hdr[1] == 'M')) { std::fclose(f); return false; }
    auto u16 = [&](const uint8_t* p) -> uint32_t {
        return le ? (uint32_t)(p[0] | (p[1] << 8)) : (uint32_t)((p[0] << 8) | p[1]);
    };
    auto u32 = [&](const uint8_t* p) -> uint32_t {
        return le ? (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24)
                  : ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
    };
    std::vector<uint32_t> queue{u32(hdr + 4)}, visited;
    for (size_t qi = 0; qi < queue.size() && qi < 64; ++qi) {
        const uint32_t off = queue[qi];
        if (off == 0 || std::find(visited.begin(), visited.end(), off) != visited.end()) continue;
        visited.push_back(off);
        uint8_t nb[2];
        if (std::fseek(f, (long)off, SEEK_SET) != 0 || std::fread(nb, 1, 2, f) != 2) continue;
        const uint32_t nent = u16(nb);
        if (nent == 0 || nent > 1024) continue;
        std::vector<uint8_t> ents((size_t)nent * 12u);
        if (std::fread(ents.data(), 12, nent, f) != nent) continue;
        uint8_t nx[4];
        if (std::fread(nx, 1, 4, f) == 4 && u32(nx)) queue.push_back(u32(nx));
        for (uint32_t i = 0; i < nent; ++i) {
            const uint8_t* e = ents.data() + (size_t)i * 12u;
            const uint32_t tag = u16(e), typ = u16(e + 2), cnt = u32(e + 4), val = u32(e + 8);
            if (tag == 34665 && cnt >= 1) queue.push_back(val);
            if (tag == 330 && typ == 4 && cnt >= 1) {
                if (cnt == 1) queue.push_back(val);
                else {
                    std::vector<uint8_t> b((size_t)cnt * 4u);
                    if (std::fseek(f, (long)val, SEEK_SET) == 0 && std::fread(b.data(), 4, cnt, f) == cnt)
                        for (uint32_t j = 0; j < cnt; ++j) queue.push_back(u32(b.data() + (size_t)j * 4u));
                }
            }
            if (tag == 0x829A && typ == 5 && cnt == 1 && !t.has_exp) {
                uint8_t r[8];
                if (std::fseek(f, (long)val, SEEK_SET) == 0 && std::fread(r, 1, 8, f) == 8 && u32(r + 4) != 0) {
                    t.exp_s = (double)u32(r) / (double)u32(r + 4);
                    t.has_exp = t.exp_s > 0.0;
                }
            }
            if ((tag == 0x9003 || tag == 0x9291) && typ == 2 && cnt >= 1 && cnt <= 64) {
                std::string& dst = tag == 0x9003 ? t.datetime : t.subsec;
                if (dst.empty()) {
                    char b[64] = {0};
                    if (cnt <= 4) std::memcpy(b, e + 8, cnt);
                    else {
                        const long here = std::ftell(f);
                        if (std::fseek(f, (long)val, SEEK_SET) != 0 || std::fread(b, 1, cnt, f) != cnt) b[0] = 0;
                        std::fseek(f, here, SEEK_SET);
                    }
                    b[63] = 0;
                    size_t len = 0;
                    while (len < cnt && len < 63 && b[len]) ++len;
                    dst.assign(b, len);
                }
            }
            if (tag == 0x8827 && typ == 3 && cnt >= 1 && !t.has_iso) {   // SHORT, first value inline
                t.iso = (int)u16(e + 8);
                t.has_iso = t.iso > 0;
            }
            if (tag == 0xC628 && typ == 5 && cnt == 3 && !t.has_neutral) {
                uint8_t r[24];
                if (std::fseek(f, (long)val, SEEK_SET) == 0 && std::fread(r, 1, 24, f) == 24) {
                    bool ok = true;
                    for (int c = 0; c < 3; ++c) {
                        const uint32_t den = u32(r + 8 * c + 4);
                        if (den == 0) { ok = false; break; }
                        t.neutral[c] = (double)u32(r + 8 * c) / (double)den;
                        ok = ok && t.neutral[c] > 0.0;
                    }
                    t.has_neutral = ok;
                }
            }
        }
    }
    std::fclose(f);
    return t.has_exp || t.has_iso || t.has_neutral;
}

bool read_exif_exposure_iso(const std::string& path, double* exp_s, int* iso) {
    DngRcamTags t;
    if (!read_dng_rcam_tags(path, t)) return false;
    if (exp_s) *exp_s = t.has_exp ? t.exp_s : 0.0;
    if (iso) *iso = t.has_iso ? t.iso : 0;
    return t.has_exp && t.has_iso;
}

bool read_exif_capture_time_ns(const std::string& path, int64_t* ns) {
    DngRcamTags t;
    if (!read_dng_rcam_tags(path, t) || t.datetime.size() < 19) return false;
    int Y = 0, M = 0, D = 0, h = 0, m = 0, sec = 0;
    if (std::sscanf(t.datetime.c_str(), "%d:%d:%d %d:%d:%d", &Y, &M, &D, &h, &m, &sec) != 6) return false;
    // days from 1970-01-01 (proleptic Gregorian; no time zone: only differences within a burst are used)
    const int y = Y - (M <= 2 ? 1 : 0);
    const int era = (y >= 0 ? y : y - 399) / 400;
    const int yoe = y - era * 400;
    const int doy = (153 * (M + (M > 2 ? -3 : 9)) + 2) / 5 + D - 1;
    const int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const int64_t days = (int64_t)era * 146097 + doe - 719468;
    int64_t v = ((days * 24 + h) * 60 + m) * 60 + sec;
    v *= 1000000000ll;
    int64_t frac = 0, scale = 100000000ll;
    for (char c : t.subsec) {
        if (c < '0' || c > '9') break;
        if (scale > 0) { frac += (int64_t)(c - '0') * scale; scale /= 10; }
    }
    if (ns) *ns = v + frac;
    return true;
}

std::vector<Image> synth_burst(int h, int w, int n, unsigned seed) {
    // Ensure even dimensions for the Bayer quads.
    h &= ~1; w &= ~1;
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.f, 0.01f);
    std::uniform_real_distribution<float> jitter(-1.5f, 1.5f);

    // Build a clean high-frequency "scene" (slanted edges + rings) at 0..1.
    auto scene = [&](float y, float x) {
        float v = 0.5f + 0.4f * std::sin(0.20f * (x + y)) * std::cos(0.13f * (x - y));
        v += 0.15f * ((int)(x * 0.25f) % 2 == 0 ? 1.f : -1.f);
        return clampf(v, 0.f, 1.f);
    };

    // Default RGGB CFA.
    auto cfa_gain = [](int y, int x) {
        // Slight per-channel gain to make demosaicking visible.
        int c = (y & 1) == 0 ? ((x & 1) == 0 ? 0 : 1) : ((x & 1) == 0 ? 1 : 2);
        return c == 0 ? 0.9f : (c == 2 ? 0.8f : 1.0f);
    };

    std::vector<Image> burst;
    burst.reserve(n);
    for (int k = 0; k < n; ++k) {
        float sy = (k == 0) ? 0.f : jitter(rng);
        float sx = (k == 0) ? 0.f : jitter(rng);
        Image img(h, w, 1);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                img.at(y, x) = clampf(scene(y + sy, x + sx) * cfa_gain(y, x) + noise(rng), 0.f, 1.f);
        burst.push_back(std::move(img));
    }
    return burst;
}

#ifdef HAVE_LIBRAW

// DNG NoiseProfile tag 0xC761 (DOUBLE). Python: tags['Image Tag 0xC761'].
// Returns per-channel values [R, G, B] WITHOUT averaging, preserving per-channel differences.
// Walks IFD0 + SubIFDs (330) + IFD chain. Supports II (LE) and MM (BE) — Apple
// ProRAW/DNG is often MM; old LE-only path silently fell back to Pixel α/β.
// alpha_rgb and beta_rgb are output arrays of 3 floats each.
static bool try_read_dng_noise_profile(const std::string& path, float alpha_rgb[3], float beta_rgb[3]) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[8];
    if (std::fread(hdr, 1, 8, f) != 8) { std::fclose(f); return false; }
    const bool le = (hdr[0] == 'I' && hdr[1] == 'I');
    const bool be = (hdr[0] == 'M' && hdr[1] == 'M');
    if (!le && !be) { std::fclose(f); return false; }

    auto u16 = [&](const uint8_t* p) -> uint16_t {
        return le ? (uint16_t)(p[0] | (p[1] << 8))
                  : (uint16_t)((p[0] << 8) | p[1]);
    };
    auto u32 = [&](const uint8_t* p) -> uint32_t {
        return le ? (uint32_t)(p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24))
                  : (uint32_t)((p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]);
    };
    auto rd16 = [&](uint16_t& v) -> bool {
        uint8_t b[2];
        if (std::fread(b, 1, 2, f) != 2) return false;
        v = u16(b);
        return true;
    };
    auto rd32 = [&](uint32_t& v) -> bool {
        uint8_t b[4];
        if (std::fread(b, 1, 4, f) != 4) return false;
        v = u32(b);
        return true;
    };

    uint32_t ifd0 = u32(hdr + 4);

    auto parse_noise_at = [&](uint32_t data_off, uint32_t cnt, float a_out[3], float b_out[3]) -> bool {
        if (cnt < 2 || (cnt % 2u) != 0) return false;
        std::vector<uint8_t> bytes((size_t)cnt * 8u);
        if (std::fseek(f, (long)data_off, SEEK_SET) != 0) return false;
        if (std::fread(bytes.data(), 8, cnt, f) != cnt) return false;
        const uint32_t nplanes = cnt / 2u;
        // Read per-channel noise values [R, G, B]. If fewer than 3 planes,
        // replicate the available value to all three channels.
        // The DNG NoiseProfile describes the sensor BEFORE white balance multiplication.
        // White balance scaling will be applied in noise_wb_gain(); store the raw values.
        for (int c = 0; c < 3; ++c) {
            uint32_t src_plane = (c < (int)nplanes) ? c : (nplanes - 1);
            for (int k = 0; k < 2; ++k) {
                uint8_t raw8[8];
                const uint8_t* src = bytes.data() + (size_t)(2 * src_plane + (uint32_t)k) * 8u;
                if (le) {
                    std::memcpy(raw8, src, 8);
                } else {
                    for (int i = 0; i < 8; ++i) raw8[i] = src[7 - i];
                }
                double d;
                std::memcpy(&d, raw8, 8);
                if (k == 0) a_out[c] = (float)d; else b_out[c] = (float)d;
            }
        }
        bool ok = true;
        for (int c = 0; c < 3; ++c) {
            if (!(a_out[c] > 0.f && std::isfinite(a_out[c]) && std::isfinite(b_out[c])))
                ok = false;
        }
        return ok;
    };

    auto scan_ifd = [&](uint32_t off, float a_out[3], float b_out[3],
                        std::vector<uint32_t>& subifds, uint32_t& next_ifd) -> bool {
        next_ifd = 0;
        if (off == 0) return false;
        if (std::fseek(f, (long)off, SEEK_SET) != 0) return false;
        uint16_t nent = 0;
        if (!rd16(nent) || nent == 0 || nent > 512) return false;
        bool found = false;
        for (uint16_t i = 0; i < nent; ++i) {
            uint8_t e[12];
            if (std::fread(e, 1, 12, f) != 12) return false;
            const uint16_t tag = u16(e + 0);
            const uint16_t typ = u16(e + 2);
            const uint32_t cnt = u32(e + 4);
            const uint32_t val = u32(e + 8);
            const long ent_end = (long)off + 2 + (long)(i + 1) * 12;

            if (tag == 330 && cnt >= 1 && typ == 4) {
                if (cnt == 1) {
                    subifds.push_back(val);
                } else {
                    std::vector<uint8_t> blob((size_t)cnt * 4u);
                    if (std::fseek(f, (long)val, SEEK_SET) == 0 &&
                        std::fread(blob.data(), 4, cnt, f) == cnt) {
                        for (uint32_t j = 0; j < cnt; ++j)
                            subifds.push_back(u32(blob.data() + (size_t)j * 4u));
                    }
                    if (std::fseek(f, ent_end, SEEK_SET) != 0) return found;
                }
            }
            // NoiseProfile = 0xC761 only (DOUBLE).
            if (!found && tag == 0xC761 && cnt >= 2 && typ == 12) {
                const uint32_t data_off = (cnt * 8u > 4u)
                    ? val
                    : (uint32_t)(off + 2u + (uint32_t)i * 12u + 8u);
                float aa[3], bb[3];
                if (parse_noise_at(data_off, cnt, aa, bb)) {
                    for (int c = 0; c < 3; ++c) { a_out[c] = aa[c]; b_out[c] = bb[c]; }
                    found = true;
                }
                if (std::fseek(f, ent_end, SEEK_SET) != 0) return found;
            }
        }
        if (!rd32(next_ifd)) next_ifd = 0;
        return found;
    };

    float a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    std::vector<uint32_t> queue;
    queue.push_back(ifd0);
    std::vector<uint32_t> visited;
    bool ok = false;
    for (size_t qi = 0; qi < queue.size() && qi < 32; ++qi) {
        uint32_t cur = queue[qi];
        bool seen = false;
        for (uint32_t v : visited) if (v == cur) { seen = true; break; }
        if (seen || cur == 0) continue;
        visited.push_back(cur);
        std::vector<uint32_t> subs;
        uint32_t next = 0;
        if (scan_ifd(cur, a, b, subs, next)) ok = true;
        for (uint32_t s : subs) queue.push_back(s);
        if (next) queue.push_back(next);
        if (ok) break;
    }
    std::fclose(f);
    if (!ok) return false;
    for (int c = 0; c < 3; ++c) {
        alpha_rgb[c] = a[c];
        beta_rgb[c] = b[c];
    }
    return true;
}

static float rawpy_white_level(const LibRaw& raw) {
    const auto& C = raw.imgdata.color;
    const auto& D = C.dng_levels;
    if ((D.parsedfields & LIBRAW_DNGFM_WHITE) && D.dng_whitelevel[0] > 0)
        return (float)D.dng_whitelevel[0];
    if (C.maximum > 0) return (float)C.maximum;
    return 65535.f;
}

static void rawpy_black_level_per_channel(const LibRaw& raw, float black_ch[4]) {
    const auto& C = raw.imgdata.color;
    const auto& D = C.dng_levels;
    if (D.parsedfields & LIBRAW_DNGFM_BLACK) {
        const float base = (D.dng_fblack != 0.f) ? D.dng_fblack : (float)D.dng_black;
        for (int i = 0; i < 4; ++i) {
            const float delta = (D.dng_fcblack[i] != 0.f)
                ? D.dng_fcblack[i]
                : (float)D.dng_cblack[i];
            black_ch[i] = base + delta;
        }
        return;
    }

    bool have_cblack = false;
    for (int i = 0; i < 4; ++i) {
        if (C.cblack[i] != 0) have_cblack = true;
        black_ch[i] = (float)C.black + (float)C.cblack[i];
    }
    if (!have_cblack) {
        for (int i = 0; i < 4; ++i) black_ch[i] = (float)C.black;
    }
}

static Image decode_raw_file(LibRaw& raw, Config& cfg, bool is_reference,
                             int crop_h, int crop_w, const std::string& path) {
    Image img;
    if (raw.imgdata.rawdata.raw_image == nullptr) return img;

    auto& S = raw.imgdata.sizes;
    auto& C = raw.imgdata.color;
    int stride = S.raw_width;
    // Python utils_dng.py uses raw.raw_image.copy(), not raw_image_visible.
    // Use LibRaw's full raw buffer so the algorithm sees the same raw geometry.
    int top = 0, left = 0;
    int vw = S.raw_width, vh = S.raw_height;
    img = Image(vh, vw, 1);

    // Metadata first so CFA/WB exist for this frame (and for comps after ref).
    if (is_reference) {
        if (raw.imgdata.idata.make[0])
            cfg.camera_make = raw.imgdata.idata.make;
        if (raw.imgdata.idata.model[0])
            cfg.camera_model = raw.imgdata.idata.model;
        // Python utils_dng: store raw camera_whitebalance (not /green).
        // Load multiplies by (wb[c]/wb[G]); later stages consume those values directly.
        for (int i = 0; i < 3; ++i)
            cfg.white_balance[i] = C.cam_mul[i];
        // Impossible metadata guard only. For valid camera_whitebalance values,
        // the Python ratio wb[c] / wb[1] below is unchanged.
        bool wb_ok = std::isfinite(cfg.white_balance[1]) && cfg.white_balance[1] > 0.f;
        for (int i = 0; i < 3; ++i)
            wb_ok = wb_ok && std::isfinite(cfg.white_balance[i]) && cfg.white_balance[i] > 0.f;
        if (!wb_ok) {
            for (int i = 0; i < 3; ++i) cfg.white_balance[i] = 1.f;
        }
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                int c = raw.COLOR(i, j);
                cfg.cfa.p[i][j] = (c == 3) ? 1 : (uint8_t)c;
            }
        bool any = false;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (C.cam_xyz[i][j] != 0.f) any = true;
        if (any) {
            cfg.has_color_matrix = true;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    cfg.color_matrix[i * 3 + j] = C.cam_xyz[i][j];
        }
        bool any_rc = false;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (C.rgb_cam[i][j] != 0.f) any_rc = true;
        if (any_rc) {
            cfg.has_cam_to_srgb = true;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    cfg.cam_to_srgb[i * 3 + j] = C.rgb_cam[i][j];
        }
        switch (S.flip) {
            case 3:  cfg.orientation = 3; break;
            case 5:  cfg.orientation = 8; break;
            case 6:  cfg.orientation = 6; break;
            default: cfg.orientation = 1; break;
        }
        float na[3], nb[3];
        for (int c = 0; c < 3; ++c) {
            na[c] = cfg.alpha_dng[c];
            nb[c] = cfg.beta_dng[c];
        }
        if (try_read_dng_noise_profile(path, na, nb)) {
            for (int c = 0; c < 3; ++c) {
                cfg.alpha_dng[c] = na[c];
                cfg.beta_dng[c] = nb[c];
            }
            cfg.has_noise_profile = true;
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                         "NoiseProfile: alpha_dng=[%.6g,%.6g,%.6g] beta_dng=[%.6g,%.6g,%.6g]\n"
                         "white_balance: R=%.6g G=%.6g B=%.6g\n"
                         "black_levels: R=%.1f G=%.1f B=%.1f\n"
                         "white_level: %.1f",
                         cfg.alpha_dng[0], cfg.alpha_dng[1], cfg.alpha_dng[2],
                         cfg.beta_dng[0], cfg.beta_dng[1], cfg.beta_dng[2],
                         cfg.white_balance[0], cfg.white_balance[1], cfg.white_balance[2],
                         cfg.black_levels[0], cfg.black_levels[1], cfg.black_levels[2],
                         cfg.white_level);
            cfg.debug_string_capture = buf;
        } else {
            cfg.has_noise_profile = false;
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                         "NoiseProfile: NOT FOUND (using fallback)\n"
                         "white_balance: R=%.6g G=%.6g B=%.6g\n"
                         "black_levels: R=%.1f G=%.1f B=%.1f\n"
                         "white_level: %.1f",
                         cfg.white_balance[0], cfg.white_balance[1], cfg.white_balance[2],
                         cfg.black_levels[0], cfg.black_levels[1], cfg.black_levels[2],
                         cfg.white_level);
            cfg.debug_string_capture = buf;
        }
        // Settings > Calibrated Noise Model: the camera's calibrated model at this frame's ISO (core/devnoise.h) replaces the
        // NoiseProfile. Off, or no table / unknown camera: unchanged.
        apply_device_noise(cfg,
                           std::string(raw.imgdata.color.UniqueCameraModel) + " " + raw.imgdata.idata.make + " " +
                               raw.imgdata.idata.model,
                           raw.imgdata.lens.Lens, raw.imgdata.other.iso_speed);

        // Python: black_level_per_channel[R,G,B,(G2)]; index by CFA color.
        float black_ch[4];
        rawpy_black_level_per_channel(raw, black_ch);
        cfg.black_levels[0] = black_ch[0];
        cfg.black_levels[1] = black_ch[1];
        cfg.black_levels[2] = black_ch[2];
        cfg.white_level = rawpy_white_level(raw);
        cfg.has_black_levels = true;
    }

    // Python utils_dng: per-channel black, (v-black)/(white-black), then * (wb[c]/wb[G]).
    float maxv = cfg.has_black_levels ? cfg.white_level : rawpy_white_level(raw);
    float bl_rgb[3];
    if (cfg.has_black_levels) {
        bl_rgb[0] = cfg.black_levels[0];
        bl_rgb[1] = cfg.black_levels[1];
        bl_rgb[2] = cfg.black_levels[2];
    } else {
        float black_ch[4];
        rawpy_black_level_per_channel(raw, black_ch);
        bl_rgb[0] = black_ch[0];
        bl_rgb[1] = black_ch[1];
        bl_rgb[2] = black_ch[2];
    }
    float site_black[2][2];
    float site_denom[2][2];
    float site_wb[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int c = (int)cfg.cfa.p[i][j];
            if (c < 0) c = 0;
            if (c > 2) c = 1;
            site_black[i][j] = bl_rgb[c];
            site_denom[i][j] = maxv - site_black[i][j];
            // Impossible metadata guard only. With valid rawpy metadata,
            // denominator stays exactly white_level - black_levels[channel].
            if (!(site_denom[i][j] > 0.f) || !std::isfinite(site_denom[i][j]) ||
                !std::isfinite(site_black[i][j])) {
                site_black[i][j] = 0.f;
                site_denom[i][j] = (std::isfinite(maxv) && maxv > 0.f) ? maxv : 65535.f;
            }
            // Python: k = white_balance[channel] / white_balance[1]
            site_wb[i][j] = cfg.white_balance[c] / cfg.white_balance[1];
        }
    }


    // Row-parallel: every output pixel is written exactly once from one input
    // sample, so this is bit-identical to the serial loop — no reduction, no
    // cross-row dependency. Single-threaded here cost a full 12MP pass per frame.
    const uint16_t* raw_image = raw.imgdata.rawdata.raw_image;
    parallel_rows(img.h, 0, [&](int y) {
        const int fi = y & 1;
        for (int x = 0; x < img.w; ++x) {
            const int fj = x & 1;
            float bl = site_black[fi][fj];
            float denom = site_denom[fi][fj];
            // RCam parity: ExtractBayer adds +1e-4 to the extracted SENSOR value before
            // the (v-black)/(white-black) normalization and WB gain, so it is a ~1e-7
            // floor in the normalized [0,1] domain -- "nothing is exactly zero" before
            // the guide's sqrt / variance / division. Applied here so it propagates to
            // everything the extracted Bayer feeds (guide, grey/align, merge), as RCam.
            float sensor = (float)raw_image[(top + y) * stride + (left + x)] + 1e-4f;
            float v = (sensor - bl) / denom;
            v *= site_wb[fi][fj];
            if (!std::isfinite(v)) v = 0.f;
            // No upper clip. White balance multiplies red by ~2 and blue by
            // ~1.8, so clipping to 1 here destroys every red raw value above
            // 0.49 and every blue above 0.54 -- well short of sensor
            // saturation. What it costs is not just highlight detail at export:
            // a clipped region has no local variance and no gradient, so the
            // grey it feeds alignment has no edge to match, and robustness sees
            // two frames that clip identically as a perfect match and merges
            // them at R = 1 regardless of whether they are aligned.
            //
            // The reference clips here (utils_dng load_dng_burst) and carries
            // the same loss. Clipping now happens only where the range is
            // genuinely bounded: the uint16 DNG and the JPEG encoder.
            img.at(y, x) = std::max(v, 0.f);
        }
    });
    cfg.raw_prewhitened = true;

    // RCam robustness (core/rob63s = RCam 6.3 MFM's robustness passes) reads the frame's own sensor values: kept
    // beside the normalised plane (same geometry, cropped with it below)
    std::vector<uint16_t> dn;
    const bool keep_dn = cfg.robustness_enabled && cfg.robustness_rcam_enabled;
    int dn_w = img.w;
    if (keep_dn) {
        dn.resize((size_t)img.h * img.w);
        parallel_rows(img.h, 0, [&](int y) {
            std::memcpy(&dn[(size_t)y * img.w], &raw_image[(top + y) * stride + left], (size_t)img.w * 2);
        });
    }
    auto crop_dn = [&](int y0, int x0, int ch, int cw) {
        if (dn.empty()) return;
        std::vector<uint16_t> c((size_t)ch * cw);
        for (int y = 0; y < ch; ++y)
            std::memcpy(&c[(size_t)y * cw], &dn[(size_t)(y0 + y) * dn_w + x0], (size_t)cw * 2);
        dn.swap(c);
        dn_w = cw;
    };

    if (cfg.input_crop_zoom > 1.f) {
        const float z = cfg.input_crop_zoom;
        // Every extent and offset is forced even. That is not tidiness: an odd
        // origin shifts the Bayer phase, so the CFA under the crop would no
        // longer be the CFA the pipeline is told it has. The epsilon keeps an
        // exact ratio from landing just under the integer and losing two rows.
        int ch = (int)((float)img.h / z + 1e-4f) & ~1;
        int cw = (int)((float)img.w / z + 1e-4f) & ~1;
        int y0 = ((img.h - ch) / 2) & ~1;
        int x0 = ((img.w - cw) / 2) & ~1;
        if (ch > 0 && cw > 0) {
            // Single-channel rows are contiguous, so this is a row memcpy
            // rather than a per-pixel copy. Identical bytes either way.
            Image cropped(ch, cw, 1);
            parallel_rows(ch, 0, [&](int y) {
                std::memcpy(&cropped.at(y, 0), &img.at(y0 + y, x0),
                            (size_t)cw * sizeof(f32));
            });
            img = std::move(cropped);
            crop_dn(y0, x0, ch, cw);
        }
    }

    if (crop_h > 0 && crop_w > 0 && (img.h > crop_h || img.w > crop_w)) {
        int mh = std::min(img.h, crop_h);
        int mw = std::min(img.w, crop_w);
        Image cropped(mh, mw, 1);
        parallel_rows(mh, 0, [&](int y) {
            std::memcpy(&cropped.at(y, 0), &img.at(y, 0), (size_t)mw * sizeof(f32));
        });
        img = std::move(cropped);
        crop_dn(0, 0, mh, mw);
    }
    if (!dn.empty()) img.dn = std::make_shared<const std::vector<uint16_t>>(std::move(dn));
    return img;
}
#endif

Image load_raw_frame(const std::string& path, Config& cfg, bool is_reference,
                     int crop_h, int crop_w) {
#ifdef HAVE_LIBRAW
    // LibRaw embeds a multi-MB libraw_data_t — must not live on the small GCD
    // worker stack (~512 KB) or iOS kills the thread (SIGBUS / stack guard).
    std::unique_ptr<LibRaw> raw(new LibRaw());
    if (raw->open_file(path.c_str()) != LIBRAW_SUCCESS) return Image();
    if (raw->unpack() != LIBRAW_SUCCESS) { raw->recycle(); return Image(); }
    Image img = decode_raw_file(*raw, cfg, is_reference, crop_h, crop_w, path);
    // exposure metadata for brightness matching within a burst (0 = unknown)
    const double shutter = raw->imgdata.other.shutter, iso = raw->imgdata.other.iso_speed;
    if (shutter > 0.0 && iso > 0.0) img.exposure = (f32)(shutter * iso);
    // RCam robustness (core/rob63s): exposure time and ISO as RCam 6.3's reader takes them (EXIF rational / SHORT), and
    // the reference's AsShotNeutral rationals (RCam's white-balance gains are f32(1 / neutral))
    if (cfg.robustness_enabled && cfg.robustness_rcam_enabled) {
        DngRcamTags t;
        read_dng_rcam_tags(path, t);
        img.shutter_s = t.has_exp ? t.exp_s : shutter;
        img.iso = t.has_iso ? (double)t.iso : iso;
        if (is_reference) {
            cfg.has_as_shot_neutral = t.has_neutral;
            for (int c = 0; c < 3; ++c) cfg.as_shot_neutral[c] = t.has_neutral ? t.neutral[c] : 1.0;
        }
    }
    raw->recycle();
    return img;
#else
    (void)path; (void)cfg; (void)is_reference; (void)crop_h; (void)crop_w;
    return Image();
#endif
}

std::vector<Image> load_raw_burst(const std::vector<std::string>& paths, Config& cfg) {
    std::vector<Image> burst;
#ifdef HAVE_LIBRAW
    int crop_h = 0, crop_w = 0;
    for (const auto& p : paths) {
        bool is_ref = burst.empty();
        Image img = load_raw_frame(p, cfg, is_ref, crop_h, crop_w);
        if (img.h <= 0 || img.w <= 0) continue;
        if (is_ref) { crop_h = img.h; crop_w = img.w; }
        burst.push_back(std::move(img));
    }
#else
    (void)paths; (void)cfg;
#endif
    return burst;
}

std::vector<uint8_t> to_rgba8(const Image& rgb) {
    std::vector<uint8_t> out((size_t)rgb.h * rgb.w * 4);
    auto srgb = [](f32 v) {
        v = clampf(v, 0.f, 1.f);
        v = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
        return (uint8_t)std::lround(clampf(v, 0.f, 1.f) * 255.f);
    };
    for (int y = 0; y < rgb.h; ++y) {
        for (int x = 0; x < rgb.w; ++x) {
            size_t o = ((size_t)y * rgb.w + x) * 4;
            if (rgb.c >= 3) {
                out[o + 0] = srgb(rgb.at(y, x, 0));
                out[o + 1] = srgb(rgb.at(y, x, 1));
                out[o + 2] = srgb(rgb.at(y, x, 2));
            } else {
                uint8_t g = srgb(rgb.at(y, x, 0));
                out[o + 0] = out[o + 1] = out[o + 2] = g;
            }
            out[o + 3] = 255;
        }
    }
    return out;
}


// Robust brightness of a raw frame: the median of each 2x2 CFA site over the inner 3/4 of the frame
// (the burst's small motion barely moves that distribution), sampled every 4th quad for speed, plus each
// site's maximum (a saturation estimate; raw values are pre-white-balanced, so R/B can exceed 1).
void raw_site_stats(const Image& raw, float med[4], float mx[4]) {
    for (int s = 0; s < 4; ++s) {
        const int i = s / 2, j = s % 2;
        std::vector<float> v;
        v.reserve((size_t)(raw.h / 8 + 1) * (size_t)(raw.w / 8 + 1));
        float m = 0.f;
        for (int y = raw.h / 8 + i; y < raw.h - raw.h / 8; y += 8)
            for (int x = raw.w / 8 + j; x < raw.w - raw.w / 8; x += 8) {
                const float p = raw.at(y, x, 0);
                v.push_back(p);
                m = std::max(m, p);
            }
        mx[s] = m;
        if (v.empty()) { med[s] = 0.f; continue; }
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        med[s] = v[v.size() / 2];
    }
}

// Scales a comparison raw frame by one exposure gain g (Config::exposure_match_enabled). A brightened pixel is
// capped at cap[site] unless it was already above it. The caller passes each CFA site's SATURATION level
// (raw values are pre-white-balanced: white = wb[c] / wb[G] per site), so saturated highlights stay saturated and
// bright areas keep their channel ratios. Do not pass the reference's observed per-site maximum: that is scene
// content, differs per site, and tints highlights.
void apply_raw_gain(Image& raw, float g, const float ref_max[4]) {
    if (raw.c != 1 || !(g > 0.f) || std::fabs(g - 1.f) < 1e-6f) return;
    for (int s = 0; s < 4; ++s) {
        const int i = s / 2, j = s % 2;
        const float cap = ref_max[s];
        for (int y = i; y < raw.h; y += 2)
            for (int x = j; x < raw.w; x += 2) {
                float& p = raw.at(y, x, 0);
                const float q = p * g;
                p = (g > 1.f && cap > 0.f && q > cap) ? std::max(p, cap) : q;
            }
    }
}

bool apply_device_noise(Config& cfg, const std::string& camera, const std::string& lens, float iso) {
    devnoise::Eval ev;
    if (!devnoise::lookup(camera, lens, iso, ev)) return false;
    const int cfa4[4] = {cfg.cfa.p[0][0], cfg.cfa.p[0][1], cfg.cfa.p[1][0], cfg.cfa.p[1][1]};
    float s[3], o[3];
    devnoise::to_rgb(ev, cfa4, s, o);
    for (int c = 0; c < 3; ++c) {
        cfg.alpha_dng[c] = s[c];
        cfg.beta_dng[c] = o[c];
    }
    for (int k = 0; k < 4; ++k) {
        cfg.device_noise_s[k] = ev.scale[k];
        cfg.device_noise_o[k] = ev.offset[k];
    }
    cfg.has_device_noise = true;
    cfg.has_noise_profile = true;
    char buf[320];
    std::snprintf(buf, sizeof(buf), "\nNoise model: %s: alpha_dng=[%.6g,%.6g,%.6g] beta_dng=[%.6g,%.6g,%.6g]",
                  ev.label.c_str(), s[0], s[1], s[2], o[0], o[1], o[2]);
    cfg.debug_string_capture += buf;
    return true;
}

} // namespace hhsr
