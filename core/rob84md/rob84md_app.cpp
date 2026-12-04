// Adapter: 88759c3 pipeline <-> GCam 8.4 robustness from spec. See rob84md_app.h.
//
// Flow conversion (§5) from 88759c3's FlowField:
//   * 88759c3's per-tile vectors (raw px; comparison sample = reference position + flow)
//     on its own tile grid (tile_size raw px, the merge's grid) are the field. The pipeline
//     has already replaced them by their 3x3 component-wise median (median3x3_tile_flow,
//     edge-clamped), the same field the merge reads.
//   * R = dx / W, G = dy / H (UV); B = sqrt(ex^2 + ey^2), ex / ey = max - min of the UV
//     field over the 3x3 tile neighbourhood (tiles outside the grid skipped); each value
//     rounded to fp16 toward zero with |v| < 2^-14 -> 0.
//   * Lookup NEAREST at tc * (W / (tile_size * nx), H / (tile_size * ny)), i.e. the tile
//     containing the pixel; no per-frame jitter.
//   * A global homography pre-warp (FlowField::has_global_h) is folded in per tile:
//     d = H(c + f) - c at the tile centre c. Dense / affine flow refinements are not used
//     (GCam's texture holds one vector per tile).
#include "rob84md_app.h"
#include "rob84md.h"
#include "../parallel.h"
#include <cstdio>

namespace hhsr {
namespace rob84md {

static bool camera_from_config(const Config& cfg, Camera& cam) {
    const auto& p = cfg.cfa.p;
    if (p[0][0] == 0 && p[0][1] == 1 && p[1][0] == 1 && p[1][1] == 2) cam.cfa = Cfa::RGGB;
    else if (p[0][0] == 2 && p[0][1] == 1 && p[1][0] == 1 && p[1][1] == 0) cam.cfa = Cfa::BGGR;
    else if (p[0][0] == 1 && p[0][1] == 0 && p[1][0] == 2 && p[1][1] == 1) cam.cfa = Cfa::GRBG;
    else if (p[0][0] == 1 && p[0][1] == 2 && p[1][0] == 0 && p[1][1] == 1) cam.cfa = Cfa::GBRG;
    else return false;
    cam.white_level = cfg.white_level;
    for (int c = 0; c < 3; ++c) {
        cam.wb[c] = cfg.white_balance[c];      // the loaders store 1 / AsShotNeutral here
        cam.noise_s[c] = cfg.alpha_dng[c];     // DNG NoiseProfile S
        cam.noise_o[c] = cfg.beta_dng[c];      // DNG NoiseProfile O
    }
    cam.min_iso = 0.f;
    return cam.white_level > 0.f;
}

static RawFrame raw_frame_of(const RawDN& r) {
    RawFrame f;
    f.dn = r.dn.data();
    f.w = r.w;
    f.h = r.h;
    f.stride = (size_t)r.w;
    f.exposure_ms = r.exposure_s * 1000.f;
    f.iso = r.iso;
    for (int s = 0; s < 4; ++s) f.black[s] = r.black[s];
    return f;
}

std::shared_ptr<Robustness> init_from_reference(const Image& ref_raw, const Config& cfg) {
    if (!ref_raw.raw_dn || ref_raw.raw_dn->dn.empty()) return nullptr;
    Camera cam;
    if (!camera_from_config(cfg, cam)) return nullptr;
    auto rob = std::make_shared<Robustness>();
    const int n = std::max(2, cfg.burst_frame_count);
    if (!rob->init(raw_frame_of(*ref_raw.raw_dn), cam, n, cfg.num_threads)) return nullptr;
    const ShotInfo& si = rob->shot();
    std::printf("rob84md: msl %.7g snr %.6g motion_thr %.7g weight_scale %d N %d unblocker shot %.9g read %.8g black %.6g\n",
                si.msl, si.snr, (double)si.motion_threshold, si.weight_scale, si.n_frames,
                (double)si.unb_shot, (double)si.unb_read, (double)si.unb_black);
    return rob;
}

Image frame_weight(const Image& comp_raw, Robustness& rob, const FlowField& flow,
                   int tile_size, const Config& cfg) {
    (void)cfg;
    if (!comp_raw.raw_dn || comp_raw.raw_dn->dn.empty()) return Image();
    const RawDN& dn = *comp_raw.raw_dn;
    if (flow.ny <= 0 || flow.nx <= 0 || tile_size <= 0 ||
        flow.flow.size() < (size_t)flow.ny * flow.nx * 2)
        return Image();
    // Per-tile displacement (raw px), with a global homography pre-warp folded in.
    std::vector<float> d((size_t)flow.ny * flow.nx * 2);
    for (int ty = 0; ty < flow.ny; ++ty)
        for (int tx = 0; tx < flow.nx; ++tx) {
            const size_t o = ((size_t)ty * flow.nx + tx) * 2;
            float fx = flow.flow[o], fy = flow.flow[o + 1];
            if (flow.has_global_h) {
                const float cx = ((float)tx + 0.5f) * (float)tile_size;
                const float cy = ((float)ty + 0.5f) * (float)tile_size;
                float hx, hy;
                apply_homography(flow.global_h, cx + fx, cy + fy, hx, hy);
                fx = hx - cx;
                fy = hy - cy;
            }
            d[o] = fx;
            d[o + 1] = fy;
        }
    const FlowTexture ft = flow_texture_from_tiles(d.data(), flow.nx, flow.ny, tile_size, dn.w, dn.h);
    if (!rob.process(raw_frame_of(dn), ft, nullptr, nullptr)) return Image();
    // §10 at the output pixel: raw grid (the merge reads a raw-resolution mask 1:1 at 1x).
    Image R(dn.h, dn.w, 1);
    rob.merge_weight_plane(dn.h, dn.w, R.data.data());
    return R;
}

bool save_fraction_png(const Robustness& rob, const std::string& dng_path) {
    std::string path = dng_path;
    const std::string suf = ".dng";
    if (path.size() >= suf.size() && path.compare(path.size() - suf.size(), suf.size(), suf) == 0)
        path.replace(path.size() - suf.size(), suf.size(), "_rob84_fraction.png");
    else
        path += "_rob84_fraction.png";
    return rob.write_fraction_png(path);
}

void attach_raw_dn(Image& img, const uint16_t* base, size_t stride_elems, int y0, int x0,
                   int h, int w, float exposure_s, float iso, const float black_site[4]) {
    if (!base || h <= 0 || w <= 0) return;
    auto r = std::make_shared<RawDN>();
    r->h = h;
    r->w = w;
    r->dn.resize((size_t)h * w);
    parallel_rows(h, 0, [&](int y) {
        const uint16_t* src = base + (size_t)(y0 + y) * stride_elems + (size_t)x0;
        std::copy(src, src + w, r->dn.data() + (size_t)y * w);
    });
    r->exposure_s = exposure_s;
    r->iso = iso;
    for (int s = 0; s < 4; ++s) r->black[s] = black_site[s];
    img.raw_dn = std::move(r);
}

} // namespace rob84md
} // namespace hhsr
