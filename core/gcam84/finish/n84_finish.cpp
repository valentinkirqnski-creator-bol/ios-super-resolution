// night84_to_jpeg (n84_finish.h): GCam AWB -> Night Sight AE / FinishRawParams -> shared finishing.
#include "n84_finish.h"

#include <cstring>

#include "f84_ae.h"
#include "f84_lib.h"
#include "n84_opts.h"

namespace f84 {

NightOptions& night_options() {
    static NightOptions o;
    return o;
}

namespace {
struct NightScope {            // night switches on for the duration of one finishing call
    NightScope(const NightAwb& a) {
        NightOptions& o = night_options();
        const bool sky = o.sky;
        const char* dump = o.sky_dump_dir;
        o = NightOptions();
        o.sky = sky;                    // per-call request (night84 --sky), kept
        o.sky_dump_dir = dump;
        o.night = true;
        std::memcpy(o.wb, a.gains, 16);
        std::memcpy(o.ccm, a.ccm, 36);
        o.wb_method = a.method;
    }
    ~NightScope() {
        const bool sky = night_options().sky;
        const char* dump = night_options().sky_dump_dir;
        night_options() = NightOptions();
        night_options().sky = sky;
        night_options().sky_dump_dir = dump;
    }
};
}  // namespace

bool night84_to_jpeg(const std::string& lib_path, const ShotMeta& meta, const uint16_t* merge_rgb,
                     std::vector<uint8_t>& jpeg, std::string& err, FinishStats* stats, NightAwb* awb_out,
                     const NightAwb* awb_override, std::vector<uint8_t>* rgb8_out) {
    NightAwb awb;
    if (awb_override) {
        awb = *awb_override;
    } else if (!night84_awb(lib_path, meta, awb, err)) {
        err = "AWB: " + err;
        return false;
    }
    if (awb_out) *awb_out = awb;
    if (!awb.ok) { err = "AWB failed"; return false; }
    NightScope scope(awb);
    return finish84_to_jpeg_night(lib_path, meta, merge_rgb, jpeg, err, stats, rgb8_out);
}

bool night84_frp(const std::string& lib_path, const ShotMeta& meta, const NightAwb& awb, uint8_t blob[0xb10],
                 uint8_t mask[0xb10], std::string& err) {
    const Lib* lib = lib_get(lib_path, err);
    if (!lib) return false;
    NightScope scope(awb);
    FinishRawParamsOut frp;
    if (!build_finish_raw_params(*lib, meta, frp, err)) return false;
    std::memcpy(blob, frp.blob, 0xb10);
    std::memcpy(mask, frp.mask, 0xb10);
    return true;
}

}  // namespace f84
