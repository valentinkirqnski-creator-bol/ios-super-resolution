// sabre84_finish_glue.h - SABRE 8.4 engine output -> GCam 8.4 finishing port (core/gcam84/finish, f84::finish84_to_jpeg):
// the finishing's ShotMeta from the SELECTED base frame (metadata + its rect-A raw, for GCam's AE), its DNG tags and the
// engine result, and the JPEG call for the app modes (every JPEG is finished at its merge size; raisr = GCam 8.4's
// ResampleRAISR2020 x2 after the finishing, only for the raw-grid modes, the app's 12MP setting):
//   1x (Mode::X1):                 12 MP merge -> 4032 x 3024 JPEG (raisr: -> 8064 x 6048)
//   2x (Mode::Full2x):             48 MP merge -> 8064 x 6048 JPEG, never upscaled
//   2x zoom (Mode::Zoom2x):        3 MP crop merge -> 2016 x 1512 JPEG (raisr: -> 4032 x 3024 = GCam 8.4's real 2x shot)
//   2x zoom (Mode::Zoom2x2xGrid):  the crop on the 2x grid, 12 MP -> 4032 x 3024 JPEG, never upscaled
// Filled exactly as f84::shot_meta_from_burst does from the base DNG (C:/Users/valen/gcam84_repro/finish/src/f84_shot.cpp),
// except that the base frame is the one GCam's frame selection picked (the engine's frame order) and the merge levels
// are the engine's own.
// Shared by the app (sabre84_app.cpp) and the PC end-to-end test (tools/gcam84_sabre/sabre84_jpeg_pc.cpp).
//
// Call order: run_sabre84 with EngineOptions::keep_rgb and keep_base_raw -> fill_finish_meta -> finish_jpeg.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../finish/f84_finish.h"
#include "../finish/n84_finish.h"
#include "sabre84_engine.h"

namespace sabre84 {

// meta of res.rgb (OW x OH) from res.base (the selected base frame: metadata + rect-A raw when keep_base_raw; the
// ShotMeta keeps a pointer into res.base.px) and the IFD0 tags (ColorMatrix2 else ColorMatrix1, ForwardMatrix2 else
// ForwardMatrix1, as f84's DNG reader). False (why) without the base raw or with an unknown CFA.
bool fill_finish_meta(const EngineResult &res, Mode mode, const std::vector<DngTag> &tags, f84::ShotMeta &meta, std::string *why,
                      bool raisr = false);
// raisr is honoured in these modes only (X1, Zoom2x)
inline bool raisr_allowed(Mode m) { return m == Mode::X1 || m == Mode::Zoom2x; }

// res.rgb -> JPEG bytes. night = false: f84::finish84_to_jpeg (GCam 8.4's normal HDR+ finishing). night = true: GCam 8.4's
// Night Sight finishing (f84::night84_to_jpeg: GCam's own FFCC AWB on the base frame, the Night Sight AE (ux_mode 4,
// relighting off, max HDR ratio 17.94, night exposure adjustment) and the AWB-method colour look); if the AWB cannot
// run on this shot (e.g. a white level that is not a 10-bit scale), the normal finishing is used and stats->note says so.
bool finish_jpeg(const EngineResult &res, const f84::ShotMeta &meta, const std::string &lib_path, std::vector<uint8_t> &jpeg,
                 std::string *why, f84::FinishStats *stats = nullptr, bool night = false);

}  // namespace sabre84
