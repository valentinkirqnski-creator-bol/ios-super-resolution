// sabre84_finish_glue.h - SABRE 8.4 engine output -> GCam 8.4 finishing port (core/gcam84/finish, f84::finish84_to_jpeg):
// the finishing's ShotMeta from the SELECTED base frame (metadata + its rect-A raw, for GCam's AE), its DNG tags and the
// engine result, and the JPEG call for the app modes:
//   1x (Mode::X1):      12 MP merge finished at 4032 x 3024 -> RAISR2020 x2 -> 8064 x 6048 (ShotMeta final = 2 x merge)
//   2x (Mode::Full2x):  48 MP merge finished at 8064 x 6048, no upscale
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
#include "sabre84_engine.h"

namespace sabre84 {

// meta of res.rgb (OW x OH) from res.base (the selected base frame: metadata + rect-A raw when keep_base_raw; the
// ShotMeta keeps a pointer into res.base.px) and the IFD0 tags (ColorMatrix2 else ColorMatrix1, ForwardMatrix2 else
// ForwardMatrix1, as f84's DNG reader). False (why) without the base raw or with an unknown CFA.
bool fill_finish_meta(const EngineResult &res, Mode mode, const std::vector<DngTag> &tags, f84::ShotMeta &meta, std::string *why);

// res.rgb -> JPEG bytes (f84::finish84_to_jpeg)
bool finish_jpeg(const EngineResult &res, const f84::ShotMeta &meta, const std::string &lib_path, std::vector<uint8_t> &jpeg,
                 std::string *why, f84::FinishStats *stats = nullptr);

}  // namespace sabre84
