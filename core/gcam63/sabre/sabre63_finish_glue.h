// sabre63_finish_glue.h - SABRE engine output -> GCam 6.3 finishing port (core/gcam63/finish, gcam63_finish_to_jpeg):
// the finishing metadata from the base frame and its DNG tags, and the JPEG call for the app modes
// (1x: 12 MP merge + RAISR 2x -> 48 MP JPEG; full2x: 48 MP merge, no RAISR). Shared by the app (sabre63_app.cpp) and
// the PC end-to-end test (tools/gcam63_sabre/sabre63_jpeg_pc.cpp).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../finish/gf63_finish.h"
#include "sabre63_engine.h"

namespace sabre63 {

// meta of the merged image res.rgb (res.OW x res.OH = the reference's rect A, so the finishing crop is the whole
// buffer), from the base frame (AsShotNeutral, NoiseProfile, ISO, exposure, black / white) and the IFD0 tags
// (ColorMatrix1/2, ForwardMatrix1/2, CalibrationIlluminant1/2, BaselineExposure)
void fill_finish_meta(const RawFrame &base, const std::vector<DngTag> &tags, const EngineResult &res, Gcam63FinishMeta &meta);

// res.rgb -> JPEG bytes. backend: 0 = Metal with CPU fallback, 1 = CPU (gcam63_finish_to_jpeg_ex)
bool finish_jpeg(const EngineResult &res, Mode mode, const Gcam63FinishMeta &meta, const std::string &lib_path, int backend,
                 std::vector<uint8_t> &jpeg, std::string *why, Gcam63FinishStats *stats = nullptr);

}  // namespace sabre63
