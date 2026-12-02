// sabre63_finish_glue.h - SABRE engine output -> GCam 6.3 finishing port (core/gcam63/finish, gcam63_finish_to_jpeg):
// the finishing metadata from the base frame and its DNG tags, GCam's AE on the base frame, and the JPEG call for the
// app modes (1x: 12 MP merge + RAISR 2x -> 48 MP JPEG; full2x: 48 MP merge, no RAISR). Shared by the app
// (sabre63_app.cpp) and the PC end-to-end tests (tools/gcam63_sabre/sabre63_jpeg_pc.cpp,
// core/gcam63/finish/pc/t_sabre_e2e.cpp).
//
// Call order (the engine moves the frames' pixels into device buffers and frees them):
//   Gcam63FinishMeta meta;
//   sabre63::prepare_finish_meta(frames[0], tags, lib_path, meta);   // BEFORE run_sabre63: DNG fields + GCam's AE
//   run_sabre63(frames, opt /* keep_rgb */, dev, res);
//   sabre63::fill_finish_meta(frames[0], tags, res, meta);           // after: keeps meta.ae
//   sabre63::finish_jpeg(res, mode, meta, lib_path, 0, jpeg, &why);
// Without prepare_finish_meta the finishing has no base raw for the AE and uses its marked STUB FALLBACK AE values
// (net gain / HDR ratio placeholders; everything else is still GCam's), reported in Gcam63FinishStats::params_note.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../finish/gf63_finish.h"
#include "sabre63_engine.h"

namespace sabre63 {

// BEFORE run_sabre63 (base.px still holds the base frame's raw): resets meta, fills the DNG fields and runs GCam's
// FinishImage AE on the base frame (SABRE rect A = the whole frame in 1x / full2x) into meta.ae. No pixel copy.
// Returns false (why) if the AE could not run; the finishing then falls back (marked STUB) for the AE values only.
bool prepare_finish_meta(const RawFrame &base, const std::vector<DngTag> &tags, const std::string &lib_path,
                         Gcam63FinishMeta &meta, std::string *why = nullptr);

// meta of the merged image res.rgb (res.OW x res.OH = the reference's rect A, so the finishing crop is the whole
// buffer), from the base frame (AsShotNeutral, NoiseProfile, ISO, exposure, black / white, CFA) and the IFD0 tags
// (ColorMatrix1/2, ForwardMatrix1/2, CalibrationIlluminant1/2, BaselineExposure). Keeps meta.ae from
// prepare_finish_meta (everything else is refilled).
void fill_finish_meta(const RawFrame &base, const std::vector<DngTag> &tags, const EngineResult &res, Gcam63FinishMeta &meta);

// res.rgb -> JPEG bytes. backend: 0 = Metal with CPU fallback, 1 = CPU (gcam63_finish_to_jpeg_ex)
bool finish_jpeg(const EngineResult &res, Mode mode, const Gcam63FinishMeta &meta, const std::string &lib_path, int backend,
                 std::vector<uint8_t> &jpeg, std::string *why, Gcam63FinishStats *stats = nullptr);

}  // namespace sabre63
