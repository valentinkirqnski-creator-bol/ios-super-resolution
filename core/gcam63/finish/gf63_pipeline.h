// GCam 6.3.017 finishing port: the orchestration (which kernels, in which order, on which buffers), shared by the
// Metal and CPU devices -- the PC mirror runs exactly this code. Stage map: core/gcam63/finish/README.md.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gf63_dev.h"
#include "gf63_lib.h"
#include "gf63_params.h"

// optional stage-boundary dumps (tests): name, data, bytes (called after a device sync, data valid during the call)
typedef std::function<void(const char* name, const void* data, size_t bytes)> Gf63DumpFn;

// merged: interleaved RGB u16, mw x mh. Produces the final RGB (u8 interleaved) and encodes the JPEG.
bool gf63_pipeline_run(Gf63Dev& dev, const uint16_t* merged, int mw, int mh, const Gf63Params& P,
                       const Gf63LibConsts& K, std::vector<uint8_t>& jpeg_out, int* out_w, int* out_h,
                       std::string& err, const Gf63DumpFn* dump = nullptr);
