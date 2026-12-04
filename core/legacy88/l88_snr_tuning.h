// Vendored from FuzeFrame commit 88759c3 (core/snr_tuning.h) for the 'Alignment from 88759c3' option of the GCam 8.4 app.
// Namespace renamed hhsr -> hhsr88; every __APPLE__ / Metal branch compiled out (CPU path only).
#pragma once
#include "l88_types.h"

namespace hhsr88 {

// out_brightness, when non-null, receives the mean that was computed here.
// The caller's status line needs the same value, and at 12MP a second scan of
// the reference costs as much as this whole function. Handing the result back
// keeps it bit-identical -- it is the same sum, not a recomputation.
void tune_config_snr(const Image& ref_raw, Config& cfg, f32* out_brightness = nullptr);

} // namespace hhsr88
