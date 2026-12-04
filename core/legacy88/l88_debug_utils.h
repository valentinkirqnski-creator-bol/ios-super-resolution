// Vendored from FuzeFrame commit 88759c3 (core/debug_utils.h) for the 'Alignment from 88759c3' option of the GCam 8.4 app.
// Namespace renamed hhsr -> hhsr88; every __APPLE__ / Metal branch compiled out (CPU path only).
#pragma once

#include <string>
#include <cstddef>

namespace hhsr88 {

// Off by default in production. Enable with HHSR_ENABLE_DEBUG_DUMPS=1 or HHSR_DEBUG_DIR.
bool debug_dumps_enabled();

// Writes float32 dumps under Documents/debug_dumps (iOS) or $HHSR_DEBUG_DIR / debug_dumps.
void debug_ensure_dir();
void debug_dump_bin(const std::string& name, const float* data, size_t size);

// Optional one-line sidecar (e.g. reference path / frame index).
void debug_dump_text(const std::string& name, const std::string& text);

} // namespace hhsr88
