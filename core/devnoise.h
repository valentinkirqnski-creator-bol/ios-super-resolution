// devnoise.h - calibrated per-device raw noise models (Settings > Noise Model).
//
// Adobe's Project Indigo app carries a measured noise table for every iPhone camera it supports (iPhone 12 Pro ..
// 17 Pro Max, every lens): per ISO and per Bayer channel, variance = scale * x + offset, x the raw value normalised
// to [0, 1] (the units of the DNG NoiseProfile tag). For the iPhone 15 main camera at ISO 50 its green channel is
// 0.75x the NoiseProfile iOS writes, which matches our own burst measurements (iOS over-states ISO 50 noise and
// under-states red / blue at higher ISOs).
//
// The table is NOT bundled: the user imports Indigo's .ipa (or its main binary, or the extracted JSON) and
// import_indigo() converts the camera database embedded in it into a small text file in the app's storage. With
// that file loaded and the setting on, every merge (the FuzeFrame merge and all its robustness paths, and the
// Low Light / Astrophotography RCam 7.1 and 8.4 pipelines) takes the device's calibrated model at the frame's ISO
// instead of the frame's NoiseProfile. With no table, or the setting off, nothing changes.
//
// Channel order: Indigo's 4 models per ISO are taken as the 2x2 CFA sites in raster order (row-major), as its
// merge's "noise_model_cfa" buffers are. Its two green entries are near equal and its two others differ by ~3%,
// so a swapped red / blue would hardly matter.
#pragma once

#include <string>
#include <vector>

namespace hhsr {
namespace devnoise {

// Evaluated model of one camera at one ISO: per CFA site (row-major 2x2), variance = scale * x + offset.
struct Eval {
    float scale[4] = {0, 0, 0, 0};
    float offset[4] = {0, 0, 0, 0};
    std::string label;   // e.g. "iPhone15,4 back wide (iPhone 15), ISO 50"
};

// Convert Indigo's .ipa / main binary / camera JSON at src into our text table at dst. status: a short user text.
bool import_indigo(const std::string &src, const std::string &dst, std::string *status);
// Load our text table (dst of import_indigo) into the process-wide store. false + why if unreadable.
bool load(const std::string &path, std::string *why = nullptr);
void unload();
bool loaded();
// "N cameras (M devices)" or "not installed" for path.
std::string status(const std::string &path);

// Process-wide switch (Settings > Noise Model). Off: lookup() always fails and every merge keeps the NoiseProfile.
void set_enabled(bool on);
bool enabled();

// The camera's model at iso. camera: any of "iPhone15,4", "iPhone15,4 back camera" (Apple's UniqueCameraModel),
// "Apple iPhone 15" / "iPhone 15" (Model), optionally with the lens words; lens: the EXIF LensModel or a capture
// device name ("back camera", "back ultra wide camera", "front camera", "telephoto"); either may be empty.
// false when the switch is off, no table is loaded or the camera is not in it.
bool lookup(const std::string &camera, const std::string &lens, float iso, Eval &out);
// The same, whatever the switch (Settings' status line).
bool lookup_table(const std::string &camera, const std::string &lens, float iso, Eval &out);

// Helpers for the merges.
// cfa: CFA colour per site, row-major 2x2 (0 R, 1 G, 2 B). Per-colour (R, G, B) model; G = mean of the two greens.
void to_rgb(const Eval &e, const int cfa[4], float scale_rgb[3], float offset_rgb[3]);
// Per channel in R, G1, G2, B order (G1 = the first green site in raster order).
void to_rggb(const Eval &e, const int cfa[4], float scale4[4], float offset4[4]);

}  // namespace devnoise
}  // namespace hhsr
