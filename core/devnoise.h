// devnoise.h - calibrated per-device raw noise models (Settings > Calibrated Noise Model).
//
// A device noise table gives, per camera (device, front/back, lens), per ISO and per Bayer site, variance =
// scale * x + offset, x the raw value normalised to [0, 1] (the units of the DNG NoiseProfile tag).
//
// The table is NOT bundled: the user imports a text table (format below) and import_table() validates it and
// copies it into the app's storage. With that file loaded and the setting on, the reference frame's noise model
// (and through it the robustness and the merge) is the device's calibrated model at the frame's ISO instead of the
// frame's NoiseProfile. With no table, or the setting off, nothing changes.
//
// Text format (tab-separated header lines, space-separated numbers):
//   # FuzeFrame device noise table v1
//   camera <ident e.g. iPhone15,4> <name e.g. iPhone 15> <pos 0 back / 1 front> <lens 0 wide / 1 ultra wide / 2 tele> <n>
//   <iso> <scale0> <offset0> <scale1> <offset1> <scale2> <offset2> <scale3> <offset3>     (n lines, ISO ascending)
// The 4 models per ISO are the 2x2 CFA sites in raster order (row-major). ISOs between rows are interpolated
// linearly, ISOs outside the table clamp to its ends.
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

// Validate the text table at src and copy it to dst (then load it). status: a short user text.
bool import_table(const std::string &src, const std::string &dst, std::string *status);
// Load a text table (dst of import_table) into the process-wide store. false + why if unreadable.
bool load(const std::string &path, std::string *why = nullptr);
void unload();
bool loaded();
// "installed, N cameras of M devices" or "not installed" for path.
std::string status(const std::string &path);

// Process-wide switch (Settings > Calibrated Noise Model). Off: lookup() always fails and every merge keeps the
// NoiseProfile.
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
