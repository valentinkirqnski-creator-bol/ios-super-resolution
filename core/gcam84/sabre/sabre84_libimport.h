// sabre84_libimport.h - installs Google Camera 8.4.167's libgcastartup.so (arm64) on the phone. The library is NEVER
// part of the repository or the IPA (public repo, public CI artifacts): the user imports it once in Settings, as
//   * the .so itself,
//   * the GCam 8.4.167 APK (lib/arm64-v8a/libgcastartup.so is extracted), or
//   * the APKMirror bundle (.apkm = ZIP of APKs: base.apk is inflated in memory and the library taken from it;
//     the other *.apk entries are searched too, in case a split holds the native libraries).
// ZIP entries may be stored or deflated (our own decoder, sabre84_inflate.h: no libz needed, PC-testable). The file is
// accepted only with md5 f5e5c600084a1f5cbd2214ad9884e179 (cpu/lib84.h kLibGcam84Md5: the build whose data the
// engine and the finishing read by address) and is written to dst_path (temporary file + atomic rename).
#pragma once
#include <string>

namespace sabre84 {

enum class LibImportResult { Installed, WrongFile, NotFound, Error };

// src_path: a .so, .apk, .apkm or .zip. status: "installed (md5 OK)" / "wrong file (md5 ...)" / "not imported: ...".
LibImportResult import_gcam84_library(const std::string &src_path, const std::string &dst_path, std::string *status);

// status of an installed library: "installed (md5 OK)", "not installed" or "wrong file (md5 ...)"
std::string gcam84_library_status(const std::string &path, bool *ok = nullptr);

}  // namespace sabre84
