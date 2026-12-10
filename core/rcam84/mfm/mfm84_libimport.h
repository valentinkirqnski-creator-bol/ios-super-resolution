// mfm84_libimport.h - installs Google Camera 8.4.167's libgcastartup.so (arm64) on the phone. The library is NEVER
// part of the repository or the IPA (public repo, public CI artifacts): the user imports it once in Settings, as
//   * the .so itself,
//   * the RCam 8.4.167 APK (lib/arm64-v8a/libgcastartup.so is extracted), or
//   * the APKMirror bundle (.apkm = ZIP of APKs: base.apk is inflated in memory and the library taken from it;
//     the other *.apk entries are searched too, in case a split holds the native libraries).
// ZIP entries may be stored or deflated (our own decoder, mfm84_inflate.h: no libz needed, PC-testable). The file is
// accepted only with md5 f5e5c600084a1f5cbd2214ad9884e179 (kLibRcam84Md5: the build whose data the
// engine and the finishing read by address) and is written to dst_path (temporary file + atomic rename).
#pragma once
#include <string>

namespace mfm84 {

enum class LibImportResult { Installed, WrongFile, NotFound, Error };

// src_path: a .so, .apk, .apkm or .zip. status: "installed (md5 OK)" / "wrong file (md5 ...)" / "not imported: ...".
LibImportResult import_rcam84_library(const std::string &src_path, const std::string &dst_path, std::string *status);

// status of an installed library: "installed (md5 OK)", "not installed" or "wrong file (md5 ...)"
std::string rcam84_library_status(const std::string &path, bool *ok = nullptr);

// The same two for another build of the library (the RCam 7.1.015 Low Light finishing, core/rcam71_jpeg.h): accepted
// only with md5 `md5` (lower-case hex); `what` names the build in the "wrong file" status. The .so, an APK or an .apkm,
// exactly as above.
LibImportResult import_library_md5(const std::string &src_path, const std::string &dst_path, const char *md5,
                                   const char *what, std::string *status);
std::string library_status_md5(const std::string &path, const char *md5, bool *ok = nullptr);

}  // namespace mfm84
