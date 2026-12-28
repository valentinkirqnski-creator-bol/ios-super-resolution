// rcam84_libimport.h - installs the 8.4 library (the 8.4.167 library, arm64) that the RCam 8.4 finishing
// (core/rcam84/finish, core/rcam84_jpeg.h) reads its tables from. The library is NEVER part of the repository or the
// app bundle: the user imports it once in Settings, as
//   * the .so itself,
//   * the 8.4.167 APK (lib/arm64-v8a/the 8.4 library is extracted), or
//   * an .apkm bundle (a ZIP of APKs: base.apk is inflated in memory and the library taken from it; the other *.apk
//     entries are searched too, in case a split holds the native libraries).
// ZIP entries may be stored or deflated (our own decoder, core/rcam61/mfm/mfm61_inflate.h; md5: f84::md5_hex). Only
// that one entry is read, into memory: no archive path is ever written to disk. The file is accepted only with md5
// f5e5c600084a1f5cbd2214ad9884e179 (the build whose data the finishing reads by address) and is written to dst_path
// (temporary file + atomic rename).
#pragma once
#include <string>

namespace rcam84 {

enum class LibImportResult { Installed, WrongFile, NotFound, Error };

// src_path: a .so, .apk, .apkm or .zip. status: "installed (md5 OK)" / "wrong file (md5 ...)" / "not imported: ...".
LibImportResult import_library(const std::string &src_path, const std::string &dst_path, std::string *status);
// The same for the 7.1.015 library (md5 7c27ee64010d96106f4673ebcb68b5b1), which the RCam 7.1 night finishing
// (core/rcam71_jpeg.h) reads its tables from.
LibImportResult import_library71(const std::string &src_path, const std::string &dst_path, std::string *status);

// status of an installed library: "installed (md5 OK)", "not installed" or "wrong file (md5 ...)"
std::string library_status(const std::string &path, bool *ok = nullptr);
std::string library71_status(const std::string &path, bool *ok = nullptr);

}  // namespace rcam84
