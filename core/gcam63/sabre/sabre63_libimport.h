// sabre63_libimport.h - installs Google Camera 6.3.017's libgcam_jni.so (arm64) on the phone. The library is NEVER part
// of the repository or the IPA: the user imports it once in Settings, either the .so itself or the GCam 6.3.017 APK
// (lib/arm64-v8a/libgcam_jni.so is extracted: ZIP central directory, stored or deflate entries). The file is accepted
// only with the md5 the SABRE engine and the finishing port read their tuning data for
// (6e0c8ea2fa3a28e2f913458ea2b0bc16, libdata.h kLibGcamMd5), and is written to dst_path (atomic rename).
#pragma once
#include <string>

namespace sabre63 {

enum class LibImportResult { Installed, WrongFile, NotFound, Error };

// src_path: a .so or an .apk / .zip. status: "Library: installed (md5 OK)" / "wrong file (md5 ...)" / an error text.
LibImportResult import_gcam_library(const std::string &src_path, const std::string &dst_path, std::string *status);

// status line of an installed library: "installed (md5 OK)", "not installed" or "wrong file (md5 ...)"
std::string gcam_library_status(const std::string &path, bool *ok = nullptr);

}  // namespace sabre63
