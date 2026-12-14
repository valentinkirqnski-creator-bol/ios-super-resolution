// zip_extract.h - unpack a .zip (stored / deflate entries, no ZIP64, no encryption) into a directory. For the app's
// Settings imports (e.g. a compiled Core ML model folder sent as a .zip). Entry names with "..", absolute paths or
// backslashes are refused; "__MACOSX/" and "._*" entries are skipped.
#pragma once

#include <string>

namespace hhsr {

// Extract every entry of zip_path below dst_dir (created). false + why on any error (dst_dir may hold a part).
bool zip_extract_all(const std::string &zip_path, const std::string &dst_dir, std::string *why);

}  // namespace hhsr
