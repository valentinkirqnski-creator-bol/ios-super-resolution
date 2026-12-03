// test_libimport84 - the app's library importer (core/gcam84/sabre/sabre84_libimport.cpp) on the PC.
// usage: test_libimport84 <src: .so | .apk | .apkm | any file> <dst path>
// Prints the import result and the status of the installed file; exit 0 when installed with the right md5.
#include <cstdio>
#include <string>

#include "../../core/gcam84/sabre/sabre84_libimport.h"

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: test_libimport84 <src> <dst>\n"); return 2; }
    std::string st;
    const sabre84::LibImportResult r = sabre84::import_gcam84_library(argv[1], argv[2], &st);
    const char *rn = r == sabre84::LibImportResult::Installed ? "Installed"
                   : r == sabre84::LibImportResult::WrongFile ? "WrongFile"
                   : r == sabre84::LibImportResult::NotFound  ? "NotFound" : "Error";
    bool ok = false;
    const std::string s2 = sabre84::gcam84_library_status(argv[2], &ok);
    std::printf("import: %s (%s)\nstatus of %s: %s\n", rn, st.c_str(), argv[2], s2.c_str());
    return (r == sabre84::LibImportResult::Installed && ok) ? 0 : 1;
}
