// test_libimport - PC check of the app's library importer (core/gcam63/sabre/sabre63_libimport.cpp).
// usage: test_libimport <src (.so / .apk / .zip)> <dst> ; prints the status line
#include <cstdio>

#include "../../core/gcam63/sabre/sabre63_libimport.h"

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    std::remove(argv[2]);
    std::string st;
    const auto r = sabre63::import_gcam_library(argv[1], argv[2], &st);
    std::printf("import: %d  %s\n", (int)r, st.c_str());
    std::printf("status: %s\n", sabre63::gcam_library_status(argv[2]).c_str());
    return r == sabre63::LibImportResult::Installed ? 0 : 1;
}
