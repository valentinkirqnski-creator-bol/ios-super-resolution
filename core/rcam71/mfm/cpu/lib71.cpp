// lib71.cpp - the one copy of the 7.1.015 library's bytes a merge reads its tuning from.
#include "lib71.h"

namespace rcam71m {

LibData LIB;

void lib71_release() {
    std::vector<uint8_t>().swap(LIB.bytes);
    LIB.path.clear();
}

}  // namespace rcam71m
