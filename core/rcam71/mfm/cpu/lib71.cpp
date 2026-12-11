// lib71.cpp - app: the single definitions of the 7.1 merge internals' globals (the reference defines LibData LIB once
// in the MFM merge and once more in the Wiener merge, and the GPU model's settings / tables in the MFM merge; one
// binary holds both merges here, so they share one LIB, loaded from the same file: nothing they compute changes).
#include "lib71.h"

#include <string>
#include <vector>

#include "gpu71.h"
#include "../../../rcam84/mfm/mfm84_alu.h"

namespace rcam71m {

LibData LIB;
namespace gpu {
Settings S;
AluTables ALU;
}  // namespace gpu

bool alu71_load(const std::string &alu_path, std::string &err) {
    if (gpu::ALU.ok) return true;
    if (alu_path.empty()) { err = "GPU model tables: no path (Resources/rcam84/mfm84_alu.bin)"; return false; }
    mfm84::AluBlob84 b;
    std::string why;
    if (!b.open(alu_path, &why)) { err = "GPU model tables: " + why; return false; }
    std::vector<uint8_t> blob(b.raw_bytes());
    if (!b.inflate_into(blob.data(), blob.size(), &why)) { err = "GPU model tables: " + why; return false; }
    gpu::AluTables &A = gpu::ALU;
    A.blob.swap(blob);
    A.alu = A.blob.data();
    A.unorm8_filt = (const float *)(A.alu + (uint32_t)sb84_alu_i32(A.alu, SB84_H_UNORM8));
    A.unorm10_filt = (const float *)(A.alu + (uint32_t)sb84_alu_i32(A.alu, SB84_H_UNORM10));
    A.ok = true;       // sqrt / rsqrt / rcp deviation tables
    A.exp_ok = true;   // exp2 deviation tables
    return true;
}

void lib71_release() {
    std::vector<uint8_t>().swap(LIB.bytes);
    LIB.path.clear();
    gpu::AluTables &A = gpu::ALU;
    std::vector<uint8_t>().swap(A.blob);
    A.alu = nullptr;
    A.unorm8_filt = A.unorm10_filt = nullptr;
    A.ok = A.exp_ok = false;
}

}  // namespace rcam71m
