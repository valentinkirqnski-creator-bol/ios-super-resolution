// SPDX-License-Identifier: Apache-2.0
// Plain C++ replacement of the JNI entries the MFSR mobile path calls (RawLens
// tools/sr-pipeline/src/main/cpp/srp_jni.cpp + srp_host.cpp, SrpBridge.kt wrappers):
// context create/destroy, residents, images, generic dispatch, batches. Same srp calls,
// same argument packing; no JNI.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "rawlens_mfsr.h"

namespace srp { struct Context; }

namespace rawlens::mfsr::detail {

// SrpBridge.SAMPLED / STORAGE: minimum-size entries that bind an image.
constexpr int64_t kSampled = -1;
constexpr int64_t kStorage = -2;

class Gpu {
 public:
  explicit Gpu(const SpirvFn& spirv) : spirv_fn_(spirv) {}
  ~Gpu();
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;

  bool Create(std::string* err);         // SrpBridge.nativeCreate
  void Destroy();                        // SrpBridge.nativeDestroy
  srp::Context* ctx() const { return ctx_; }
  std::string DeviceInfo() const;

  // SPIR-V modules by base name (loaded once through SpirvFn, interned in the context).
  bool Has(const std::string& name);     // non-empty SPIR-V available
  VkShaderModule Module(const std::string& name);  // VK_NULL_HANDLE when missing

  int64_t CreateResident(int64_t count);          // nativeCreateResident (zero-filled, pooled)
  int64_t CreateHostResident(int64_t count);      // nativeCreateHostResident (uninitialised)
  int FreeResident(int64_t r);
  int UploadResident(int64_t r, const float* in, int64_t count);
  int DownloadResident(int64_t r, float* out, int64_t count);
  float* MapResident(int64_t r, int64_t count);   // nativeMapResident
  void UnmapResident(int64_t r);
  int64_t CreateImage(int w, int h, int channels); // nativeCreateImage (negative handle, 0 = fail)
  void FreeImage(int64_t image);

  // nativeDispatchRes: bindings res[i] (>= mins[i] floats, or images with kSampled/kStorage),
  // 32 push words, `groups` = x | (y << 16) groups of `local_size`.
  int DispatchRes(VkShaderModule module, const std::vector<int64_t>& res, const std::vector<int64_t>& mins,
                  const int32_t* push, int local_size, int groups);
  // SrpBridge.dispatchRes: grid-stride groups for `items` invocations (local 256, cap 65535).
  int DispatchItems(VkShaderModule module, const std::vector<int64_t>& res, const std::vector<int64_t>& mins,
                    const int32_t* push, int64_t items, int local_size = 256);
  // SrpBridge.dispatch2d: w x h grid in 16x16 groups.
  int Dispatch2d(VkShaderModule module, const std::vector<int64_t>& res, const std::vector<int64_t>& mins,
                 const int32_t* push, int w, int h);

  int BatchBegin(int slot);
  int BatchSubmit();
  int BatchWait(int slot);

 private:
  SpirvFn spirv_fn_;
  srp::Context* ctx_ = nullptr;
  struct Mod { std::vector<uint32_t> words; VkShaderModule module = VK_NULL_HANDLE; bool loaded = false; };
  std::map<std::string, Mod> modules_;
};

}  // namespace rawlens::mfsr::detail
