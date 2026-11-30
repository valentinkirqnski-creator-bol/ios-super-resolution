// SPDX-License-Identifier: Apache-2.0
// JNI-free port of the srp_jni.cpp / srp_host.cpp entries used by the MFSR mobile path.
#include "mfsr_gpu.h"

#include <algorithm>

#include "srp_context.h"
#include "srp_dispatch.h"
#include "srp_pipeline.h"

namespace rawlens::mfsr::detail {

Gpu::~Gpu() { Destroy(); }

// Java_..._nativeCreate
bool Gpu::Create(std::string* err) {
  srp::Context* ctx = nullptr;
  const srp::Status s = srp::Create(&ctx);
  if (s != srp::Status::kOk || ctx == nullptr) {
    if (err) *err = "srp::Create failed with status " + std::to_string(static_cast<int>(s));
    return false;
  }
  ctx_ = ctx;
  return true;
}

// Java_..._nativeDestroy (modules and pipelines are context-owned).
void Gpu::Destroy() {
  if (ctx_ != nullptr) srp::Destroy(ctx_);
  ctx_ = nullptr;
  for (auto& kv : modules_) kv.second.module = VK_NULL_HANDLE;
}

std::string Gpu::DeviceInfo() const { return srp::DeviceInfo(ctx_); }

bool Gpu::Has(const std::string& name) {
  Mod& m = modules_[name];
  if (!m.loaded) {
    m.loaded = true;
    if (spirv_fn_) m.words = spirv_fn_(name);
  }
  return !m.words.empty();
}

VkShaderModule Gpu::Module(const std::string& name) {
  if (!Has(name) || ctx_ == nullptr) return VK_NULL_HANDLE;
  Mod& m = modules_[name];
  if (m.module == VK_NULL_HANDLE) {
    m.module = srp::SrpInternModule(ctx_, reinterpret_cast<const uint8_t*>(m.words.data()), m.words.size() * 4);
  }
  return m.module;
}

int64_t Gpu::CreateResident(int64_t count) {
  if (ctx_ == nullptr || count <= 0) return 0;
  return srp::SrpCreateResident(ctx_, static_cast<size_t>(count));
}

int64_t Gpu::CreateHostResident(int64_t count) {
  if (ctx_ == nullptr || count <= 0) return 0;
  return srp::SrpCreateHostResident(ctx_, static_cast<size_t>(count));
}

int Gpu::FreeResident(int64_t r) {
  if (ctx_ == nullptr) return static_cast<int>(srp::Status::kInitFailed);
  return static_cast<int>(srp::SrpFreeResident(ctx_, r));
}

int Gpu::UploadResident(int64_t r, const float* in, int64_t count) {
  if (ctx_ == nullptr || in == nullptr || count <= 0) return static_cast<int>(srp::Status::kInitFailed);
  return static_cast<int>(srp::SrpUploadResident(ctx_, r, in, static_cast<size_t>(count)));
}

int Gpu::DownloadResident(int64_t r, float* out, int64_t count) {
  if (ctx_ == nullptr || out == nullptr || count <= 0) return static_cast<int>(srp::Status::kInitFailed);
  return static_cast<int>(srp::SrpDownloadResident(ctx_, r, out, static_cast<size_t>(count)));
}

float* Gpu::MapResident(int64_t r, int64_t count) {
  return const_cast<float*>(srp::SrpMapResident(ctx_, r, static_cast<size_t>(count)));
}

void Gpu::UnmapResident(int64_t r) { srp::SrpUnmapResident(ctx_, r); }

int64_t Gpu::CreateImage(int w, int h, int channels) {
  return srp::SrpCreateImage(ctx_, static_cast<uint32_t>(w), static_cast<uint32_t>(h), static_cast<uint32_t>(channels));
}

void Gpu::FreeImage(int64_t image) { srp::SrpFreeImage(ctx_, image); }

// Java_..._nativeDispatchRes
int Gpu::DispatchRes(VkShaderModule module, const std::vector<int64_t>& handles, const std::vector<int64_t>& mins,
                     const int32_t* push, int local_size, int groups) {
  if (ctx_ == nullptr || push == nullptr || local_size <= 0 || groups <= 0) {
    return static_cast<int>(srp::Status::kInitFailed);
  }
  const size_t n = handles.size();
  if (n == 0 || n > srp::kMaxStorageBuffers || mins.size() != n) return static_cast<int>(srp::Status::kInitFailed);
  std::vector<VkBuffer> bufs(n, VK_NULL_HANDLE);
  // Negative handles are images: minimum -1 binds sampled, -2 storage.
  std::vector<VkImageView> views(n, VK_NULL_HANDLE);
  uint32_t kinds = 0;
  for (size_t i = 0; i < n; ++i) {
    if (handles[i] < 0 && (mins[i] == kSampled || mins[i] == kStorage)) {
      views[i] = srp::SrpImageView(ctx_, handles[i]);
      kinds |= static_cast<uint32_t>(-mins[i]) << (2 * i);
      continue;
    }
    if (mins[i] < 0 || srp::SrpResidentBuffer(ctx_, handles[i], static_cast<size_t>(mins[i]), &bufs[i]) != srp::Status::kOk) {
      return static_cast<int>(srp::Status::kInitFailed);
    }
  }
  if (module == VK_NULL_HANDLE) return static_cast<int>(srp::Status::kDispatchFailed);
  int32_t words[32];
  std::copy(push, push + 32, words);
  return static_cast<int>(srp::SrpDispatchGroups(ctx_, bufs.data(), static_cast<uint32_t>(n), words, sizeof(words),
      static_cast<uint32_t>(local_size), static_cast<uint32_t>(groups) & 0xffffu, module, views.data(), kinds,
      std::max(1u, static_cast<uint32_t>(groups) >> 16)));
}

// SrpBridge.dispatchRes
int Gpu::DispatchItems(VkShaderModule module, const std::vector<int64_t>& res, const std::vector<int64_t>& mins,
                       const int32_t* push, int64_t items, int local_size) {
  if (items <= 0) return static_cast<int>(srp::Status::kInitFailed);
  const int groups = static_cast<int>(std::min<int64_t>(65535, (items + local_size - 1) / local_size));
  return DispatchRes(module, res, mins, push, local_size, groups);
}

// SrpBridge.dispatch2d
int Gpu::Dispatch2d(VkShaderModule module, const std::vector<int64_t>& res, const std::vector<int64_t>& mins,
                    const int32_t* push, int w, int h) {
  return DispatchRes(module, res, mins, push, 256, ((w + 15) / 16) | (((h + 15) / 16) << 16));
}

int Gpu::BatchBegin(int slot) { return static_cast<int>(srp::SrpBatchBegin(ctx_, static_cast<uint32_t>(slot))); }
int Gpu::BatchSubmit() { return static_cast<int>(srp::SrpBatchSubmit(ctx_)); }
int Gpu::BatchWait(int slot) { return static_cast<int>(srp::SrpBatchWait(ctx_, static_cast<uint32_t>(slot))); }

}  // namespace rawlens::mfsr::detail
