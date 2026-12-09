// SPDX-License-Identifier: Apache-2.0
// RawLens MFSR default path in plain C++ (see rawlens_mfsr.h). Mirrors, in order:
//   cli/Main.kt merge()                 -> Merge() below (frame ingest, hot pixels, SceneNoise,
//                                          NoiseLutGen, BurstConfig, SrTuning "app", tail)
//   stages/VulkanPipeline.kt run()      -> the MobileMerge dispatch (always taken by the app recipe)
//   stages/MobileMerge.kt               -> class MobileMerge
//   stages/GreenNormalTile.kt (resident) -> class GreenNormalTile (1x online green fit)
// GPU work: unchanged RawLens shaders through the vendored srp layer (mfsr_gpu.*).
#include "rawlens_mfsr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "mfsr_cpu.h"
#include "mfsr_gpu.h"

#pragma STDC FP_CONTRACT OFF

namespace rawlens::mfsr {
namespace detail {
namespace {

using Clock = std::chrono::steady_clock;
double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Kotlin exceptions (require/check/ok) become Failure; Merge() turns them into `err`.
struct Failure : std::runtime_error { using std::runtime_error::runtime_error; };

std::string Fmt(const char* f, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof(buf), f, ap);
  va_end(ap);
  return buf;
}

// Shortest round-tripping decimal of a float (close to Kotlin's Float.toString for logs).
std::string ShortFloat(float v) {
  char buf[48];
  for (int p = 1; p <= 9; ++p) {
    std::snprintf(buf, sizeof(buf), "%.*g", p, static_cast<double>(v));
    if (std::strtof(buf, nullptr) == v) break;
  }
  return buf;
}

class Log {
 public:
  void Line(const std::string& s) {
    std::lock_guard<std::mutex> lock(mu_);
    text_ += s;
    text_ += '\n';
  }
  std::string Text() {
    std::lock_guard<std::mutex> lock(mu_);
    return text_;
  }
 private:
  std::mutex mu_;
  std::string text_;
};

// Debug only (not part of the API): RAWLENS_MFSR_DUMP=<dir> writes the CLI's SRP_R_DUMP files.
const char* DumpDir() {
  const char* d = std::getenv("RAWLENS_MFSR_DUMP");
  return d != nullptr && d[0] != '\0' ? d : nullptr;
}
void WriteFloats(const std::string& path, const float* v, size_t n) {
  if (FILE* f = std::fopen(path.c_str(), "wb")) {
    std::fwrite(v, 4, n, f);
    std::fclose(f);
  }
}

// 32 push words; floats by raw bits (MobileMerge.push).
struct Push {
  int32_t w[32] = {};
  Push& I(int idx, int v) { w[idx] = v; return *this; }
  Push& F(int idx, float v) { std::memcpy(&w[idx], &v, 4); return *this; }
};

int32_t FloatBits(float v) { int32_t b; std::memcpy(&b, &v, 4); return b; }
float BitsFloat(int32_t b) { float v; std::memcpy(&v, &b, 4); return v; }

// PipelineConfig + AlignLoopConfig for the app recipe (fields the mobile path reads).
struct Config {
  float scale = 1.f;
  std::vector<int> factors{1, 2, 4, 4};     // fine-to-coarse
  std::vector<int> tile_sizes;              // fine-to-coarse
  std::vector<int> search_radii{1, 4, 4, 4};
  bool l1_metric(int c) const { return c == 0; }  // AlignLoopConfig.metrics: L1 finest, L2 else
  int ica_iterations = 3;
  bool ica_clip = true;
  // KernelParams
  float k_detail = 0, k_denoise = 0, d_th = 0, d_tr = 0, k_stretch = 3.f, k_shrink = 2.f, k_min = 0.64f;
  float weak_edge_noise = 0.f, flat_sigma = 0.f;
  float alpha[4] = {}, beta[4] = {};
  // RobustnessParams
  float t = 0.12f, s1 = 2.f, s2 = 12.f, mt = 0.8f, s3_rho = 0.1f, s3_k = 16.f;
  bool noise_correction = true, s3 = true;
  std::vector<float> sigma_sq{0.f, 0.f}, d_sq{0.f, 0.f};
  float wb[2] = {1.f, 1.f};
  float chroma_scale = 1.f;
  float grain_retention = 0.5f;
  bool noise_evening = true, lateral_ca = true, ghost_grow = true, black_pedestal = true;
  float blur_gamma = 1.f;
  bool rexture = false;   // srpipeline.rexture system property (Main: "1" at 1x)
};

constexpr float kGhostVisibility = 100.f;   // VulkanPipeline.GHOST_VISIBILITY
constexpr float kNoiseEvenRange = 2.f;      // VulkanPipeline.NOISE_EVEN_RANGE
constexpr float kMinCornerShiftPx = 0.1f;   // LateralCa.MIN_CORNER_SHIFT_PX

void Ok(const char* what, int rc) {
  if (rc != 0) throw Failure(Fmt("MobileMerge: %s failed with status %d", what, rc));
}

// ---------------------------------------------------------------- GreenNormalTile.kt (resident)
class GreenNormalTile {
 public:
  GreenNormalTile(Gpu* gpu, VkShaderModule solve, int width, int height, int tile, int frame_count)
      : gpu_(gpu), solve_(solve), width_(width), height_(height), frame_count_(frame_count) {
    if (frame_count <= 0) throw Failure("GreenNormalTile: frameCount must be > 0");
    fw_ = (width + tile - 1) / tile;
    fh_ = (height + tile - 1) / tile;
    pixels_ = width * height;
    counts_[0] = 1; counts_[1] = pixels_; counts_[2] = 2LL * fw_ * fh_; counts_[3] = pixels_ / 4LL;
    counts_[4] = 9LL * pixels_ / 4;
    quantum_ = static_cast<float>(std::max(1, std::min(2048, 32767 / frame_count)));
    const int companions = std::max(frame_count - 1, 1);
    off_quantum_ = std::max(std::min(std::min(256.f, 4.f * (511 / companions)), 16.f * (127 / companions)), 1.f);
    if (!(width % 2 == 0 && height % 2 == 0)) throw Failure("Failed requirement.");
    for (int i = 0; i < 5; ++i) {
      if (i == 1) continue;
      residents_[i] = gpu_->CreateResident(counts_[i]);
      if (residents_[i] == 0) { Close(); throw Failure("Check failed."); }
    }
    const int32_t init[25] = {4, width, height, 0, 0, width, 0, 0, width, height, 0, 0,
                              width, height, 1, tile, fw_, fh_, 0, 0, FloatBits(quantum_), width / 2, 0, 0,
                              FloatBits(off_quantum_)};
    std::copy(init, init + 25, push_);
  }
  ~GreenNormalTile() { Close(); }

  // recordImages (green_gather.comp), may run inside a batch.
  void RecordImages(VkShaderModule gather, int64_t cd, int64_t field, int64_t rob) {
    if (++frames_ > frame_count_) throw Failure("GreenNormalTile: too many frames");
    const bool first = frames_ == 1;
    push_[0] = first ? 4 : 5;
    Ok("greenFit", gpu_->Dispatch2d(gather, {cd, field, rob, residents_[4]}, {kSampled, kSampled, kSampled, counts_[4]},
                                    push_, first ? width_ : width_ / 2, first ? height_ : height_ / 2));
  }

  void SolveResident(int64_t rgb, int64_t scratch, float alpha, float beta, float pedestal, const float wb[2], Log* log) {
    Push params;
    const int32_t v[10] = {width_, height_, 0, FloatBits(alpha), FloatBits(beta), FloatBits(quantum_),
                           FloatBits(off_quantum_), FloatBits(pedestal), FloatBits(wb[0]), FloatBits(wb[1])};
    std::copy(v, v + 10, params.w);
    const auto start = Clock::now();
    for (int pass = 0; pass <= 3; ++pass) {
      params.w[2] = pass;
      Ok("greenSolve", gpu_->DispatchItems(solve_, {residents_[4], rgb, scratch}, {counts_[4], 3LL * pixels_, 2LL * pixels_},
                                           params.w, pixels_));
    }
    int64_t sum = 0;
    for (int i = 0; i < 5; ++i) sum += counts_[i];
    log->Line(Fmt("sr-pipeline: resident fit accumulation %.2f ms; three updates and apply %.2f ms; extra buffers %.2f MiB",
                  0.0, MsSince(start), (sum - counts_[1]) * 4 / 1048576.0));
  }

  void Close() {
    for (int64_t& r : residents_) if (r != 0) { gpu_->FreeResident(r); r = 0; }
  }

 private:
  Gpu* gpu_;
  VkShaderModule solve_;
  int width_, height_, frame_count_, fw_ = 0, fh_ = 0, pixels_ = 0, frames_ = 0;
  int64_t counts_[5] = {};
  int64_t residents_[5] = {};
  float quantum_ = 1.f, off_quantum_ = 1.f;
  int32_t push_[32] = {};
};

// ---------------------------------------------------------------- MobileMerge.kt
class MobileMerge {
 public:
  // Comparison frame decode thunk (Kotlin `(ByteBuffer) -> Array<FloatArray>` + HotPixels.correct):
  // fills the w*h normalised floats at `dst` (the frame's mapped upload buffer).
  using Decode = std::function<void(int f, float* dst)>;

  // analysis = Analyze(): registration + rejection only (no accumulators, no merge-only buffers).
  MobileMerge(Gpu* gpu, const Config& config, GreenNormalTile* green_fit, int w, int h, int frames, Log* log,
              bool analysis = false)
      : gpu_(gpu), config_(config), green_fit_(green_fit), w_(w), h_(h), frames_(frames), log_(log), analysis_(analysis) {
    scale_ = config.scale;
    out_w_ = static_cast<int>(w * scale_);
    out_h_ = static_cast<int>(h * scale_);
    px_ = static_cast<int64_t>(w) * h;
    gw_ = w / 2; gh_ = h / 2;
    n_ = static_cast<int64_t>(gw_) * gh_;
    out_px_ = static_cast<int64_t>(out_w_) * out_h_;
    total_ = 3 * out_px_;
    tile_ = config.tile_sizes.front();
    levels_ = static_cast<int>(config.factors.size());

    for (int i = 0; i < 2; ++i) frame_res_[i] = Res(px_);
    for (int i = 0; i < 2; ++i) frame_map_[i] = MapOf(frame_res_[i], px_);
    // fp16 storage: every writer's twin + R16F/RGBA16F sampled+storage (probed on 1x1 images).
    bool has_half = true;
    for (const char* n : kHalfNames) has_half = has_half && gpu_->Has(std::string(n) + "_h");
    half_ = has_half;
    if (half_) {
      for (int c : {1, 4}) {
        const int64_t r = gpu_->CreateImage(1, 1, c | 0x100);
        if (r != 0) gpu_->FreeImage(r);
        if (r == 0) { half_ = false; break; }
      }
      if (!half_) log_->Line("sr-pipeline mobile: fp16 images unsupported, using fp32");
    }
    raw_half_ = false;  // VulkanPipeline.halfRaw default off
    shapes_ = PyramidShapes(Padded(h), Padded(w), config.factors);
    for (int i = 0; i < 2; ++i) raw_img_[i] = Image(w, h, 1);
    cd_img_ = Image(Padded(w), Padded(h), 1);
    for (auto& s : shapes_) ref_levels_.push_back(Image(s.second, s.first, 1));
    for (auto& s : shapes_) mov_levels_.push_back(Image(s.second, s.first, 1));
    ftx_ = TilesX(levels_ - 1);
    fty_ = TilesY(levels_ - 1);
    flow_n_ = 2LL * ftx_ * fty_;
    for (int p = 0; p < levels_; ++p) hess_res_.push_back(Res(4LL * TilesX(p) * TilesY(p)));
    for (int p = 0; p < levels_ - 1; ++p) coarse_flow_.push_back(Res(2LL * TilesX(p) * TilesY(p)));
    int64_t max_tiles = 0;
    for (int p = 0; p < levels_; ++p) max_tiles = std::max<int64_t>(max_tiles, static_cast<int64_t>(TilesX(p)) * TilesY(p));
    tie_res_ = Res(max_tiles);
    for (int i = 0; i < 2; ++i) flow_res_[i] = Res(flow_n_);
    for (int i = 0; i < 2; ++i) flow_map_[i] = MapOf(flow_res_[i], flow_n_);
    field_img_ = Image(ftx_, fty_, 4);
    green_img_ = mov_levels_.back();
    cov_img_ = HalfImage(gw_, gh_, 4);
    ref_img_ = HalfImage(gw_, gh_, 4);
    kern_grey_ = HalfImage(gw_, gh_, 1);
    r_tmp_ = HalfImage(gw_, gh_, 1);
    ghost_ = HalfImage(gw_, gh_, 1);
    work_ = HalfImage(gw_, gh_, 1);
    r_img_ = HalfImage(gw_, gh_, 1);
    score_w_ = std::max(1, w / 8);
    score_h_ = std::max(1, h / 8);
    scores_ = Res(static_cast<int64_t>(score_w_) * score_h_);
    coverage_ = Res(n_);
    hf_img_ = config.s3 ? HalfImage(gw_, gh_, 1) : kern_grey_;
    bool has_acc = true;
    for (const char* n : kAccNames) has_acc = has_acc && gpu_->Has(std::string(n) + "_a");
    packed_acc_ = half_ && has_acc;  // VulkanPipeline.halfAcc default on
    acc_res_ = packed_acc_ && !analysis_ ? Host(total_) : 0;
    num_res_ = packed_acc_ || analysis_ ? 0 : Host(total_);
    den_res_ = packed_acc_ || analysis_ ? 0 : Host(total_);
    evening_ = !analysis_ && config.noise_evening && gpu_->Has("noise_even");
    even_acc_ = evening_ ? Res(4 * n_) : 0;
    rexture_ = !analysis_ && config.rexture && scale_ == 1.f && gpu_->Has("rexture_fit");
    fit_plane_size_ = rexture_ ? 2 * px_ : 2;
    fit_weight_size_ = rexture_ ? n_ : 1;
    fit_bg_ = Res(fit_plane_size_);
    fit_center_ = Res(fit_plane_size_);
    fit_axial_ = Res(fit_plane_size_);
    fit_diagonal_ = Res(fit_plane_size_);
    fit_w_ = Res(fit_weight_size_);
    lut_n_ = static_cast<int>(config.sigma_sq.size());
    {
      std::vector<float> lut(config.sigma_sq);
      lut.insert(lut.end(), config.d_sq.begin(), config.d_sq.end());
      lut_res_ = Upload(lut);
    }
    ab_res_ = Upload({config.alpha[0], config.alpha[1], config.alpha[2], config.alpha[3],
                      config.beta[0], config.beta[1], config.beta[2], config.beta[3]});
    kp_res_ = Upload({config.k_detail, config.k_denoise, config.d_th, config.d_tr, config.k_stretch, config.k_shrink,
                      BitsFloat(1) /* LINEAR selection */, BitsFloat(0) /* iso false */, config.k_min,
                      config.weak_edge_noise, config.flat_sigma});
    fir_taps_ = HalfBandTaps(kFirRadius);
    green_weights_ = LumaFrameWeights(frames, config.grain_retention);
  }

  ~MobileMerge() { Close(); }

  // MobileMerge.run: `reference` = the reference's normalised rows (resident until the final
  // gather). `release_inputs` is called once the reference and the decoders are no longer
  // needed (before the finish stage, the memory peak), so the caller can free them.
  // Analysis mode output per comparison frame (pipeline orientation): the regularised flow
  // uploaded to the merge, the rob_ map merge_app samples (robustness x blur) and the blur weight.
  struct FrameOut { std::vector<float> flow, weight; float blur = 1.f, green = 1.f; };
  struct AnalysisOut { std::vector<FrameOut> frames; std::vector<float> coverage; int ftx = 0, fty = 0, gw = 0, gh = 0; };

  void Run(const std::vector<float>& reference, int comparisons, const Decode& decode, std::vector<float>* output,
           bool keep_masks, std::vector<std::vector<float>>* masks, const ProgressFn& progress,
           const std::function<void()>& release_inputs, AnalysisOut* analysis = nullptr) {
    const float sharp_a = (config_.alpha[1] + config_.alpha[3]) / 2.f;
    const float sharp_b = (config_.beta[1] + config_.beta[3]) / 2.f;
    const float* ref = reference.data();
    // Reference CPU stats on worker threads (pedestal, sharpness), like the Kotlin pool.
    std::shared_future<PedestalEstimate> ped_future = std::async(std::launch::async, [&] {
      return config_.black_pedestal && !analysis_ ? BlackPedestalEstimate(ref, h_, w_, config_.alpha, config_.beta)
                                                  : PedestalEstimate{};
    }).share();
    std::shared_future<double> energy_future = std::async(std::launch::async, [&] {
      return config_.blur_gamma > 0.f ? FrameSharpnessEnergy(ref, h_, w_, sharp_a, sharp_b) : 0.0;
    }).share();
    struct Ready { float blur = 1.f; };
    // prepare(f): decode frame f straight into its upload buffer (slot f & 1), sharpness weight.
    auto prepare = [&](int f) {
      return std::async(std::launch::async, [&, f] {
        float* rows = frame_map_[f & 1];
        decode(f, rows);
        const double energy = config_.blur_gamma > 0.f ? FrameSharpnessEnergy(rows, h_, w_, sharp_a, sharp_b) : 0.0;
        const double eref = energy_future.get();
        Ready r;
        if (eref > 0.0) {
          r.blur = FrameSharpnessWeight(energy, eref, config_.blur_gamma);
          log_->Line(Fmt("sr-pipeline frame sharpness %.3f of reference -> weight %.3f", energy / eref, r.blur));
        }
        return r;
      });
    };
    const int last = comparisons;
    std::future<Ready> first;
    if (last > 0) first = prepare(1);
    Pack(ref, frame_map_[0]);
    Begin(2);
    Pyramid(0, ref_levels_);
    for (int p = 0; p < levels_; ++p) {
      Run("hess_img", gpu_->Module("hess_img"), {ref_levels_[p], hess_res_[p]}, {kSampled, 4LL * TilesX(p) * TilesY(p)},
          Push().I(0, shapes_[p].second).I(1, shapes_[p].first).I(3, TilesX(p) * TilesY(p)).I(5, TileOf(p)).I(12, TilesX(p)),
          static_cast<int64_t>(TilesX(p)) * TilesY(p));
    }
    Submit();
    Begin(0);
    Run2d("ref_stats", {raw_img_[0], ref_img_}, {kSampled, kStorage}, Push().I(0, gw_).I(1, gh_), gw_, gh_);
    if (config_.s3) {
      Run2d("ref_hf", {ref_img_, hf_img_}, {kSampled, kStorage},
            Push().I(0, gw_).I(1, gh_).F(15, config_.s3_rho).F(16, config_.s3_k)
                .F(17, config_.alpha[0]).F(18, config_.alpha[1]).F(19, config_.alpha[2])
                .F(20, config_.beta[0]).F(21, config_.beta[1]).F(22, config_.beta[2]), gw_, gh_);
    }
    SetFlow(0, std::vector<float>(flow_n_, 0.f));
    MotionFieldDispatch(0);
    Window(work_, r_img_, 0, 3, 0, 0);  // r = 1
    if (last > 0) {
      Run2d("unblocker", {raw_img_[0], scores_}, {kSampled, static_cast<int64_t>(score_w_) * score_h_},
            Push().I(0, w_).I(1, h_).F(7, sharp_a).F(8, sharp_b), score_w_, score_h_);
    }
    if (!analysis_ && (green_fit_ != nullptr || rexture_ || evening_)) MergeFrame(0, true);
    if (!analysis_ && last == 0) MergeFrame(0, false);
    Submit();
    auto align_async = [&](int f) {
      Begin(2 + (f & 1));
      Pyramid(f & 1, mov_levels_);
      Align(f & 1);
      Submit();
    };
    Ready current;
    if (last > 0) current = first.get();
    if (last > 0) align_async(1);
    // Structure-tensor confidence for the motion field.
    WaitFor(2);
    std::future<Ready> next;
    if (last > 1) next = prepare(2);
    std::vector<float> hess(4LL * ftx_ * fty_);
    Ok("motion confidence", gpu_->DownloadResident(hess_res_[levels_ - 1], hess.data(), static_cast<int64_t>(hess.size())));
    for (size_t i = 0; i < hess.size(); i += 4)  // MotionField init: a, b, c finite
      if (!std::isfinite(hess[i]) || !std::isfinite(hess[i + 1]) || !std::isfinite(hess[i + 2]))
        throw Failure("MotionField: Failed requirement.");
    const std::vector<float> field_weight = MotionFieldWeights(ftx_, fty_, hess.data());
    const char* dump = DumpDir();
    if (keep_masks) masks->assign(last, {});
    for (int f = 1; f <= last; ++f) {
      if (progress) progress("merge", static_cast<float>(f - 1) / static_cast<float>(last));
      const int slot = f & 1;
      WaitFor(slot + 2);
      std::vector<float> flow(flow_map_[slot], flow_map_[slot] + flow_n_);
      if (dump) WriteFloats(Fmt("%s/pre_%02d.f32", dump, f - 1), flow.data(), flow.size());
      const float blur = current.blur;
      // Queue the next alignment first: it keeps the GPU busy while the CPU regularises this flow.
      if (f < last) {
        current = next.get();
        if (f + 2 <= last) next = prepare(f + 2);
        align_async(f + 1);
      }
      for (float v : flow) if (!std::isfinite(v)) throw Failure("MotionField: non-finite flow");
      MotionRegularize(flow.data(), field_weight.data(), ftx_, fty_, config_.mt);
      SetFlow(slot, flow);
      Begin(slot);
      MotionFieldDispatch(slot);
      Robustness(slot, blur, f == 1);
      if (!analysis_) MergeFrame(f, false);
      Submit();
      if (dump) WriteFloats(Fmt("%s/flow_%02d_%dx%d.f32", dump, f - 1, ftx_, fty_), flow.data(), flow.size());
      if (analysis_) {
        // The rob_ map merge_app would sample (blur weight included): img_dump x 1 is a copy.
        FrameOut fo;
        fo.weight = DumpR(slot, 1.f);
        fo.blur = blur;
        fo.green = green_weights_[f];
        fo.flow = flow;
        if (dump) WriteFloats(Fmt("%s/w_%02d_%dx%d.f32", dump, f - 1, gw_, gh_), fo.weight.data(), fo.weight.size());
        analysis->frames.push_back(std::move(fo));
      } else if (dump) {
        // Debug: the exact rob_ map merge_app samples (blur weight included), to check Analyze.
        const std::vector<float> m = DumpR(slot, 1.f);
        WriteFloats(Fmt("%s/w_%02d_%dx%d.f32", dump, f - 1, gw_, gh_), m.data(), m.size());
      }
      if (dump || keep_masks) {
        // Same as the CLI's SRP_R_DUMP: the robustness map before the blur weight.
        std::vector<float> m = DumpR(slot, 1.f / blur);
        if (dump) WriteFloats(Fmt("%s/r_%02d_%dx%d.f32", dump, f - 1, gw_, gh_), m.data(), m.size());
        if (keep_masks) (*masks)[f - 1] = std::move(m);
      }
    }
    for (int s = 0; s <= 3; ++s) WaitFor(s);
    if (analysis_) {
      analysis->ftx = ftx_; analysis->fty = fty_; analysis->gw = gw_; analysis->gh = gh_;
      if (last > 0) {
        analysis->coverage.resize(n_);
        Ok("coverage", gpu_->DownloadResident(coverage_, analysis->coverage.data(), n_));
        if (dump) WriteFloats(Fmt("%s/accumulated_rejection_%dx%d.f32", dump, gw_, gh_), analysis->coverage.data(), n_);
      }
      energy_future.wait();
      ped_future.wait();
      if (release_inputs) release_inputs();
      return;  // no reference gather, no finish
    }
    if (last > 0) {
      if (dump) {
        std::vector<float> values(n_);
        Ok("coverage dump", gpu_->DownloadResident(coverage_, values.data(), n_));
        WriteFloats(Fmt("%s/accumulated_rejection_%dx%d.f32", dump, gw_, gh_), values.data(), values.size());
      }
      // The comparison uploads reuse both RAW slots. Restore the reference for the final gather.
      Pack(ref, frame_map_[0]);
      SetFlow(0, std::vector<float>(flow_n_, 0.f));
      Begin(0);
      Run2d("raw_image", {frame_res_[0], raw_img_[0]}, {px_, kStorage}, Push().I(0, w_).I(1, h_), w_, h_);
      MotionFieldDispatch(0);
      Window(work_, r_img_, 0, 3, 0, 0);
      MergeFrame(0, false);
      Submit();
      WaitFor(0);
    }
    if (progress) progress("finish", 0.f);
    float ped = 0.f;
    if (config_.black_pedestal) {
      const PedestalEstimate e = ped_future.get();
      log_->Line(Fmt("sr-pipeline black pedestal %.5f (R %.5f G %.5f B %.5f, se %.6f, %d blocks, neutral %s)",
                     e.pedestal, e.r, e.g, e.b, e.sigma, e.blocks, e.neutral ? "true" : "false"));
      ped = e.pedestal;
    }
    energy_future.wait();  // the reference CPU stats are done: the rows can go
    if (release_inputs) release_inputs();
    Finish(ped, output, progress);
  }

 private:
  // Copies rImg (x factor) to the host after the frame's batch (the CLI's SRP_R_DUMP path).
  std::vector<float> DumpR(int slot, float factor) {
    WaitFor(slot);
    const int64_t r = gpu_->CreateResident(n_);
    if (r == 0) throw Failure("MobileMerge: buffer allocation failed");
    Begin(slot);
    Run2d("img_dump", {r_img_, r}, {kSampled, n_}, Push().I(0, gw_).I(1, gh_).F(7, factor), gw_, gh_);
    Submit();
    WaitFor(slot);
    std::vector<float> m(n_);
    Ok("dump", gpu_->DownloadResident(r, m.data(), n_));
    gpu_->FreeResident(r);
    return m;
  }

  static constexpr const char* kHalfNames[8] = {"raw_image", "rob_means", "kern_cov", "ref_stats", "ref_hf",
                                                "rob_test", "rob_window", "kern_pre"};
  static constexpr const char* kAccNames[3] = {"merge_app", "merge_app_ref", "mfsr_divide"};
  static constexpr int kFirRadius = 7;  // greyMethod FIR7

  int Padded(int v) const { return (v + tile_ - 1) / tile_ * tile_; }
  int TileOf(int p) const { return config_.tile_sizes[levels_ - 1 - p]; }
  int TilesX(int p) const { return shapes_[p].second / TileOf(p); }
  int TilesY(int p) const { return shapes_[p].first / TileOf(p); }

  int64_t Own(int64_t r) {
    if (r == 0) throw Failure("MobileMerge: buffer allocation failed");
    owned_.push_back(r);
    return r;
  }
  int64_t Res(int64_t n) { return Own(gpu_->CreateResident(n)); }
  int64_t Host(int64_t n) { return Own(gpu_->CreateHostResident(n)); }
  float* MapOf(int64_t r, int64_t n) {
    float* b = gpu_->MapResident(r, n);
    if (b == nullptr) throw Failure("MobileMerge: map failed");
    mapped_.push_back(r);
    return b;
  }
  int64_t Image(int iw, int ih, int channels) {
    const int64_t i = gpu_->CreateImage(iw, ih, channels);
    if (i == 0) throw Failure("MobileMerge: image allocation failed");
    images_.push_back(i);
    return i;
  }
  int64_t HalfImage(int iw, int ih, int channels) { return Image(iw, ih, half_ ? (channels | 0x100) : channels); }
  int64_t Upload(const std::vector<float>& v) {
    const int64_t r = Res(static_cast<int64_t>(v.size()));
    Ok("upload", gpu_->UploadResident(r, v.data(), static_cast<int64_t>(v.size())));
    return r;
  }

  void Run(const char* what, VkShaderModule m, const std::vector<int64_t>& b, const std::vector<int64_t>& sizes,
           const Push& push, int64_t items) {
    Ok(what, gpu_->DispatchItems(m, b, sizes, push.w, items));
  }
  void Begin(int slot) { Ok("batch begin", gpu_->BatchBegin(slot)); }
  void Submit() { Ok("batch submit", gpu_->BatchSubmit()); }
  void WaitFor(int slot) { Ok("batch wait", gpu_->BatchWait(slot)); }

  // run2d: packed-accumulator twin, else fp16 twin (not raw_image unless rawHalf), else plain.
  void Run2d(const std::string& what, const std::vector<int64_t>& b, const std::vector<int64_t>& sizes,
             const Push& push, int grid_w, int grid_h) {
    VkShaderModule m = VK_NULL_HANDLE;
    auto in = [&](const char* const* names, int count) {
      for (int i = 0; i < count; ++i) if (what == names[i]) return true;
      return false;
    };
    if (packed_acc_ && in(kAccNames, 3)) m = gpu_->Module(what + "_a");
    if (m == VK_NULL_HANDLE && half_ && (what != "raw_image" || raw_half_) && in(kHalfNames, 8)) m = gpu_->Module(what + "_h");
    if (m == VK_NULL_HANDLE) m = gpu_->Module(what);
    if (m == VK_NULL_HANDLE) throw Failure("mobile module " + what + " missing");
    Ok(what.c_str(), gpu_->Dispatch2d(m, b, sizes, push.w, grid_w, grid_h));
  }

  // Raw image and finest grey level (with the aligner's circular padding) of frame [slot].
  void RawAndGrey(int slot, int64_t level0) {
    Run2d("raw_image", {frame_res_[slot], raw_img_[slot]}, {px_, kStorage}, Push().I(0, w_).I(1, h_), w_, h_);
    for (int mode = 0; mode <= 1; ++mode) {
      Push p;
      p.I(0, w_).I(1, h_).I(3, Padded(w_)).I(4, Padded(h_)).I(10, mode).I(11, kFirRadius);
      for (size_t j = 0; j < fir_taps_.size(); ++j) p.F(12 + static_cast<int>(j), fir_taps_[j]);
      Run2d("grey_fir_img", mode == 0 ? std::vector<int64_t>{raw_img_[slot], cd_img_} : std::vector<int64_t>{cd_img_, level0},
            {kSampled, kStorage}, p, Padded(w_), Padded(h_));
    }
  }

  // Grey and all pyramid levels of frame [slot] into [into] (coarse first).
  void Pyramid(int slot, const std::vector<int64_t>& into) {
    RawAndGrey(slot, into.back());
    for (int p = levels_ - 2; p >= 0; --p) {
      const int f = config_.factors[levels_ - 1 - p];
      const int oh = shapes_[p].first, ow = shapes_[p].second;
      if (f == 1) {
        Run2d("pyr_img", {into[p + 1], into[p]}, {kSampled, kStorage},
              Push().I(0, ow).I(1, oh).I(10, 1).I(17, 1).I(18, 1).F(19, 1.f), ow, oh);
        continue;
      }
      const std::vector<float> k = PyramidKernel(f);
      const int ks = static_cast<int>(k.size());
      for (int mode = 1; mode <= 2; ++mode) {
        const int width = mode == 1 ? shapes_[p + 1].second : ow;
        Push c;
        c.I(0, width).I(1, oh).I(10, mode).I(17, f).I(18, ks);
        for (int i = 0; i <= ks / 2; ++i) c.F(19 + i, k[ks / 2 + i]);
        Run2d("pyr_img", mode == 1 ? std::vector<int64_t>{into[p + 1], cd_img_} : std::vector<int64_t>{cd_img_, into[p]},
              {kSampled, kStorage}, c, width, oh);
      }
    }
  }

  void Tiles(const char* what, const std::vector<int64_t>& b, const std::vector<int64_t>& sizes, const Push& push, int count) {
    Ok(what, gpu_->DispatchRes(gpu_->Module(what), b, sizes, push.w, 64, std::min(count, 65535)));
  }

  // Coarse-to-fine block matching and ICA (AlignGpu.alignLevelsGpuResident), all on the GPU.
  void Align(int slot) {
    for (int p = 0; p < levels_; ++p) {
      const int c = levels_ - 1 - p;
      const int lh = shapes_[p].first, lw = shapes_[p].second;
      const int nx = TilesX(p), ny = TilesY(p), count = nx * ny, ts = TileOf(p);
      const int64_t flow = c == 0 ? flow_res_[slot] : coarse_flow_[p];
      const int64_t flow_size = 2LL * count;
      if (p == 0) {
        Run2d("flow_up", {flow, flow}, {flow_size, flow_size}, Push().I(0, nx).I(1, ny).I(10, 1), nx, ny);
      } else {
        const int f = config_.factors[c + 1];
        Run2d("flow_up", {coarse_flow_[p - 1], flow}, {2LL * TilesX(p - 1) * TilesY(p - 1), flow_size},
              Push().I(0, nx).I(1, ny).F(7, static_cast<float>(f)).I(11, TilesX(p - 1)).I(12, TilesY(p - 1))
                  .I(13, f / (ts / TileOf(p - 1))), nx, ny);
      }
      const bool l1 = config_.l1_metric(c);
      const int radius = config_.search_radii[c];
      const Push match = Push().I(0, lw).I(1, lh).I(3, count).I(5, ts).I(12, l1 ? radius : nx).I(13, l1 ? nx : radius);
      const char* passes[2] = {l1 ? "align_l1_img" : "align_l2_img",
                               l1 ? "align_l1_tie" : (ts <= 32 ? "align_l2_tie" : "align_l2_tie64")};
      for (const char* pass : passes)
        Tiles(pass, {ref_levels_[p], mov_levels_[p], flow, tie_res_}, {kSampled, kSampled, flow_size, count}, match, count);
      const float clip = (ts == 64 || !config_.ica_clip) ? 32767.f : static_cast<float>(radius);
      Tiles("ica_img", {ref_levels_[p], mov_levels_[p], hess_res_[p], flow}, {kSampled, kSampled, 4LL * count, flow_size},
            Push().I(0, lw).I(1, lh).I(3, count).I(5, ts).I(12, nx).F(13, clip).I(14, config_.ica_iterations), count);
    }
  }

  void Window(int64_t src, int64_t dst, int axis, int kind, int taps, int span, bool ramp = false, int64_t cap = 0,
              float gain = 1.f, int coverage_mode = 0) {
    Run2d("rob_window", {src, dst, cap != 0 ? cap : src, coverage_}, {kSampled, kStorage, kSampled, n_},
          Push().I(0, gw_).I(1, gh_).F(7, gain).I(10, coverage_mode).I(11, axis).I(12, kind).I(13, taps).I(14, span)
              .I(15, ramp ? 1 : 0).I(16, cap != 0 ? 1 : 0), gw_, gh_);
  }

  void MotionFieldDispatch(int slot) {
    Run2d("motion_field", {flow_res_[slot], field_img_}, {2LL * ftx_ * fty_, kStorage},
          Push().I(0, ftx_).I(1, fty_).F(11, config_.mt).F(12, config_.s1).F(13, config_.s2)
              .F(14, static_cast<float>(w_)).F(15, static_cast<float>(h_)), ftx_, fty_);
  }

  void Robustness(int slot, float blur, bool first) {
    Run2d("rob_means", {raw_img_[slot], cov_img_}, {kSampled, kStorage}, Push().I(0, gw_).I(1, gh_), gw_, gh_);
    const float noise_a = kGhostVisibility * (config_.alpha[1] + config_.alpha[3]) / 2.f / static_cast<float>(frames_);
    const float noise_b = kGhostVisibility * (config_.beta[1] + config_.beta[3]) / 2.f / static_cast<float>(frames_);
    Run2d("rob_test", {cov_img_, ref_img_, field_img_, lut_res_, hf_img_, r_tmp_, ghost_, scores_},
          {kSampled, kSampled, kSampled, 2LL * lut_n_, kSampled, kStorage, kStorage, static_cast<int64_t>(score_w_) * score_h_},
          Push().I(0, gw_).I(1, gh_).I(5, tile_ / 2).I(11, lut_n_).F(12, config_.t).I(13, config_.s3 ? 1 : 0)
              .F(14, config_.s1).I(15, config_.noise_correction ? 1 : 0).I(16, ftx_).I(17, fty_)
              .I(18, config_.ghost_grow ? 1 : 0).F(19, noise_a).F(20, noise_b), gw_, gh_);
    if (config_.ghost_grow) {
      Window(ghost_, work_, 0, 0, 7, 3);
      Window(work_, ghost_, 1, 0, 7, 3);
      // Max over +-dilate as a 7-tap pass plus taps at most 7 apart.
      const int dilate = 3 + std::max(1, tile_ / 2);
      const int taps = std::max(2, (2 * dilate + 1 + 6) / 7);
      for (int axis = 0; axis <= 1; ++axis) {
        Window(ghost_, work_, axis, 1, 7, 3, axis == 0);
        Window(work_, ghost_, axis, 1, taps, dilate - 3);
      }
    }
    Window(r_tmp_, work_, 0, 2, 5, 2);
    Window(work_, r_img_, 1, 2, 5, 2, false, config_.ghost_grow ? ghost_ : 0, blur, first ? 1 : 2);
  }

  // rexture_fit.comp op [mode]; [tex] is the mode's sampled input, [rgb] the merged image (modes 1, 2).
  void Fit(int mode, int64_t tex, int grid_w, int grid_h, int64_t rgb = 0, int64_t rgb_size = -1) {
    if (rgb == 0) rgb = fit_bg_;
    if (rgb_size < 0) rgb_size = 2 * px_;
    Run2d("rexture_fit", {tex, field_img_, fit_bg_, fit_w_, fit_center_, rgb, fit_axial_, fit_diagonal_},
          {kSampled, kSampled, fit_plane_size_, fit_weight_size_, fit_plane_size_, rgb_size, fit_plane_size_, fit_plane_size_},
          Push().I(0, w_).I(1, h_).I(5, tile_).F(7, config_.alpha[1]).F(8, config_.beta[1]).I(10, mode).I(12, ftx_).I(13, fty_),
          grid_w, grid_h);
  }

  void MergeFrame(int index, bool auxiliary_only) {
    const int64_t raw = raw_img_[index & 1];
    Run2d("colour_diff", {raw, cd_img_, green_img_}, {kSampled, kStorage, kStorage},
          Push().I(0, w_).I(1, h_).F(7, config_.wb[0]).F(8, config_.wb[1]), w_, h_);
    const bool is_reference = index == 0;
    const float green_w = green_weights_[index];
    if (auxiliary_only || !is_reference) {
      if (green_fit_ != nullptr) green_fit_->RecordImages(gpu_->Module("green_gather"), cd_img_, field_img_, r_img_);
      if (rexture_) {
        if (is_reference) Fit(0, green_img_, w_, h_);
        else Fit(3, cd_img_, gw_, gh_);
      }
      if (evening_) {
        Run2d("noise_acc_img", {r_img_, even_acc_}, {kSampled, 4 * n_},
              Push().I(0, gw_).I(1, gh_).F(8, green_w).I(10, is_reference ? 1 : 0), gw_, gh_);
        even_sum_g_ += green_w;
        even_sum_g2_ += static_cast<double>(green_w) * green_w;
      }
    }
    if (auxiliary_only) return;
    Run2d("kern_pre", {raw, kern_grey_, ab_res_}, {kSampled, kStorage, 8}, Push().I(0, w_).I(1, h_), gw_, gh_);
    Run2d("kern_cov", {kern_grey_, cov_img_, kp_res_}, {kSampled, kStorage, 11}, Push().I(0, gw_).I(1, gh_), gw_, gh_);
    const bool narrow = is_reference && green_w == 1.f;
    const int64_t num = packed_acc_ ? acc_res_ : num_res_;
    const int64_t den = packed_acc_ ? acc_res_ : den_res_;
    std::vector<int64_t> bindings{cd_img_, narrow ? cd_img_ : field_img_, cov_img_, narrow ? cd_img_ : r_img_, num, den, green_img_};
    std::vector<int64_t> sizes{kSampled, kSampled, kSampled, kSampled, total_, total_, kSampled};
    if (narrow) {
      bindings.push_back(coverage_);
      sizes.push_back(n_);
    } else {
      // The reference never uses the rexturation weights. Reuse that binding for coverage.
      for (int64_t b : {fit_center_, is_reference ? coverage_ : fit_w_, fit_bg_, fit_axial_, fit_diagonal_}) bindings.push_back(b);
      for (int64_t s : {fit_plane_size_, is_reference ? n_ : fit_weight_size_, fit_plane_size_, fit_plane_size_, fit_plane_size_})
        sizes.push_back(s);
    }
    const int mode = is_reference ? (frames_ == 1 ? 2 : 3) : index == 1 ? 1 : 0;
    Run2d(narrow ? "merge_app_ref" : "merge_app", bindings, sizes,
          Push().I(0, w_).I(1, h_).I(5, tile_).F(6, scale_).F(7, config_.chroma_scale).F(8, green_w).I(10, mode)
              .I(12, ftx_).I(13, out_w_).I(14, out_h_).I(15, 0 /* greenKernel off */).I(16, rexture_ && !is_reference ? 1 : 0),
          out_w_, out_h_);
  }

  // MobileMerge.pack (rows into the mapped upload buffer).
  void Pack(const float* rows, float* dst) { std::memcpy(dst, rows, static_cast<size_t>(px_) * 4); }

  void SetFlow(int slot, const std::vector<float>& flat) { std::memcpy(flow_map_[slot], flat.data(), flat.size() * 4); }

  bool Kept(int64_t x, const std::vector<int64_t>& keep) const { return std::find(keep.begin(), keep.end(), x) != keep.end(); }

  // Frees every image and resident except [keep] once the GPU is idle.
  void ReleaseAllBut(const std::vector<int64_t>& keep) {
    for (int s = 0; s <= 3; ++s) gpu_->BatchWait(s);
    for (int64_t r : mapped_) if (!Kept(r, keep)) gpu_->UnmapResident(r);
    mapped_.erase(std::remove_if(mapped_.begin(), mapped_.end(), [&](int64_t r) { return !Kept(r, keep); }), mapped_.end());
    for (int64_t i : images_) if (!Kept(i, keep)) gpu_->FreeImage(i);
    images_.erase(std::remove_if(images_.begin(), images_.end(), [&](int64_t r) { return !Kept(r, keep); }), images_.end());
    for (int64_t r : owned_) if (!Kept(r, keep)) gpu_->FreeResident(r);
    owned_.erase(std::remove_if(owned_.begin(), owned_.end(), [&](int64_t r) { return !Kept(r, keep); }), owned_.end());
  }

  void Finish(float pedestal, std::vector<float>* output, const ProgressFn& progress) {
    if (packed_acc_) {
      // Free the frame loop's images/buffers (accumulator + evening sums stay), then unpack.
      ReleaseAllBut({acc_res_, even_acc_, fit_bg_, fit_center_, fit_axial_, fit_diagonal_, fit_w_, cd_img_, field_img_});
      num_res_ = Host(total_);
      Begin(0);
      Run("mfsr_divide", gpu_->Module("mfsr_divide_a"), {acc_res_, num_res_}, {total_, total_},
          Push().I(2, static_cast<int>(total_)), total_);
      Submit();
      WaitFor(0);
      gpu_->FreeResident(acc_res_);
      owned_.erase(std::remove(owned_.begin(), owned_.end(), acc_res_), owned_.end());
      den_res_ = Host(total_);
      Begin(0);
    } else {
      Begin(0);
      Run("mfsr_divide", gpu_->Module("mfsr_divide"), {num_res_, den_res_}, {total_, total_},
          Push().I(2, static_cast<int>(total_)), total_);
    }
    int64_t img = num_res_;
    if (evening_ && frames_ > 1 && even_sum_g2_ > 0.0) {
      const int win = std::min(std::max(static_cast<int>(std::nearbyint(2.f * scale_)), 2), 6);  // Math.rint
      Run("noiseEven", gpu_->Module("noise_even"), {num_res_, den_res_, even_acc_}, {total_, total_, 4 * n_},
          Push().I(0, out_w_).I(1, out_h_).I(2, static_cast<int>(out_px_)).F(6, scale_).I(11, gw_).I(12, gh_)
              .F(13, static_cast<float>(even_sum_g_ * even_sum_g_ / even_sum_g2_)).F(14, static_cast<float>(frames_))
              .F(15, (config_.alpha[1] + config_.alpha[3]) / 2.f).F(16, (config_.beta[1] + config_.beta[3]) / 2.f)
              .I(17, win).F(18, kNoiseEvenRange), out_px_);
      img = den_res_;
    }
    if (green_fit_ != nullptr)
      green_fit_->SolveResident(img, img == num_res_ ? den_res_ : num_res_, config_.alpha[1], config_.beta[1], pedestal,
                                config_.wb, log_);
    if (rexture_ && frames_ > 1) {
      Fit(1, cd_img_, w_, h_, img, total_);  // the step's change into fitBg.x
      Fit(2, cd_img_, w_, h_, img, total_);  // added as grey
    }
    Submit();
    WaitFor(0);
    Begin(1);
    if (config_.lateral_ca && gpu_->Has("ca_warp")) {
      const float* rgb = gpu_->MapResident(img, total_);
      if (rgb == nullptr) throw Failure("lateralCa: map failed");
      if (progress) progress("lateral_ca", 0.f);
      const CaFit ca = FitLateralCa(rgb, out_w_, out_h_, scale_);
      gpu_->UnmapResident(img);
      const float shift = CaCornerShift(ca, out_w_, out_h_);
      log_->Line(Fmt("sr-pipeline lateralCa kR=%.6f kB=%.6f nccR=%.3f nccB=%.3f points=%d cornerShift=%.2fpx",
                     ca.kR, ca.kB, ca.nR, ca.nB, ca.points, shift));
      if (shift >= kMinCornerShiftPx) {
        const int64_t dst = img == num_res_ ? den_res_ : num_res_;
        Run("caWarp", gpu_->Module("ca_warp"), {img, dst}, {total_, total_},
            Push().I(0, out_w_).I(1, out_h_).I(2, static_cast<int>(out_px_)).F(6, scale_).F(7, ca.kR).F(8, ca.kB)
                .I(11, w_).I(12, h_), out_px_);
        img = dst;
      }
    }
    Run("finish", gpu_->Module("mfsr_finish"), {img}, {total_},
        Push().I(0, out_w_).I(1, out_h_).I(2, static_cast<int>(out_px_)).F(7, config_.wb[0]).F(8, config_.wb[1])
            .F(9, std::max(0.f, pedestal)), out_px_);
    Submit();
    WaitFor(1);
    if (progress) progress("download", 0.f);
    ReleaseAllBut({img});
    output->resize(static_cast<size_t>(total_));
    Ok("download", gpu_->DownloadResident(img, output->data(), total_));
  }

  void Close() {
    for (int s = 0; s <= 3; ++s) gpu_->BatchWait(s);
    for (int64_t r : mapped_) gpu_->UnmapResident(r);
    for (int64_t i : images_) gpu_->FreeImage(i);
    for (int64_t r : owned_) gpu_->FreeResident(r);
    mapped_.clear(); images_.clear(); owned_.clear();
  }

  Gpu* gpu_;
  Config config_;
  GreenNormalTile* green_fit_;
  int w_, h_, frames_;
  Log* log_;
  float scale_ = 1.f;
  int out_w_ = 0, out_h_ = 0, gw_ = 0, gh_ = 0, tile_ = 16, levels_ = 4;
  int64_t px_ = 0, n_ = 0, out_px_ = 0, total_ = 0;
  std::vector<int64_t> owned_, mapped_, images_;
  int64_t frame_res_[2] = {};
  float* frame_map_[2] = {};
  bool analysis_ = false;
  bool half_ = false, raw_half_ = false, packed_acc_ = false, evening_ = false, rexture_ = false;
  std::vector<std::pair<int, int>> shapes_;
  int64_t raw_img_[2] = {};
  int64_t cd_img_ = 0;
  std::vector<int64_t> ref_levels_, mov_levels_, hess_res_, coarse_flow_;
  int ftx_ = 0, fty_ = 0;
  int64_t flow_n_ = 0, tie_res_ = 0;
  int64_t flow_res_[2] = {};
  float* flow_map_[2] = {};
  int64_t field_img_ = 0, green_img_ = 0, cov_img_ = 0, ref_img_ = 0, kern_grey_ = 0, r_tmp_ = 0, ghost_ = 0, work_ = 0, r_img_ = 0;
  int score_w_ = 1, score_h_ = 1;
  int64_t scores_ = 0, coverage_ = 0, hf_img_ = 0;
  int64_t acc_res_ = 0, num_res_ = 0, den_res_ = 0, even_acc_ = 0;
  int64_t fit_plane_size_ = 2, fit_weight_size_ = 1;
  int64_t fit_bg_ = 0, fit_center_ = 0, fit_axial_ = 0, fit_diagonal_ = 0, fit_w_ = 0;
  int lut_n_ = 2;
  int64_t lut_res_ = 0, ab_res_ = 0, kp_res_ = 0;
  std::vector<float> fir_taps_, green_weights_;
  double even_sum_g_ = 0.0, even_sum_g2_ = 0.0;
};

constexpr const char* MobileMerge::kHalfNames[8];
constexpr const char* MobileMerge::kAccNames[3];

// Flip helpers for the CLI tail (VulkanPipeline.flipRowsInPlace + Main's column mirror).
void FlipRows(float* v, int w, int h, int ch) {
  std::vector<float> tmp(static_cast<size_t>(w) * ch);
  for (int y = 0; y < h / 2; ++y) {
    float* a = v + static_cast<size_t>(y) * w * ch;
    float* b = v + static_cast<size_t>(h - 1 - y) * w * ch;
    std::memcpy(tmp.data(), a, tmp.size() * 4);
    std::memcpy(a, b, tmp.size() * 4);
    std::memcpy(b, tmp.data(), tmp.size() * 4);
  }
}
void FlipCols(float* v, int w, int h, int ch) {
  for (int y = 0; y < h; ++y) {
    float* row = v + static_cast<size_t>(y) * w * ch;
    for (int a = 0, b = w - 1; a < b; ++a, --b)
      for (int c = 0; c < ch; ++c) std::swap(row[a * ch + c], row[b * ch + c]);
  }
}

std::string ArrayString(const double v[4]) {
  std::string s = "[";
  for (int i = 0; i < 4; ++i) s += Fmt("%s%.17g", i ? ", " : "", v[i]);
  return s + "]";
}

}  // namespace
}  // namespace detail

// ---------------------------------------------------------------- Main.kt merge()
// Shared body of Merge (an == nullptr) and Analyze (an != nullptr: registration + rejection only).
static bool RunBurst(int frame_count, const BurstMeta& meta, const FrameFn& frames, const SpirvFn& spirv,
                     const Params& params, Result* out, Analysis* an, std::string* err, const ProgressFn& progress) {
  using namespace detail;
  *out = Result{};
  Log log;
  const auto t0 = Clock::now();
  try {
    const int w = meta.width, h = meta.height;
    if (frame_count < 1 || w <= 0 || h <= 0 || !frames) throw Failure("bad arguments");
    if (!(params.scale >= 1.f)) throw Failure("--scale must be >= 1");
    bool undo_x = false, undo_y = false;
    if (!RggbFlips(meta.cfa, &undo_x, &undo_y))
      throw Failure(Fmt("DngRead: unsupported CFA pattern [%d, %d, %d, %d]", meta.cfa[0], meta.cfa[1], meta.cfa[2], meta.cfa[3]));
    const size_t px = static_cast<size_t>(w) * h;
    std::vector<uint16_t> raw;
    auto read_frame = [&](int index, float* dst) {
      raw.clear();
      if (!frames(index, raw)) throw Failure(Fmt("frame %d: read failed", index));
      if (raw.size() < px) throw Failure(Fmt("frame %d: %zu samples, need %zu", index, raw.size(), px));
      if (!NormalizeFrame(raw.data(), w, h, meta.cfa, meta.black, meta.white, dst)) throw Failure("DngRead: unsupported CFA");
    };
    if (progress) progress("read", 0.f);
    log.Line(Fmt("sr-pipeline: reading %d/%d frames (ref 0)", frame_count, frame_count));
    // The reference decodes upfront (live the whole run); comparisons decode just in time.
    std::vector<float> ref_img(px);
    read_frame(0, ref_img.data());
    // C18: static hot/dead pixels: reference candidates confirmed in the next two frames.
    std::vector<int32_t> defects;
    if (frame_count - 1 >= 2) {
      defects = HotPixelCandidates(ref_img.data(), h, w);
      std::vector<float> verify(px);
      for (int v = 1; v <= 2; ++v) {
        read_frame(v, verify.data());
        defects = HotPixelConfirm(defects, h, w, verify.data());
      }
    }
    log.Line(Fmt("sr-pipeline: %zu static hot/dead pixels corrected", defects.size()));
    HotPixelCorrect(ref_img.data(), h, w, defects);
    std::vector<uint16_t>().swap(raw);  // the comparisons decode into their own buffer

    // Noise model: our own estimate from the full reference frame (SceneNoise).
    if (progress) progress("noise", 0.f);
    double alpha[4], beta[4];
    {
      std::string e;
      if (!SceneNoiseEstimate(ref_img.data(), h, w, alpha, beta, &e)) throw Failure(e + "; supply --noise-ab a,b");
    }
    log.Line("sr-pipeline: estimated reference noise alpha=" + ArrayString(alpha) + " beta=" + ArrayString(beta));
    // `--lut auto`: Monte Carlo noise LUT (NoiseLutGen, DEFAULT_TRIALS, 4 blocks per thread).
    std::vector<float> sigma_sq, d_sq;
    bool noise_correction = false;
    {
      const auto tl = Clock::now();
      const int threads = params.lut_threads > 0 ? params.lut_threads
          : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
      std::string e;
      if (NoiseLutGenerate(alpha, beta, params.lut_trials, threads, &sigma_sq, &d_sq, &e)) {
        noise_correction = true;
        log.Line(Fmt("noise LUT generated in %d ms", static_cast<int>(MsSince(tl))));
        if (const char* d = DumpDir()) {
          if (FILE* f = std::fopen((std::string(d) + "/lut.txt").c_str(), "wb")) {
            for (size_t i = 0; i < sigma_sq.size(); ++i) std::fprintf(f, "%s%s", i ? "," : "", ShortFloat(sigma_sq[i]).c_str());
            std::fprintf(f, "\n");
            for (size_t i = 0; i < d_sq.size(); ++i) std::fprintf(f, "%s%s", i ? "," : "", ShortFloat(d_sq[i]).c_str());
            std::fprintf(f, "\n");
            std::fclose(f);
          }
        }
      } else {
        log.Line("sr-pipeline: noise LUT unavailable: " + e);
        sigma_sq = {0.f, 0.f};
        d_sq = {0.f, 0.f};
      }
    }
    // SNR-based tile size + kernel shaping, then sanitize with the 4-level pyramid.
    const double snr = EstimateSnr(ref_img.data(), h, w, alpha, beta);
    BurstFinal fin = BurstFinalize(snr);
    if (params.tile_size == 16 || params.tile_size == 32 || params.tile_size == 64) {   // FuzeFrame override
      fin.tile_size = params.tile_size;
      fin.tile_sizes[0] = fin.tile_sizes[1] = fin.tile_sizes[2] = fin.tile_size;
      fin.tile_sizes[3] = fin.tile_size / 2;
    }
    Config config;
    config.scale = params.scale;
    config.tile_sizes.assign(fin.tile_sizes, fin.tile_sizes + 4);
    {
      std::string e;
      if (!BurstSanitize(params.scale, fin.tile_size, config.factors.data(), config.tile_sizes.data(), 4, h, w, &e))
        throw Failure(e);
    }
    // colourDiffGains: AsShotNeutral -> (G/R, G/B), fallback (1, 1) on the Vulkan app path.
    bool neutral_ok = meta.has_as_shot_neutral;
    for (int i = 0; i < 3 && neutral_ok; ++i)
      neutral_ok = std::isfinite(meta.as_shot_neutral[i]) && meta.as_shot_neutral[i] > 0.0;
    if (neutral_ok) {
      const float r = static_cast<float>(meta.as_shot_neutral[1] / meta.as_shot_neutral[0]);
      const float b = static_cast<float>(meta.as_shot_neutral[1] / meta.as_shot_neutral[2]);
      if (std::isfinite(r) && std::isfinite(b) && r > 0.f && b > 0.f) { config.wb[0] = r; config.wb[1] = b; }
    }
    // SrTuning.APP_DEFAULT: kDetailScale 0.85, kDenoiseScale 1.30, independentWidths.
    const float k_detail_scale = 0.85f, k_denoise_scale = 1.30f, d_th_scale = 1.f, d_tr_scale = 1.f;
    config.k_detail = static_cast<float>(fin.k_detail * k_detail_scale);
    config.k_denoise = static_cast<float>(fin.k_denoise * k_denoise_scale);
    config.d_th = static_cast<float>(fin.d_th * d_th_scale);
    config.d_tr = static_cast<float>(fin.d_tr * d_tr_scale);
    config.flat_sigma = static_cast<float>(fin.k_detail * fin.k_denoise * k_denoise_scale);
    config.noise_correction = noise_correction;
    config.sigma_sq = sigma_sq;
    config.d_sq = d_sq;
    for (int i = 0; i < 4; ++i) { config.alpha[i] = static_cast<float>(alpha[i]); config.beta[i] = static_cast<float>(beta[i]); }
    config.chroma_scale = params.scale > 1.f ? 1.5f : 1.f;
    const bool analysis = an != nullptr;
    const bool app_green_fit = params.scale == 1.f && !analysis;
    config.rexture = params.scale == 1.f;
    log.Line("sr-pipeline: colour-difference reconstruction [" + ShortFloat(config.wb[0]) + ", " + ShortFloat(config.wb[1]) + "]");
    log.Line(Fmt("sr-pipeline: %dx%d snr=%.2f tile=%d backend=vulkan noiseCorrection=%s kernel=wronski", w, h, snr,
                 fin.tile_size, noise_correction ? "true" : "false"));

    const int out_h = static_cast<int>(h * params.scale);
    const int out_w = static_cast<int>(w * params.scale);
    {
      Gpu gpu(spirv);
      if (!gpu.Create(err)) throw Failure("sr-pipeline: nativeCreate failed: " + *err);
      // Required modules up front (the CLI loads its module set before the run).
      std::vector<std::string> need = {"raw_image", "ref_stats", "ref_hf", "motion_field", "rob_means", "rob_test",
          "rob_window", "unblocker", "grey_fir_img", "pyr_img", "hess_img", "flow_up",
          "align_l2_img", "align_l2_tie", "align_l2_tie64", "align_l1_img", "align_l1_tie", "ica_img"};
      if (!analysis) {
        for (const char* n : {"colour_diff", "kern_pre", "kern_cov", "noise_acc_img", "merge_app", "merge_app_ref",
                              "mfsr_finish", "mfsr_divide", "noise_even", "ca_warp"}) need.push_back(n);
      }
      if (params.keep_masks || DumpDir() || analysis) need.push_back("img_dump");
      if (app_green_fit) { need.push_back("green_gather"); need.push_back("green_normal_resident"); }
      for (const std::string& n : need)
        if (!gpu.Has(n)) throw Failure("sr-pipeline: missing stage module: " + n);
      std::unique_ptr<GreenNormalTile> green;
      if (app_green_fit) {
        try {
          green = std::make_unique<GreenNormalTile>(&gpu, gpu.Module("green_normal_resident"), w, h,
                                                    config.tile_sizes.front(), frame_count);
        } catch (const Failure& f) {
          log.Line(std::string("sr-pipeline: green fit unavailable: ") + f.what());
          green.reset();
        }
      }
      MobileMerge::AnalysisOut aout;
      {
        MobileMerge mm(&gpu, config, green.get(), w, h, frame_count, &log, analysis);
        std::vector<uint16_t> craw;  // worker-owned decode buffer (one comparison live)
        auto decode = [&](int f, float* dst) {
          craw.clear();
          if (!frames(f, craw)) throw Failure(Fmt("frame %d: read failed", f));
          if (craw.size() < px) throw Failure(Fmt("frame %d: short raster", f));
          if (!NormalizeFrame(craw.data(), w, h, meta.cfa, meta.black, meta.white, dst)) throw Failure("DngRead: unsupported CFA");
          HotPixelCorrect(dst, h, w, defects);
        };
        auto release_inputs = [&] {
          std::vector<float>().swap(ref_img);
          std::vector<uint16_t>().swap(craw);
        };
        mm.Run(ref_img, frame_count - 1, decode, &out->rgb, params.keep_masks && !analysis, &out->masks, progress,
               release_inputs, analysis ? &aout : nullptr);
      }
      green.reset();
      gpu.Destroy();
      if (analysis) {
        // Pipeline (RGGB-flipped) -> sensor orientation. On a flipped axis the tile / guide index
        // reverses and the flow component changes sign (pipeline u <-> sensor size - u).
        an->width = w; an->height = h;
        an->tile_size = fin.tile_size;
        an->tiles_x = aout.ftx; an->tiles_y = aout.fty;
        an->grid_offset_x = undo_x ? aout.ftx * fin.tile_size - w : 0;
        an->grid_offset_y = undo_y ? aout.fty * fin.tile_size - h : 0;
        an->r_width = aout.gw; an->r_height = aout.gh;
        an->snr = static_cast<float>(snr);
        an->wb[0] = config.wb[0]; an->wb[1] = config.wb[1];
        for (int i = 0; i < 4; ++i) { an->noise_alpha[i] = alpha[i]; an->noise_beta[i] = beta[i]; }
        an->k_detail = config.k_detail; an->k_denoise = config.k_denoise; an->d_th = config.d_th; an->d_tr = config.d_tr;
        an->reference_green_weight = LumaFrameWeights(frame_count, config.grain_retention)[0];
        for (auto& fo : aout.frames) {
          FrameAnalysis fa;
          fa.tiles_x = aout.ftx; fa.tiles_y = aout.fty;
          fa.flow = std::move(fo.flow);
          if (undo_y) FlipRows(fa.flow.data(), fa.tiles_x, fa.tiles_y, 2);
          if (undo_x) FlipCols(fa.flow.data(), fa.tiles_x, fa.tiles_y, 2);
          for (size_t i = 0; i < fa.flow.size(); i += 2) {
            if (undo_x) fa.flow[i] = -fa.flow[i];
            if (undo_y) fa.flow[i + 1] = -fa.flow[i + 1];
          }
          fa.r_width = aout.gw; fa.r_height = aout.gh;
          fa.weight = std::move(fo.weight);
          if (undo_y) FlipRows(fa.weight.data(), fa.r_width, fa.r_height, 1);
          if (undo_x) FlipCols(fa.weight.data(), fa.r_width, fa.r_height, 1);
          fa.blur_weight = fo.blur;
          fa.green_weight = fo.green;
          an->frames.push_back(std::move(fa));
        }
        an->coverage = std::move(aout.coverage);
        if (!an->coverage.empty()) {
          if (undo_y) FlipRows(an->coverage.data(), aout.gw, aout.gh, 1);
          if (undo_x) FlipCols(an->coverage.data(), aout.gw, aout.gh, 1);
        }
        log.Line(Fmt("sr-pipeline: analysed %d comparison frames in %.1fs", frame_count - 1, MsSince(t0) / 1000.0));
        if (progress) progress("done", 1.f);
        an->log = log.Text();
        return true;
      }
    }
    if (progress) progress("tail", 0.f);
    // Tail: NaN pixels to black, undo the RGGB normalisation flips.
    float* rgb = out->rgb.data();
    const size_t total = static_cast<size_t>(out_w) * out_h * 3;
    for (size_t i = 0; i < total; ++i) {
      if (std::isnan(rgb[i])) { const size_t p = i / 3 * 3; rgb[p] = rgb[p + 1] = rgb[p + 2] = 0.f; }
    }
    if (undo_y) FlipRows(rgb, out_w, out_h, 3);
    if (undo_x) FlipCols(rgb, out_w, out_h, 3);
    out->width = out_w;
    out->height = out_h;
    if (params.keep_masks) {
      out->mask_width = w / 2;
      out->mask_height = h / 2;
      for (auto& m : out->masks) {
        if (undo_y) FlipRows(m.data(), out->mask_width, out->mask_height, 1);
        if (undo_x) FlipCols(m.data(), out->mask_width, out->mask_height, 1);
      }
    }
    log.Line(Fmt("sr-pipeline: merged %dx%d in %.1fs", out_w, out_h, MsSince(t0) / 1000.0));
    if (progress) progress("done", 1.f);
    out->log = log.Text();
    return true;
  } catch (const std::exception& e) {
    *err = e.what();
    out->log = log.Text();
    out->rgb.clear();
    out->rgb.shrink_to_fit();
    if (an != nullptr) { an->frames.clear(); an->log = out->log; }
    return false;
  }
}

bool Merge(int frame_count, const BurstMeta& meta, const FrameFn& frames, const SpirvFn& spirv, const Params& params,
           Result* out, std::string* err, const ProgressFn& progress) {
  std::string local_err;
  if (err == nullptr) err = &local_err;
  if (out == nullptr) { *err = "null result"; return false; }
  return RunBurst(frame_count, meta, frames, spirv, params, out, nullptr, err, progress);
}

bool Analyze(int frame_count, const BurstMeta& meta, const FrameFn& frames, const SpirvFn& spirv, const Params& params,
             Analysis* out, std::string* err, const ProgressFn& progress) {
  std::string local_err;
  if (err == nullptr) err = &local_err;
  if (out == nullptr) { *err = "null analysis"; return false; }
  *out = Analysis{};
  Params p = params;
  p.scale = 1.f;          // scale independent; 1x keeps every buffer size minimal
  p.keep_masks = false;
  Result scratch;
  return RunBurst(frame_count, meta, frames, spirv, p, &scratch, out, err, progress);
}

}  // namespace rawlens::mfsr
