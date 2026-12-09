// SPDX-License-Identifier: Apache-2.0
// PC harness for the RawLens MFSR C++ port (core/rawlens/mfsr):
//   mfsr_run IN_DNG_DIR OUT.dng [--scale 2] [--masks DIR] [--limit N] [--spv DIR] [--lut-threads N] [--repeat N] [--analyze]
// Reads the burst like the RawLens CLI (sorted *.dng, frame 0 reference, TinyDNG through
// srp_dng), loads core/rawlens/srp/spv/<name>.spv, calls rawlens::mfsr::Merge and writes the
// DNG exactly like the CLI tail (cli/Main.kt -> SrpBridge.writeDng -> nativeWriteDngColor ->
// srp::DngWriteLinearRgb16 with Make/Model/Orientation tags and the reference colour profile),
// plus OUT.dng.f32 (the raw float rgb, width*height*3, top row first).
// --analyze: calls rawlens::mfsr::Analyze instead; OUT is then a directory receiving the sensor-
// orientation flow_XX_TXxTY.f32 / weight_XX_WxH.f32 / coverage_WxH.f32 and analysis.txt.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "rawlens_mfsr.h"
#include "srp_dng.h"

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

#ifndef MFSR_SPV_DIR
#define MFSR_SPV_DIR "core/rawlens/srp/spv"
#endif

namespace fs = std::filesystem;

static std::vector<uint32_t> ReadWords(const std::string& path) {
  std::vector<uint32_t> w;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return w;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (n > 0 && n % 4 == 0) {
    w.resize(static_cast<size_t>(n) / 4);
    if (std::fread(w.data(), 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) w.clear();
  }
  std::fclose(f);
  return w;
}

static void WriteFile(const std::string& path, const void* data, size_t bytes) {
  if (FILE* f = std::fopen(path.c_str(), "wb")) {
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
  }
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: mfsr_run IN_DNG_DIR OUT.dng [--scale 2] [--masks DIR] [--limit N] [--spv DIR] [--lut-threads N] [--repeat N] [--analyze]\n");
    return 2;
  }
  const std::string in_dir = argv[1], out_path = argv[2];
  std::string spv_dir = MFSR_SPV_DIR, masks_dir;
  rawlens::mfsr::Params params;
  int limit = 0, repeat = 1;
  bool analyze = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
    if (a == "--scale") params.scale = std::strtof(next().c_str(), nullptr);
    else if (a == "--masks") { masks_dir = next(); params.keep_masks = true; }
    else if (a == "--limit") limit = std::atoi(next().c_str());
    else if (a == "--spv") spv_dir = next();
    else if (a == "--lut-threads") params.lut_threads = std::atoi(next().c_str());
    else if (a == "--repeat") repeat = std::max(1, std::atoi(next().c_str()));
    else if (a == "--analyze") analyze = true;
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  const auto t0 = std::chrono::steady_clock::now();
  // Files.list(dir).filter(*.dng).sorted(): Windows paths compare case-insensitively.
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(in_dir)) {
    if (!e.is_regular_file()) continue;
    std::string ext = e.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".dng") files.push_back(e.path());
  }
  auto key = [](const fs::path& p) {
    std::string s = p.string();
#ifdef _WIN32
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
#endif
    return s;
  };
  std::sort(files.begin(), files.end(), [&](const fs::path& a, const fs::path& b) { return key(a) < key(b); });
  if (files.empty()) { std::fprintf(stderr, "no .dng frames in %s\n", in_dir.c_str()); return 2; }
  if (limit > 0 && static_cast<int>(files.size()) > limit) files.resize(limit);
  const std::string ref = files[0].string();

  srp::SrpDngMeta m{};
  if (srp::SrpReadDngMeta(ref.c_str(), &m) != srp::DngReadStatus::kOk) { std::fprintf(stderr, "cannot read %s\n", ref.c_str()); return 1; }
  srp::SrpDngMeta color{};
  if (srp::SrpReadDngColorMeta(ref.c_str(), &color) != srp::DngReadStatus::kOk) { std::fprintf(stderr, "cannot read colour meta\n"); return 1; }
  int orientation = 0;
  srp::SrpReadDngOrientation(ref.c_str(), &orientation);

  rawlens::mfsr::BurstMeta meta;
  meta.width = static_cast<int>(m.width);
  meta.height = static_cast<int>(m.height);
  for (int i = 0; i < 4; ++i) { meta.cfa[i] = m.cfa[i]; meta.black[i] = static_cast<float>(m.black_level[i]); }
  meta.white = static_cast<float>(m.white_level);
  meta.has_as_shot_neutral = color.has_as_shot_neutral != 0;
  for (int i = 0; i < 3; ++i) meta.as_shot_neutral[i] = color.as_shot_neutral[i];

  auto frames = [&](int index, std::vector<uint16_t>& raw) {
    if (index < 0 || index >= static_cast<int>(files.size())) return false;
    raw.resize(static_cast<size_t>(meta.width) * meta.height);
    return srp::SrpReadDngPixels(files[index].string().c_str(), raw.data(), 0, 0, 0, 0) == srp::DngReadStatus::kOk;
  };
  auto spirv = [&](const std::string& name) { return ReadWords(spv_dir + "/" + name + ".spv"); };
  rawlens::mfsr::Result result;
  std::string err;
  std::printf("mfsr_run: %zu frames, ref %s, %dx%d, scale %g\n", files.size(), files[0].filename().string().c_str(),
              meta.width, meta.height, params.scale);
  // Memory profile: peak working set per progress stage (sampled every 2 ms).
  std::atomic<bool> sampling{true};
  std::mutex stage_mu;
  std::string stage = "start";
  std::map<std::string, double> stage_peak;
  std::thread sampler([&] {
#ifdef _WIN32
    while (sampling) {
      PROCESS_MEMORY_COUNTERS pmc{};
      if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        std::lock_guard<std::mutex> lock(stage_mu);
        double& p = stage_peak[stage];
        p = std::max(p, pmc.WorkingSetSize / 1048576.0);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
#endif
  });
  auto progress = [&](const std::string& s, float) {
    std::lock_guard<std::mutex> lock(stage_mu);
    stage = s == "merge" ? "frame loop" : s;
  };
  if (analyze) {
    // --analyze: OUT is a directory; sensor-orientation flows / weights / coverage + analysis.txt.
    rawlens::mfsr::Analysis an;
    const bool aok = rawlens::mfsr::Analyze(static_cast<int>(files.size()), meta, frames, spirv, params, &an, &err, progress);
    sampling = false;
    sampler.join();
    for (const auto& kv : stage_peak) std::printf("mfsr_run: stage %-10s peak working set %.0f MB\n", kv.first.c_str(), kv.second);
    std::fputs(an.log.c_str(), stdout);
    if (!aok) { std::fprintf(stderr, "mfsr_run: Analyze failed: %s\n", err.c_str()); return 1; }
    const double analyze_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fs::create_directories(out_path);
    FILE* txt = std::fopen((out_path + "/analysis.txt").c_str(), "wb");
    if (txt) std::fprintf(txt, "width %d\nheight %d\ntile_size %d\ntiles %d %d\ngrid_offset %d %d\nr_size %d %d\nsnr %.4f\n"
                          "reference_green_weight %.9g\nwb %.9g %.9g\n", an.width, an.height, an.tile_size, an.tiles_x,
                          an.tiles_y, an.grid_offset_x, an.grid_offset_y, an.r_width, an.r_height, an.snr,
                          an.reference_green_weight, an.wb[0], an.wb[1]);
    for (size_t i = 0; i < an.frames.size(); ++i) {
      const auto& fa = an.frames[i];
      char name[96];
      std::snprintf(name, sizeof(name), "/flow_%02zu_%dx%d.f32", i, fa.tiles_x, fa.tiles_y);
      WriteFile(out_path + name, fa.flow.data(), fa.flow.size() * 4);
      std::snprintf(name, sizeof(name), "/weight_%02zu_%dx%d.f32", i, fa.r_width, fa.r_height);
      WriteFile(out_path + name, fa.weight.data(), fa.weight.size() * 4);
      if (txt) std::fprintf(txt, "frame %zu blur_weight %.9g green_weight %.9g\n", i, fa.blur_weight, fa.green_weight);
    }
    if (!an.coverage.empty()) {
      char name[64];
      std::snprintf(name, sizeof(name), "/coverage_%dx%d.f32", an.r_width, an.r_height);
      WriteFile(out_path + name, an.coverage.data(), an.coverage.size() * 4);
    }
    if (txt) std::fclose(txt);
    std::printf("mfsr_run: analysed %zu comparison frames in %.2fs (wrote %s)\n", an.frames.size(), analyze_s, out_path.c_str());
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
      std::printf("mfsr_run: peak working set %.0f MB, peak private commit %.0f MB\n",
                  pmc.PeakWorkingSetSize / 1048576.0, pmc.PeakPagefileUsage / 1048576.0);
#endif
    return 0;
  }
  bool ok = true;
  std::vector<float> first_rgb;
  for (int r = 0; r < repeat && ok; ++r) {  // --repeat: Merge called again in the same process
    ok = rawlens::mfsr::Merge(static_cast<int>(files.size()), meta, frames, spirv, params, &result, &err, progress);
    if (ok && r == 0 && repeat > 1) first_rgb = result.rgb;
    if (ok && r > 0) std::printf("mfsr_run: repeat %d %s\n", r, result.rgb == first_rgb ? "bit-identical to run 0" : "DIFFERS from run 0");
  }
  first_rgb.clear(); first_rgb.shrink_to_fit();
  sampling = false;
  sampler.join();
  for (const auto& kv : stage_peak) std::printf("mfsr_run: stage %-10s peak working set %.0f MB\n", kv.first.c_str(), kv.second);
  std::fputs(result.log.c_str(), stdout);
  if (!ok) { std::fprintf(stderr, "mfsr_run: Merge failed: %s\n", err.c_str()); return 1; }
  const double merge_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // nativeWriteDngColor: Make/Model ASCII, Orientation SHORT, colour meta (matrix/neutral/illuminant).
  std::string make = color.make, model = color.model;
  srp::DngField tags[3];
  size_t n = 0;
  if (!make.empty()) { tags[n].tag = 271; tags[n].type = 2; tags[n].count = static_cast<uint32_t>(make.size() + 1);
    tags[n].payload = reinterpret_cast<const uint8_t*>(make.c_str()); tags[n].payload_size = make.size() + 1; ++n; }
  if (!model.empty()) { tags[n].tag = 272; tags[n].type = 2; tags[n].count = static_cast<uint32_t>(model.size() + 1);
    tags[n].payload = reinterpret_cast<const uint8_t*>(model.c_str()); tags[n].payload_size = model.size() + 1; ++n; }
  uint16_t ov = 0;
  if (orientation >= 1 && orientation <= 8) { ov = static_cast<uint16_t>(orientation);
    tags[n].tag = 274; tags[n].type = 3; tags[n].count = 1; tags[n].payload = reinterpret_cast<const uint8_t*>(&ov);
    tags[n].payload_size = sizeof(ov); ++n; }
  srp::DngColorMeta cm{};
  if (color.color_matrix_present) { for (int i = 0; i < 9; ++i) cm.color_matrix1[i] = color.color_matrix1[i]; cm.has_color_matrix1 = 1; }
  if (color.has_as_shot_neutral) { for (int i = 0; i < 3; ++i) cm.as_shot_neutral[i] = color.as_shot_neutral[i]; cm.has_as_shot_neutral = 1; }
  cm.calibration_illuminant1 = color.calibration_illuminant1;
  const bool plain = !color.color_matrix_present && !color.has_as_shot_neutral && orientation == 0;
  std::string werr;
  const srp::DngStatus st = srp::DngWriteLinearRgb16(out_path.c_str(), static_cast<uint32_t>(result.width),
      static_cast<uint32_t>(result.height), result.rgb.data(), tags, plain ? (n > 2 ? 2 : n) : n, plain ? nullptr : &cm, &werr);
  if (st != srp::DngStatus::kOk) { std::fprintf(stderr, "writeDng failed: %s\n", werr.c_str()); return 1; }
  WriteFile(out_path + ".f32", result.rgb.data(), result.rgb.size() * 4);
  if (!masks_dir.empty()) {
    fs::create_directories(masks_dir);
    for (size_t i = 0; i < result.masks.size(); ++i) {
      char name[64];
      std::snprintf(name, sizeof(name), "/r_%02zu_%dx%d.f32", i, result.mask_width, result.mask_height);
      WriteFile(masks_dir + name, result.masks[i].data(), result.masks[i].size() * 4);
    }
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("mfsr_run: wrote %s (%dx%d); merge %.2fs, total %.2fs\n", out_path.c_str(), result.width, result.height, merge_s, wall);
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
    std::printf("mfsr_run: peak working set %.0f MB, peak private commit %.0f MB\n",
                pmc.PeakWorkingSetSize / 1048576.0, pmc.PeakPagefileUsage / 1048576.0);
#endif
  return 0;
}
