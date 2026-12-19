// The app's burst entry points (pipeline.h): every burst goes through RCam 6.1 MFM (core/rcam61/rcam61_pipeline.h).
// No fallback: when the engine fails the burst fails, and the reason goes to the status.
#include "pipeline.h"
#include "rcam61/rcam61_pipeline.h"

#include <string>

namespace hhsr {

namespace {

void report_failure(const ProgressFn& progress, const std::string& why) {
    if (progress) progress("RCam 6.1 MFM failed: " + (why.empty() ? std::string("unknown error") : why), 1.f);
}

}  // namespace

Image process_burst_loader_to_dng(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                                  const std::string& dng_path, const ProgressFn& progress) {
    std::string why;
    Image preview = process_burst_rcam61_loader(frame_count, loader, cfg, dng_path, progress, &why);
    if (preview.h <= 0 || preview.w <= 0) {
        report_failure(progress, why);
        return Image();
    }
    return preview;
}

Image process_burst_paths_to_dng(const std::vector<std::string>& paths, const Config& cfg,
                                 const std::string& dng_path, const ProgressFn& progress) {
    std::string why;
    Image preview = process_burst_rcam61_paths(paths, cfg, dng_path, progress, &why);
    if (preview.h <= 0 || preview.w <= 0) {
        report_failure(progress, why);
        return Image();
    }
    return preview;
}

} // namespace hhsr
