// The process-wide Low Light switches (n84_opts.h). This app runs only the normal 8.4 finishing: night stays false,
// so f84_ae_run.cpp / f84_ae_blob.cpp take their normal path byte for byte. (The Low Light finishing sources are not
// part of this app.)
#include "n84_opts.h"

namespace f84 {

NightOptions& night_options() {
    static NightOptions o;
    return o;
}

}  // namespace f84
