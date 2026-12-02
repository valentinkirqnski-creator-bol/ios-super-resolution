// The parameter generators (gen/gf63g_*.cpp) as ONE translation unit, included by gf63_params.cpp so that the
// target's source lists (project.yml finish block, tools/gcam63_sabre/build.sh, pc/build.sh) need no change.
// Do NOT add gen/*.cpp to a target: they would be compiled twice (duplicate symbols).
// Each module lives in its own namespace (gf63g::m_<module>, gf63g::aerun), so the modules' file-local helpers
// cannot collide here. Same strict FP flags as gf63_params.cpp (-ffp-contract=off, no fast math).
#include "gf63g_aemeter.cpp"
#include "gf63g_exposehq.cpp"
#include "gf63g_aecore.cpp"
#include "gf63g_aerun.cpp"
#include "gf63g_aerun_top.cpp"
#include "gf63g_hdrcurves.cpp"
#include "gf63g_tables.cpp"
#include "gf63g_shot.cpp"
