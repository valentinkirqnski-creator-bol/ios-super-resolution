// uniforms.h - the DrawUniforms record of the reference's gllog.h (scratchpad/sabre63_repro/src/gllog.h): the
// uniform values of one GPU draw by name, as setup_shot (shot.cpp) builds them. The trace reader is not needed.
#pragma once
#include <map>
#include <string>
#include <vector>

namespace sabre63 {

struct DrawUniforms {
    int prog = 0;
    std::map<std::string, std::vector<double>> u;
    const std::vector<double> &get(const std::string &n) const {
        static const std::vector<double> empty;
        auto it = u.find(n);
        return it == u.end() ? empty : it->second;
    }
    // APP CHANGE: a missing uniform reads 0 (the reference prints and exits); setup_shot always sets every one
    float f(const std::string &n, int i = 0) const {
        const auto &v = get(n);
        return (int)v.size() <= i ? 0.0f : (float)v[i];
    }
};

}  // namespace sabre63
