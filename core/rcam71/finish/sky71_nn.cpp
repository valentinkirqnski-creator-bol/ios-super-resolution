// SkySegmenter graph executor (see sky71_nn.h).
#include "sky71_nn.h"
#include <algorithm>

namespace f71 {
namespace sky {
namespace {
Shape4 shape_of(const Tensor& t) {
    Shape4 s;
    const auto& d = t.shape;
    if (d.size() == 4) { s.n = d[0]; s.h = d[1]; s.w = d[2]; s.c = d[3]; }
    else if (d.size() == 1) { s.c = d[0]; }
    return s;
}
// SAME padding offsets (TFLite ComputePaddingHeightWidth): total = max((out-1)*stride + k - in, 0), top = total/2
int same_pad(int in, int out, int k, int stride) { return std::max((out - 1) * stride + k - in, 0) / 2; }
}  // namespace

bool run_network(const Model& m, const std::vector<float>& in, std::vector<float>& out, Arith arith,
                 std::string& err, const NodeHook& hook) {
    const size_t nt = m.tensors.size();
    std::vector<std::vector<float>> val(nt);
    std::vector<int> last_use(nt, -1);
    for (size_t i = 0; i < m.nodes.size(); ++i)
        for (int k : {m.nodes[i].in0, m.nodes[i].in1, m.nodes[i].in2})
            if (k >= 0) last_use[k] = (int)i;
    const Shape4 is = shape_of(m.tensors[m.input]);
    if (in.size() != is.count()) { err = "sky nn: input size mismatch"; return false; }
    val[m.input] = in;
    auto get = [&](int k) -> const float* { return m.tensors[k].is_const ? m.tensors[k].f.data() : val[k].data(); };
    for (size_t i = 0; i < m.nodes.size(); ++i) {
        const Node& n = m.nodes[i];
        const Tensor& to = m.tensors[n.out];
        const Shape4 os = shape_of(to);
        const Shape4 xs = shape_of(m.tensors[n.in0]);
        if (!m.tensors[n.in0].is_const && val[n.in0].size() != xs.count()) { err = "sky nn: missing input"; return false; }
        std::vector<float> y(os.count());
        switch (n.op) {
            case Op::Conv2D: {
                const Tensor& w = m.tensors[n.in1];
                const int kh = w.shape[1], kw = w.shape[2];
                const int pt = n.same_padding ? same_pad(xs.h, os.h, kh, n.stride) : 0;
                const int pl = n.same_padding ? same_pad(xs.w, os.w, kw, n.stride) : 0;
                conv2d(arith, get(n.in0), xs, w.f.data(), kh, kw, get(n.in2), n.stride, pt, pl, n.relu, y.data(), os);
                break;
            }
            case Op::DepthwiseConv2D: {
                const Tensor& w = m.tensors[n.in1];
                const int kh = w.shape[1], kw = w.shape[2];
                const int pt = n.same_padding ? same_pad(xs.h, os.h, kh, n.stride) : 0;
                const int pl = n.same_padding ? same_pad(xs.w, os.w, kw, n.stride) : 0;
                depthwise_conv2d(arith, get(n.in0), xs, w.f.data(), kh, kw, get(n.in2), n.stride, pt, pl,
                                 n.depth_multiplier, n.relu, y.data(), os);
                break;
            }
            case Op::Add: case Op::Mul: {
                const Tensor& b = m.tensors[n.in1];
                const size_t bn = b.is_const ? b.f.size() : val[n.in1].size();
                if (n.op == Op::Add) add(arith, get(n.in0), xs, get(n.in1), bn, n.relu, y.data());
                else mul(arith, get(n.in0), xs, get(n.in1), bn, n.relu, y.data());
                break;
            }
            case Op::Pad: pad(get(n.in0), xs, m.tensors[n.in1].i.data(), y.data(), os); break;
            case Op::MaxPool2D: {
                const int pt = n.same_padding ? same_pad(xs.h, os.h, n.pool, n.stride) : 0;
                const int pl = n.same_padding ? same_pad(xs.w, os.w, n.pool, n.stride) : 0;
                max_pool(get(n.in0), xs, n.pool, n.stride, pt, pl, n.relu, y.data(), os);
                break;
            }
            case Op::ResizeBilinear:
                resize_bilinear(arith, get(n.in0), xs, n.align_corners, n.half_pixel, y.data(), os);
                break;
            case Op::Logistic: logistic(arith, get(n.in0), xs.count(), y.data()); break;
        }
        if (hook) hook(n, y.data(), y.size());
        val[n.out].swap(y);
        for (int k : {n.in0, n.in1, n.in2})
            if (k >= 0 && last_use[k] == (int)i && k != m.output) std::vector<float>().swap(val[k]);
    }
    out = val[m.output];
    return true;
}

}  // namespace sky
}  // namespace f71
