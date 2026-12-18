// Metal compute kernels of the RCam 9.8 resolve (sb98_resolve.h), the GPU twin of cpu/resolve98.cpp's resolve98_rows:
// bit-identical output (integer demosaic on 16-bit lanes + the blend's float operations each rounded on its own).
// Compiled at run time from mfm98_metal_src.h (kMfm98ResolveSrc) ALWAYS with fast math off -- also when the merge
// kernels use the fast variant -- so the resolve never depends on the compiler's fast-math choices.
// Binding: buffer(0) = parameters (setBytes), then the data buffers in argument order. 2-D grids (x = column, y = row).
#if !defined(SB98_SHIM)
#include <metal_stdlib>
using namespace metal;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif
#pragma clang fp contract(off)
#endif

#include "sb98_resolve.h"

// pass 1: green plane of the band, gw x gh at (gy0, gx0) = rows y0 - 1 .. y0 + rows, columns -1 .. W
kernel void sb98_k_res_green(constant Sb98ResolveP &p [[buffer(0)]], device const ushort *tex [[buffer(1)]],
                             device short *g [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    g[(sb98_i64)gid.y * p.gw + gid.x] = (short)sb98r_green(p, tex, p.gy0 + (int)gid.y, p.gx0 + (int)gid.x);
}

// pass 2: output rows [y0, y0 + rows), RGB uint16, row stride 3 W
kernel void sb98_k_res_output(constant Sb98ResolveP &p [[buffer(0)]], device const ushort *tex [[buffer(1)]],
                              device const short *g [[buffer(2)]], device ushort *out [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.W || (int)gid.y >= p.rows) return;
    uint o3[3];
    sb98r_output(p, tex, g, p.y0 + (int)gid.y, (int)gid.x, o3);
    const sb98_i64 i = ((sb98_i64)gid.y * p.W + gid.x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)o3[c];
}
