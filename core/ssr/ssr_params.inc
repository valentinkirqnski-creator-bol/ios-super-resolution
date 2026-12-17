// ssr_params.inc - the uniforms of the SSR merge kernels (ssr_kernels.inc), one layout for C++ and Metal:
//   C++: #define SSR_EMIT(...) __VA_ARGS__ ; Metal: stringized and prepended to the kernel text. All fields 32-bit.
// py0 / prows: the precision buffer holds guide rows py0 .. py0 + prows - 1 (the band window; full frame: 0, gh).
SSR_EMIT(
struct SsrP {
    int W; int H; int gw; int gh;
    int fw; int fh; int uw; int uh;
    int dw; int dh; int ow; int oh;
    int is_ref; int soft; int band_y0; int lut_w;
    float noise_off_x; float noise_off_y; float noise_scale_x; float noise_scale_y;
    float flow_off_x; float flow_off_y; float flow_scale_x; float flow_scale_y;
    float unb_off_x; float unb_off_y; float unb_scale_x; float unb_scale_y;
    float r_off_x; float r_off_y; float r_scale_x; float r_scale_y;
    float gvt; float rp_x; float rp_y; float rp_z;
    float rp_w; float r_boost; float unb_motion_th; float frame_t;
    float pp1_x; float pp1_y; float pp1_z; float pp1_w;
    float pp2_x; float pp2_y; float ref_boost; float k_var_green;
    float k_var_rgb; int py0; int prows; int pad0;
};
)
