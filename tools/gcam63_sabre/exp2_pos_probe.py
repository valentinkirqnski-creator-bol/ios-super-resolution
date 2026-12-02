"""This GPU's exp2 for POSITIVE float32 inputs (binades E0..E1) vs (float)exp2((double)x): deviation counts per binade,
and the bitmaps (diff / up) saved to <out>/exp2_pos_{diff,up}.npy for binades with deviations."""
import numpy as np, moderngl, sys
E0, E1 = int(sys.argv[2]), int(sys.argv[3])
ctx = moderngl.create_standalone_context(require=430)
N = 4096
prog = ctx.program(vertex_shader='''#version 430
in vec2 position; void main(){ gl_Position = vec4(position, 0.0, 1.0); }''', fragment_shader='''#version 430
precision highp float; uniform sampler2D A; layout(location=0) out float o;
void main(){ float a = texelFetch(A, ivec2(gl_FragCoord.xy), 0).r; o = exp2(a); }''')
vao = ctx.vertex_array(prog, [(ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], np.float32).tobytes()), '2f', 'position')])
fbo = ctx.framebuffer(color_attachments=[ctx.texture((N, N), 1, dtype='f4')]); fbo.use(); ctx.viewport = (0, 0, N, N)
t = ctx.texture((N, N), 1, dtype='f4'); t.filter = (moderngl.NEAREST, moderngl.NEAREST); prog['A'] = 0
m = np.arange(1 << 23, dtype=np.uint32)
nb = E1 - E0 + 1
diff = np.zeros(nb << 23, np.bool_); up = np.zeros(nb << 23, np.bool_)
tot = 0
for e in range(E0, E1 + 1):
    x = ((np.uint32(e) << 23) | m).view(np.float32)
    t.write(np.concatenate([x, x]).tobytes()); t.use(0)
    vao.render(moderngl.TRIANGLES, vertices=3)
    g = np.frombuffer(fbo.read(components=1, dtype='f4'), np.float32)[:1 << 23]
    ref = np.exp2(x.astype(np.float64)).astype(np.float32)
    fin = np.isfinite(ref)
    d = np.where(fin, g.view(np.int32).astype(np.int64) - ref.view(np.int32), 0)
    o = (e - E0) << 23
    diff[o:o + (1 << 23)] = d != 0; up[o:o + (1 << 23)] = d > 0
    tot += int((d != 0).sum())
    print(e, 'differs %.5f' % (d != 0).mean(), 'max|d|', int(np.abs(d).max()), flush=True)
print('total deviations', tot)
np.save(sys.argv[1] + '/exp2_pos_diff.npy', np.packbits(diff, bitorder='little'))
np.save(sys.argv[1] + '/exp2_pos_up.npy', np.packbits(up, bitorder='little'))
