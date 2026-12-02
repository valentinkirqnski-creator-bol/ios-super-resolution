"""The finishing port with its OWN parameter generation (no params dir) vs GCam's JPEGs on the reference matrix.
For each run: gcam63_finish_repro/tools/make_shot.py (DNG only -> shot.txt + base_raw.npy) into WORK, then
t_e2e.exe <merge> shot:<dir> and a byte comparison with GCam's JPEG.
GCam's ground truth of the reference matrix (harness/finish63.py) hands FinishRaw the rect-A image with an EMPTY crop,
so these runs use --rect-a (variants: rect_a; ae_first = rect_a + the app's call order). GCam with the rect-B buffer +
crop (the real FinishShot input; GT made by our patched oracle, README "Crop") is the variant rect_b, available for
the runs listed in RECT_B (GT under <work>/<dir>).
usage: python -I run_gen_matrix.py <build dir with t_e2e.exe> <work dir> [run ...] [--variants=rect_a,ae_first]
env GF63_REF = gcam63_finish_repro (read-only)."""
import os
import subprocess
import sys

REF = os.environ.get('GF63_REF', r'C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam63_finish_repro')
RUNS = {  # name: (run dir, GCam JPEG, final size or None)  (= gcam63_finish_repro/tests/t_e2e.py)
    'b12_2x': ('runs/burst12_2x', 'tr/p_b12_2x/gcam.jpg', (4032, 3024)),
    'b12_1x': ('runs/sabre/b12_1x/_work_burst12_1x', 'tr/p_b12_1x/gcam.jpg', None),
    'b9_2x': ('runs/burst9_2x', 'tr/p_b9_2x/gcam.jpg', (4032, 3024)),
    'b9_1x': ('runs/sabre/b9_1x/_work_burst9_1x', 'tr/p_b9_1x/gcam.jpg', None),
    'b4_2x': ('runs/sabre/b4_2x/_work_burst4_zoom2x', 'tr/p_b4_2x/gcam.jpg', (4032, 3024)),
    'b4_1x': ('runs/sabre/b4_1x/_work_burst4_1x', 'tr/p_b4_1x/gcam.jpg', None),
    'b11_2x': ('runs/b11_2x', 'tr/p_b11_2x/gcam.jpg', (4032, 3024)),
    'b11_1x': ('runs/sabre/b11_1x/_work_burst11_1x', 'tr/p_b11_1x/gcam.jpg', None),
    'b12_2x_mod': ('runs/b12_2x_mod', 'tr/p_b12_2x_mod/gcam.jpg', (4032, 3024)),
    'b9_2x_mod2': ('runs/b9_2x_mod2', 'runs/b9_2x_mod2/gcam.jpg', (4032, 3024)),
    'b12_1x_a': ('runs/b12_1x_a', 'runs/b12_1x_a/gcam.jpg', (8064, 6048)),
}
VARIANTS = {'rect_a': ['--rect-a'], 'ae_first': ['--rect-a', '--ae-first'], 'rect_b': [], 'rect_b_ae_first': ['--ae-first']}
# rect-B ground truths (GCam oracle with the rect-B buffer + crop): run -> (merge .npy, GCam jpg), relative to <work>
RECT_B = {
    'b12_2x': ('orcB_b12_2x/merged_rgb_u16.npy', 'orcB_b12_2x/gcam_rectb.jpg'),
    'b12_2x_noise': ('orc_b12_2x/merged_rgb_u16.npy', 'orc_b12_2x/gcam_rectb.jpg'),
    'b12_1x': ('orcB_b12_1x/merged_rgb_u16.npy', 'orcB_b12_1x/gcam_rectb.jpg'),
    'b12_1x_noise': ('orc_b12_1x/merged_rgb_u16.npy', 'orc_b12_1x/gcam_rectb.jpg'),
    'b12_1x_a': ('orcB_b12_1x/merged_rgb_u16.npy', 'orcB_b12_1x/gcam_rectb_a.jpg'),
}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    var = ['rect_a', 'ae_first']
    for a in sys.argv[1:]:
        if a.startswith('--variants='):
            var = a.split('=', 1)[1].split(',')
    build, work = args[0], args[1]
    names = args[2:] or list(RUNS)
    exe = os.path.join(build, 't_e2e.exe')
    fails = 0
    for n in names:
        base = n.replace('_noise', '')
        run, gt, final = RUNS[base]
        shot = os.path.join(work, base)
        if not os.path.exists(os.path.join(shot, 'base_raw.npy')):
            cmd = [sys.executable, '-I', os.path.join(REF, 'tools', 'make_shot.py'), os.path.join(REF, run), shot]
            if final:
                cmd += ['--final', str(final[0]), str(final[1])]
            subprocess.run(cmd, check=True, capture_output=True)
        for v in var:
            merge, ref = os.path.join(REF, run, 'merged_rgb_u16.npy'), os.path.join(REF, gt)
            if v.startswith('rect_b'):
                if n not in RECT_B or not os.path.exists(os.path.join(work, RECT_B[n][1])):
                    continue
                merge, ref = os.path.join(work, RECT_B[n][0]), os.path.join(work, RECT_B[n][1])
            elif n != base:
                continue
            out = os.path.join(work, 'out_%s_%s.jpg' % (n, v))
            r = subprocess.run([exe, merge, 'shot:' + shot, out, '--ref', ref] + VARIANTS[v], capture_output=True,
                               text=True)
            lines = r.stdout.splitlines()
            res = [l for l in lines if l.startswith('BYTE-IDENTICAL') or l.startswith('DIFFERENT')]
            prm = [l for l in lines if l.startswith('params:')]
            wr = [l for l in lines if l.startswith('wrote')]
            if r.returncode:
                fails += 1
            print('%-11s %-9s %s | %s | %s' % (n, v, res[0].split(' to ')[0] if res else 'FAILED ' + r.stderr.strip()[-200:],
                                          prm[0][8:] if prm else '', wr[0].split(': ', 1)[1] if wr else ''), flush=True)
            if os.path.exists(out):
                os.remove(out)
    print('ALL BYTE-IDENTICAL' if not fails else '%d FAILURES' % fails)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
