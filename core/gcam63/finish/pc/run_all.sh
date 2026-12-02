#!/usr/bin/env bash
# The PC bit-identity matrix of the finishing port (after build.sh t_e2e t_units t_stages):
#   GF63_REF=<gcam63_finish_repro> GF63_OUT=<build dir> bash core/gcam63/finish/pc/run_all.sh
# 1. unit checks; 2. the reference's 9 runs end to end vs GCam's own JPEG (tr/p_<run>/gcam.jpg, = gfinish.exe);
# 3. per-stage + JPEG vs the reference functions in-process for the app's configurations:
#    (a) 12 MP merge -> RAISR 2x -> 8064 x 6048, (b) synthetic 48 MP merge -> 8064 x 6048, no RAISR.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REF="${GF63_REF:-C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam63_finish_repro}"
OUT="${GF63_OUT:-$(cd "$(dirname "$0")" && pwd)/build}"
cd "$OUT"
fail=0
./t_units.exe || fail=1
export GF63_POISON=1   # CPU device fills new buffers with garbage: reads before writes would change the output
run() {
    # --rect-a: GCam's ground truth (harness/finish63.py) received the rect-A image with an empty crop (README "Crop")
    ./t_e2e.exe "$REF/runs/$2" "$REF/runs/params_$1" "out_$1.jpg" --rect-a --ref "$REF/tr/p_$1/gcam.jpg" > "log_$1.txt" 2>&1
    local rc=$?
    echo "$1: $(grep -o 'BYTE-IDENTICAL\|DIFFERENT.*\|FAILED.*' "log_$1.txt") ($(grep -o '[0-9]* bytes, [0-9]* ms, peak device buffers [0-9.]* MB' "log_$1.txt"))"
    [ $rc -ne 0 ] && fail=1
    rm -f "out_$1.jpg"
}
run b12_2x burst12_2x/merged_rgb_u16.npy
run b12_1x sabre/b12_1x/_work_burst12_1x/merged_rgb_u16.npy
run b9_2x burst9_2x/merged_rgb_u16.npy
run b9_1x sabre/b9_1x/_work_burst9_1x/merged_rgb_u16.npy
run b4_2x sabre/b4_2x/_work_burst4_zoom2x/merged_rgb_u16.npy
run b4_1x sabre/b4_1x/_work_burst4_1x/merged_rgb_u16.npy
run b11_2x b11_2x/merged_rgb_u16.npy
run b11_1x sabre/b11_1x/_work_burst11_1x/merged_rgb_u16.npy
run b12_2x_mod b12_2x_mod/merged_rgb_u16.npy
echo "== app (a): burst12 12 MP merge -> RAISR -> 8064x6048"
./t_stages.exe "$REF/runs/sabre/b12_1x/_work_burst12_1x/merged_rgb_u16.npy" "$REF/runs/params_b12_1x" --final 8064 6048 || fail=1
echo "== app (b): burst9 synthetic 48 MP merge -> 8064x6048"
./t_stages.exe "$REF/runs/sabre/b9_1x/_work_burst9_1x/merged_rgb_u16.npy" "$REF/runs/params_b9_1x" --up2 || fail=1
echo "== generated parameters (no params dir): the 11-case matrix + rect-B (needs WORK=<dir> with make_shot dirs / rect-B GTs)"
if [ -n "${WORK:-}" ]; then
    "${PYTHON:-python}" -I "$HERE/run_gen_matrix.py" "$OUT" "$WORK" || fail=1
fi
[ $fail -eq 0 ] && echo "ALL BIT-IDENTICAL" || echo "FAILURES"
exit $fail
