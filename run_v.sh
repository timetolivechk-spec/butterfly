#!/bin/bash
cd /home/claude/bfly
export RW=2160 RH=3840 FOVS=0.72 DUR=30 X264P=medium CRF=17 X264X=rc-lookahead=8:ref=2:threads=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job(){ i=$1; o=chunks_v/v$(printf %02d $i).mp4; [ -f $o ] && return 0; s=$((i*60)); e=$((s+60)); python3 render.py chunk $s $e $o > logs_v/v$i.log 2>&1; }
export -f job
seq 0 14 | xargs -P 2 -I{} bash -c 'job {}'
# retry anything that failed (e.g. OOM), one at a time
for i in $(seq 0 14); do job $i; done
echo ALLDONE > logs_v/all.done
