#!/bin/bash
cd /home/claude/bfly
export RW=2160 RH=3840 FOVS=0.72 DUR=30 X264P=medium CRF=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 0 14 | xargs -P 2 -I{} bash -c 'i={}; s=$((i*60)); e=$((s+60)); python3 render.py chunk $s $e chunks_v/v$(printf %02d $i).mp4 > logs_v/v$i.log 2>&1'
echo ALLDONE > logs_v/all.done
