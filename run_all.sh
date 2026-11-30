#!/bin/bash
cd /home/claude/bfly
export RW=2560 RH=1440 DUR=30 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 0 9 | xargs -P 2 -I{} bash -c 'i={}; s=$((i*90)); e=$((s+90)); python3 render.py chunk $s $e chunks/c$(printf %02d $i).mp4 > logs/c$i.log 2>&1'
echo ALLDONE > logs/all.done
