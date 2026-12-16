#!/usr/bin/env bash
set -eu
export VTHREADS=6 OPENBLAS_NUM_THREADS=1 VIT_INT8=1
python3 repro/detect.py --head fast.npz --bench real
python3 repro/detect.py --head full.npz --bench real
python3 repro/detect.py --head full.npz --bench events

