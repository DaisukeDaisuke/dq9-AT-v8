#!/usr/bin/env bash
set -eu
export VTHREADS=6 OPENBLAS_NUM_THREADS=1
python3 repro/detect.py --head full.npz --fit out/head_1_11.json --bench real
python3 repro/detect.py --head fast.npz --fit out/head_1_11.json --layers 4,8 --bench real
python3 repro/detect.py --head double.npz --fit out/head_2_11.json --bench real --n 15
bash repro/solo.sh

