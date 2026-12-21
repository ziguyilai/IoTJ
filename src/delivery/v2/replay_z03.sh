#!/bin/bash
set -euo pipefail
: "${PY:?locked Python 3.11.15}" "${DEST:?new absolute destination}"
export PYTHONPATH="$PWD/src" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -m delivery.v2.cli run --id Z03 --config configs/v2/protocol_v2.json --matrix configs/v2/experiments_v2.json --fixtures fixtures/v2/acceptance_v2.json --out "$DEST/Z03-r01"
