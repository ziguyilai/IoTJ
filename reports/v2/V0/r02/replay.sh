#!/bin/bash
set -euo pipefail
: "${OLD:?set OLD to the verified extracted S3 root}" "${PY:?set PY to locked Python 3.11.15}" "${DEST:?set DEST to a new directory}"
export PYTHONPATH="$PWD/src" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -m delivery.v2.restore --archive "$OLD" --out "$DEST/Z00-r02"
