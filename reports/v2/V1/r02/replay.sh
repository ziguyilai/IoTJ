#!/bin/bash
set -euo pipefail
: "${OLD:?verified S3 archive}" "${K:?handoff root}" "${PY:?locked interpreter}" "${DEST:?new directory}"
export PYTHONPATH="$PWD/src" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
common=(--config configs/v2/protocol_v2.json --matrix configs/v2/experiments_v2.json)
"$PY" -m delivery.v2.cli run --id Z01 "${common[@]}" --fixtures fixtures/v2/acceptance_v2.json --out "$DEST/Z01-r02"
"$PY" -m delivery.v2.cli run --id Z02 "${common[@]}" --archive "$OLD" --expected "$K/audit/E02_三种方法漏解逐时隙复核_补审.csv" --out "$DEST/Z02-r02"
"$PY" -m delivery.v2.crosscheck
