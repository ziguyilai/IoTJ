#!/usr/bin/env bash
set -euo pipefail
: "${PY:?absolute path to the locked Python}" "${Z:?absolute path to original Z04-r02}" "${DEST:?new absolute audit directory}"
export PYTHONPATH="$PWD/src" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
test -z "$(git status --porcelain)"
git diff --exit-code decbd342908c8aaf0a9a0a77ddbc6093e989b251 -- src configs tests
mkdir "$DEST"
Q=review/z04
git rev-parse HEAD
(cd "$Z/.." && sha256sum --quiet -c SHA256SUMS.txt)
pids=()
for r in F D; do
  for root in 7013 7043; do
    "$PY" "$Q/actions.py" "$Z" "$DEST" "$root" "$r" &
    pids+=($!)
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$PY" "$Q/selector.py" "$Z" "$DEST"
"$PY" "$Q/integer.py" "$DEST"
"$PY" "$Q/forward.py" "$Z" "$DEST"
"$PY" "$Q/records.py" "$Z" "$DEST"
"$PY" "$Q/metrics.py" "$Z" "$DEST"
"$PY" "$Q/witness.py" "$DEST"
"$PY" reports/v2/V2/r02/audit_z04.py "$Z" "$DEST/accounting"
test -z "$(git status --porcelain)"
