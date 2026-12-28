#!/usr/bin/env bash
set -euo pipefail
test "$#" = 2
kit=$(realpath "$1")
out=$(realpath -m "$2")
repo=$(git rev-parse --show-toplevel)
test -z "$(git status --porcelain)"
test -f "$kit/tools/verify.py"
: "${V30_PYTHON:?set V30_PYTHON to the locked interpreter}"
test -x "$V30_PYTHON"
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_NO_CONFIG=1
umask 077
mkdir "$out"
cd "$out"
{
  git -C "$repo" rev-parse HEAD
  date --iso-8601=seconds
  uname -srm
  lscpu | awk -F: '/^CPU\(s\):|^Model name:/ { print }'
  "$V30_PYTHON" -B - <<'PYEOF'
import platform
import numpy
import scipy
versions = (platform.python_version(), numpy.__version__, scipy.__version__)
print("Python, NumPy, SciPy:", *versions, flush=True)
assert versions == ("3.13.9", "2.3.5", "1.16.3"), versions
PYEOF
  /usr/bin/time -p "$V30_PYTHON" -B "$kit/tools/verify.py" --replay
  grep -Fx 'REPLAY OK 7' replay.log >/dev/null
  replay=$(find . -maxdepth 1 -type d -name 'replay_*' -print)
  test -d "$replay"
  "$V30_PYTHON" -IB "$repo/tools/v30/compare.py" "$kit/reference" "$replay" comparison.json
  test -z "$(git -C "$repo" status --porcelain)"
  date --iso-8601=seconds
} 2>&1 | tee replay.log
