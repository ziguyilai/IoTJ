#!/usr/bin/env bash
set -euo pipefail
test "$#" = 1
destination=$(realpath -m "$1")
configs=$(git rev-parse --show-toplevel)/configs/v3/v30
export UV_NO_CONFIG=1 UV_LINK_MODE=copy UV_DEFAULT_INDEX=https://pypi.org/simple
: "${V30_UV:?path to uv}" "${V30_CPYTHON:?path to CPython 3.13.9}"
"$V30_CPYTHON" -IB -c 'import sys; assert sys.version_info[:3] == (3, 13, 9), sys.version'
test ! -e "$destination"
"$V30_UV" venv --python "$V30_CPYTHON" --no-project "$destination"
"$V30_UV" pip sync --python "$destination/bin/python" --require-hashes --only-binary :all: "$configs/requirements.lock"
"$V30_UV" pip check --python "$destination/bin/python"
"$destination/bin/python" -IB -c 'import platform,numpy,scipy; print(platform.python_version(),numpy.__version__,scipy.__version__); assert (platform.python_version(),numpy.__version__,scipy.__version__)==("3.13.9","2.3.5","1.16.3")'
