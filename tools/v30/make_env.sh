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
if [[ -n "${V30_WHEEL_DIR:-}" ]]; then
    wheel_lock="$destination/verified-wheels.lock"
    "$V30_CPYTHON" -IB - "$V30_WHEEL_DIR" "$configs/requirements.lock" "$wheel_lock" <<'PYEOF'
import hashlib
from pathlib import Path
import re
import sys
wheels, lock, out = map(Path, sys.argv[1:])
content = lock.read_text()
lines = []
for pkg, version in (("numpy", "2.3.5"), ("scipy", "1.16.3")):
    path, = sorted(wheels.resolve().glob(f"{pkg}-{version}-cp313-cp313-*.whl"))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    section = re.search(rf"(?m)^{pkg}=={re.escape(version)}[^\n]*(?:\n    --hash=sha256:[a-f0-9]+[^\n]*)*", content)
    assert section and re.search(rf"--hash=sha256:{sha}\b", section.group()), (pkg, sha)
    lines.append(f"{path.as_uri()} --hash=sha256:{sha}")
out.write_text("\n".join(lines)+"\n")
PYEOF
    "$V30_UV" pip install --offline --no-index --no-deps --require-hashes --python "$destination/bin/python" -r "$wheel_lock"
else
    "$V30_UV" pip sync --python "$destination/bin/python" --require-hashes --only-binary :all: "$configs/requirements.lock"
fi
"$V30_UV" pip check --python "$destination/bin/python"
"$destination/bin/python" -IB -c 'import platform,numpy,scipy; print(platform.python_version(),numpy.__version__,scipy.__version__); assert (platform.python_version(),numpy.__version__,scipy.__version__)==("3.13.9","2.3.5","1.16.3")'
