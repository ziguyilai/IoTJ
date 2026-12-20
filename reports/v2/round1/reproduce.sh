#!/bin/bash
# Run next to the two review zip files. No training, no network and no writes to KIT.
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${K:?absolute path to verified IoTJ_v2}" "${PY:?absolute path to locked Python 3.11.15}" "${WORK:?absolute path to a NEW folder}"
[[ "$K" = /* && "$PY" = /* && "$WORK" = /* ]]
mkdir "$WORK"
cd "$HERE"
export PY K WORK PYTHONNOUSERSITE=1
export OLD="$WORK/input/IoTJ_S0-S3_20261220_2c082a3"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
"$PY" "$K/tools/check_package.py"
"$PY" -m zipfile -e "$K/archive/IoTJ_S0-S3_20261220_2c082a3.zip" "$WORK/input"
chmod -R a-w "$WORK/input"
for entry in 'iotj-v2-v0-r03 V0' 'iotj-v2-v1-r02 V1';do
    read -r tag stage <<< "$entry"
    cd "$HERE"
    sha256sum -c "$tag.sha256"
    folder="$WORK/$tag"
    "$PY" -m zipfile -e "$tag.zip" "$folder"
    (cd "$folder/$stage" && sha256sum --quiet -c SHA256SUMS.txt)
    read -r a b label < "$folder/$stage/commits.txt"
    test "$label" = "$tag"
    git clone -q --no-checkout "$folder/code.bundle" "$folder/repo"
    cd "$folder/repo"
    git fsck --full --strict
    git bundle verify "$folder/code.bundle" >/dev/null
    test "$(git rev-parse "$tag^{commit}")" = "$b"
    git switch -q --detach "$a"
    test "$(git rev-parse HEAD)" = "$a"
    export PYTHONPATH="$PWD/src" DEST="$folder/new"
    if [ "$stage" = V1 ];then "$PY" -m pytest -q;fi
    bash "$folder/$stage/replay.sh"
    cd "$DEST"
    count=0
    while IFS= read -r -d '' f;do
        cmp "$f" "$folder/$stage/$f"
        count=$((count+1))
    done < <(find . -type f \( -name '*.csv' -o -name summary.json \) ! -name files.csv -print0)
    if [ "$stage" = V1 ];then test "$count" = 25;else test "$count" = 1;fi
    echo "$tag: $count data files identical"
done
