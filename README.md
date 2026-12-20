# IoTJ delivery v1.0
S0/S1 only. CPU, CPython 3.11.15, NumPy PCG64. Run from repository root.
Source archive SHA256 3c04172c50f29c21d6ed99d653f48a4eebc9e4e6fe47c784a38a423216a95d8e
Original 21 members verified locally. Only configuration, acceptance examples and templates copied.
    sha256sum -c subset.sha256
    uv venv --python 3.11.15 .venv
    uv pip sync --python .venv/bin/python requirements.lock
    export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
    .venv/bin/python -m delivery.cli validate
    .venv/bin/python -m pytest -q
E00 proceeds only with the frozen configuration. Never reuse an output directory.
