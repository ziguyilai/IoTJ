# IoTJ delivery v1.0

[IoTJ V3 开发记录与 V30–V32 成果](docs/v3/README.md)
S0 to S2. CPU, CPython 3.11.15, NumPy PCG64. Run from repository root.
Source archive SHA256 3c04172c50f29c21d6ed99d653f48a4eebc9e4e6fe47c784a38a423216a95d8e
Original 21 members verified locally. Only configuration, acceptance examples and templates copied.
    sha256sum -c subset.sha256
    uv venv --python 3.11.15 .venv
    uv pip sync --python .venv/bin/python requirements.lock
    export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
    .venv/bin/python -m delivery.cli validate
    .venv/bin/python -m pytest -q
E00 proceeds only with the frozen configuration. Never reuse an output directory.

    .venv/bin/python -m delivery.cli run --id E00 --root 1103 --out runs/E00-r1103-v01
    .venv/bin/python -m delivery.cli summarize --run runs/E00-r1103-v01

The 50-slot warmup cycles through validation slots. Timing includes legal action checks.
Fixture decisions are provided, never inferred by NOW. Positive-part scores use train B only.
A class absent in training falls back to the pooled positive-part score. Ties use position.
Truth, seeds and all per-request records are evaluator-only. No online truth feedback.

## S2 / E01
Run from clean source A after installing the locked environment and setting PYTHONPATH=src.
    python -m delivery.cli validate
    python -m pytest -q
    python -m delivery.cli run --id E01 --root 1103 --out runs/E01-r1103-v02
    python -m delivery.cli summarize --run runs/E01-r1103-v02

Exact deterministic verification, no trajectory samples or training. Joint tables have one run_id
given by parent directory, summary and manifest, with relative file lists for each method.
F17.csv contains all permutations in itertools index order. F18.csv is fixed k=2.
grid_id joins grid.csv to grid_actions.csv. The two specified fixed costs are augmented by
the midpoint; other prices are nondecreasing Cartesian low/mid/high combinations for each
position. For zero price outside the terminal use nonterminal tie order. Terminal tie in F22.
states.csv uses load 0 calm, 1 busy, class counts A B C D. DP_TRUE uses count states. Policies use every original ordered request sequence,
indices start at zero. For STATIC select at p=0, but evaluate R at BOTH valid continuation
curves for Eq.17. ROBUST takes the three-candidate decision. Both receive exact single-column
marginals only for instantaneous bounds; future curves for this theorem check use the true
transition as an explicit idealized input. 'known' uses true means and continuation as a
consistency control, not an online competitor. conditional.csv gives one row per initial
observation and policy with occupancy calculated along its own decisions. Units are ticks of
expected saving. No empirical network guarantee implied. diagnostics.json is not in the grid.

## E02 S3 pilot
Python 3.11.15. Use uv pip sync with requirements.lock and an explicit CPU PyTorch index.
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python check_all.py runs/new/checks
for r in 1103 2207; do python -m delivery.cli run --id E02 --root "$r" --out "runs/new/E02-$r" || exit 1; done

Pilot only. Validation every four fitted passes (post-sync frozen self-target) or two PPO batches.
Choose earliest min recursive MSE or mean validation W respectively. Validation is untimed, no tuning.
PPO uses STOP first and raw order, -1 for forced completion. Joint log ratio recomputed per slot.
PPO and PPO_I differ only in interval channels and specified independent seed stream.
GUIDED scores one whole curve per head, sorted then projected, without budget input.
ROLL window includes current, TAB uses full horizon. True process parameters excluded from features.
One sequential process per method. Report maximum RSS including Python/torch and evaluator.
All features derived from training data. The calibration group is generated but never fitted.
