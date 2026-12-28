"""Verify the reference replay without numeric tolerance on discrete columns."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

# Only measured, continuous quantities can use numeric tolerance.  Right is
# an indicator in trials.csv and a proportion in summary.csv.
TABLES = {
    "plans.csv": (8, "B_seconds", "max_gain_width_s worst_decision_loss_s"),
    "minimum.csv": (11, "tolerance_s", ""),
    "pilot/trials.csv": (15600, "scenario rep percent method",
                         "bound historical loss wait oracle_wait"),
    "pilot/summary.csv": (156, "scenario percent method",
                          "bound historical loss wait oracle_wait right"),
    "pilot/paired.csv": (672, "scenario percent reference metric", "difference low high"),
    "pilot/stop_trials.csv": (4800, "scenario rep method tolerance",
                              "bound historical future_loss"),
    "pilot/stop_summary.csv": (48, "scenario tolerance method",
                               "queries percent bound historical future_loss"),
}
TOLERANCE = Decimal("1e-9")


def require(ok, diagnosis):
    if not ok:
        raise ValueError(diagnosis)


def load(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.reader(source))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference, replay):
    summary = {}
    expected_files = set(TABLES)
    for directory in (reference, replay):
        actual_files = {p.relative_to(directory).as_posix() for p in directory.rglob("*.csv")}
        require(actual_files == expected_files, f"{directory.name} CSV inventory differs")
    for name, (expected_rows, key_names, numeric_names) in TABLES.items():
        original = reference / name
        generated = replay / name
        head, *expected = load(original)
        other_head, *actual = load(generated)
        require(head == other_head and len(head) == len(set(head)), f"{name} header differs")
        require(len(expected) == len(actual) == expected_rows, f"{name} row count differs")
        columns = tuple(head.index(column) for column in key_names.split())
        numeric = set(numeric_names.split())
        keys = set()
        row_location = None
        max_error = Decimal(0)
        differing_numeric = 0
        for row, (left, right) in enumerate(zip(expected, actual, strict=True), start=2):
            require(len(left) == len(right) == len(head), f"{name}:{row} column count differs")
            key = tuple(left[i] for i in columns)
            require(key not in keys, f"{name}:{row} repeated key {key}")
            keys.add(key)
            for column, a, b in zip(head, left, right, strict=True):
                location = f"{name}:{row} {key} column {column}"
                if column in numeric:
                    x, y = Decimal(a), Decimal(b)
                    require(x.is_finite() and y.is_finite(), f"{location} nonfinite")
                    error = abs(x-y)
                    require(error <= TOLERANCE, f"{location} {a} != {b}; error={error}")
                    differing_numeric += error != 0
                    if error > max_error:
                        max_error = error
                        row_location = {"line": row, "key": key, "column": column,
                                        "expected": a, "actual": b}
                else:
                    require(a == b, f"{location} discrete value {a!r} != {b!r}")
        summary[name] = {
            "rows": expected_rows, "max_abs_error": str(max_error),
            "max_error_at": row_location, "differing_numeric_cells": differing_numeric,
            "discrete_differences": 0, "reference_sha256": sha256(original),
            "replay_sha256": sha256(generated), "byte_equal": sha256(original) == sha256(generated),
        }
        print(f"{name}: {expected_rows} rows, maximum difference {max_error}, "
              f"discrete differences 0, byte_equal={summary[name]['byte_equal']}", flush=True)
    minimum = {row["tolerance_s"]: row for row in csv.DictReader(
        (replay / "minimum.csv").read_text(encoding="utf-8").splitlines())}
    require(minimum["0.0"]["fixed_count"] == minimum["0.0"]["any_count"] == "20", "minimum at 0")
    require((minimum["0.2"]["fixed_count"], minimum["0.2"]["any_count"]) == ("9", "10"),
            "minimum at 0.20")
    stops = csv.DictReader((replay / "pilot/stop_summary.csv").read_text().splitlines())
    late = {row["scenario"]: row["queries"] for row in stops
            if row["tolerance"] == "0.1" and row["method"] == "late"}
    require(all(abs(Decimal(late[k])-Decimal(v)) <= TOLERANCE
                for k,v in {"smooth": "281.1", "delay": "302.7"}.items()), "late stop counts")
    return {"passed": True, "files": summary, "late_at_point_one": late, "tolerance": str(TOLERANCE)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.replay)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
