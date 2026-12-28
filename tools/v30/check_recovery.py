"""Compare an independently regenerated replay against the saved V30 evidence."""
import importlib.util
from pathlib import Path
import sys

saved, recovered = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("strict_comparison", Path(__file__).with_name("compare.py"))
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)
summary = comparison.compare(saved, recovered)
assert summary["passed"]
assert len(summary["files"]) == 7
print("recovery matched 7 generated files; byte-equal:",
      sum(x["byte_equal"] for x in summary["files"].values()))
