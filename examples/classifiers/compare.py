# © SleepECG developers
#
# License: BSD (3-clause)

"""Compare results of classifier variants to a baseline.

Usage: `python compare.py BASELINE.json VARIANT.json [VARIANT.json ...]`

Results files are written by `protocol.py`. Variants are compared on the MESA validation
set (use `--split shhs_test` only to report final results). A variant counts as an
improvement if its macro F1 exceeds the baseline by at least `--threshold`. The default
of 0.015 is about twice the standard deviation of the difference between two training
runs of `ws-gru-mesa` that only differ in their random seed, so smaller differences
cannot be distinguished from chance.
"""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description="Compare classifier variants.")
parser.add_argument("baseline", type=Path, help="results file of the baseline")
parser.add_argument("variants", type=Path, nargs="+", help="results files of variants")
parser.add_argument("--split", default="mesa_validation", help="split to compare")
parser.add_argument(
    "--threshold", type=float, default=0.015, help="minimum macro F1 improvement"
)
args = parser.parse_args()


def label(path):
    """Return the experiment folder of `<folder>/results/<name>.json`."""
    path = path.resolve()
    return path.parent.parent.name if path.parent.name == "results" else path.stem


results = [json.loads(path.read_text()) for path in [args.baseline, *args.variants]]
stage_names = list(results[0][args.split]["f1"])
baseline = results[0][args.split]

header = (
    f"{'':30} {'macro F1':>9} {'diff':>7} {'kappa':>6} {'median κ':>8} "
    + " ".join(f"{'F1 ' + s:>8}" for s in stage_names)
    + f" {'best epoch':>10}"
)
print(f"Split: {args.split}\n\n{header}")
for path, r in zip([args.baseline, *args.variants], results):
    m = r[args.split]
    diff = m["macro_f1"] - baseline["macro_f1"]
    epochs = r.get("epochs")
    if epochs:
        best = max(epochs, key=lambda e: e["validation_macro_f1"])
        best_epoch = f"{best['epoch']}/{len(epochs)}"
    else:
        best_epoch = "–"
    if r is results[0]:
        name, verdict = "baseline", ""
    else:
        name = label(path)
        verdict = "  improvement" if diff >= args.threshold else ""
    print(
        f"{name[:30]:30} {m['macro_f1']:9.4f} {diff:+7.4f} {m['kappa']:6.3f} "
        f"{m['kappa_per_night_median']:8.3f} "
        + " ".join(f"{m['f1'][s]:8.3f}" for s in stage_names)
        + f" {best_epoch:>10}{verdict}"
    )
