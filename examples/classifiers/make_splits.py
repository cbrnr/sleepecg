# © SleepECG developers
#
# License: BSD (3-clause)

"""Create the fixed data splits used to train and evaluate the bundled classifiers.

The splits are stored in `splits.json` and only need to be recreated if the records
available on NSRR change. Listing records does not require an NSRR token.

- MESA records are split into training (90%) and validation (10%) sets. MESA contains
  one night per subject, so subjects never appear in both sets.
- The SHHS test set contains all SHHS nights with R-point annotations, i.e. 500
  subjects recorded at both visits (SHHS1 and SHHS2).

Only records with heartbeat (R-point) annotations are included.
"""

import json
from pathlib import Path

import numpy as np

from sleepecg.io import list_nsrr_records
from sleepecg.io.nsrr import _list_nsrr

SEED = 42
MESA_VALIDATION_FRACTION = 0.1


def records_with_rpoints(db_slug, pattern="*"):
    """List record selectors with both event and R-point annotations."""
    prefix = "mesa-sleep-" if db_slug == "mesa" else ""
    rpoint_files = _list_nsrr(
        db_slug,
        "polysomnography/annotations-rpoints",
        f"{prefix}{pattern}-rpoint.csv",
    )
    with_rpoints = {
        Path(path).name.removesuffix("-rpoint.csv").removeprefix(prefix)
        for path, _ in rpoint_files
    }
    return sorted(set(list_nsrr_records(db_slug, pattern)) & with_rpoints)


rng = np.random.default_rng(SEED)

mesa = rng.permutation(records_with_rpoints("mesa"))
n_validation = round(MESA_VALIDATION_FRACTION * len(mesa))
shhs = records_with_rpoints("shhs")

splits = {
    "mesa_train": sorted(mesa[n_validation:].tolist()),
    "mesa_validation": sorted(mesa[:n_validation].tolist()),
    "shhs_test": shhs,
}
with open(Path(__file__).parent / "splits.json", "w") as f:
    json.dump(splits, f, indent=1)
    f.write("\n")

for name, records in splits.items():
    print(f"{name}: {len(records)} records")
