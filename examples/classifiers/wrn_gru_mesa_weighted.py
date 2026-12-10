# © SleepECG developers
#
# License: BSD (3-clause)

"""Train and evaluate the bundled `wrn-gru-mesa-weighted` classifier.

Run `python wrn_gru_mesa_weighted.py --help` for options. See `protocol.py` for the
training and evaluation protocol.
"""

import warnings

from protocol import main

# silence warnings (which might pop up during feature extraction)
warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message="HR analysis window too short"
)

main(
    name="wrn-gru-mesa-weighted",
    stages_mode="wake-rem-nrem",
    feature_extraction_params={
        "lookback": 120,
        "lookforward": 150,
        "feature_selection": [
            "hrv-time",
            "hrv-frequency",
            "recording_start_time",
            "age",
            "gender",
        ],
        "min_rri": 0.3,
        "max_rri": 2,
        "max_nans": 0.5,
    },
    epochs=20,
    weighted=True,
)
