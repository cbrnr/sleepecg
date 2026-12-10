# © SleepECG developers
#
# License: BSD (3-clause)

"""Train and evaluate the bundled `ws-gru-mesa` classifier.

Run `python ws_gru_mesa.py --help` for options. See `protocol.py` for the training
and evaluation protocol.
"""

import warnings

from protocol import main

# silence warnings (which might pop up during feature extraction)
warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message="HR analysis window too short"
)

main(
    name="ws-gru-mesa",
    stages_mode="wake-sleep",
    feature_extraction_params={
        "lookback": 240,
        "lookforward": 270,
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
    epochs=15,
    weighted=True,
)
