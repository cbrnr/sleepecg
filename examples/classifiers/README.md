# Bundled classifiers

These scripts train and evaluate the classifiers bundled with SleepECG (`ws-gru-mesa`, `wrn-gru-mesa`, and `wrn-gru-mesa-weighted`). They require an [NSRR](https://sleepdata.org/) account with access to MESA and SHHS, and the optional dependencies for training (`pip install "sleepecg[torch]"`).


## Files

- `ws_gru_mesa.py`, `wrn_gru_mesa.py`, `wrn_gru_mesa_weighted.py`: settings of each classifier (stages, features, epochs, sample weights)
- `protocol.py`: shared training and evaluation protocol
- `splits.json`: fixed data splits, created by `make_splits.py`
- `compare.py`: compares results of classifier variants


## Data splits

Classifiers are trained on 1773 MESA nights, evaluated on 197 other MESA nights during model development (validation set), and tested on 1000 SHHS nights. The splits only need to be recreated with `make_splits.py` if the records available on NSRR change.


## Training a classifier

Run a classifier script from this folder, for example:

```
python ws_gru_mesa.py
```

The first run asks for an NSRR token, downloads the required files, and caches the extracted features in `features/`. Later runs can use `--offline` to skip the token and downloads. The script saves the classifier to `classifiers/` and its results to `results/`. These contain metrics on the validation and test sets, and validation metrics after each training epoch. Run `python ws_gru_mesa.py --help` for all options.


## Developing a model change

1. Make the change, for example in a classifier script or in `sleepecg`.
2. Train the changed classifier in its own folder in `experiments/` (ignored by git), using only the validation set:
    ```
    python ws_gru_mesa.py --offline --validation-only --classifiers-dir experiments/my-change/classifiers --results-dir experiments/my-change/results
    ```
3. Compare it to the baseline:
    ```
    python compare.py results/ws-gru-mesa.json experiments/my-change/results/ws-gru-mesa.json
    ```

A change counts as an improvement if its validation macro F1 is at least 0.015 higher than the baseline's. Two training runs that differ only in their random seed vary by about that much, so smaller differences cannot be distinguished from chance with a single run. Decisions are based on the validation set only. The SHHS test set is used to report the performance of the final classifiers (`compare.py --split shhs_test`).

Training barely benefits from more than a few CPU threads, so several runs can train in parallel with `--threads 2` (or `3`) each. Training on Apple GPUs (MPS) is slower than on the CPU.
