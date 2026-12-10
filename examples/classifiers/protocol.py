# © SleepECG developers
#
# License: BSD (3-clause)

"""Training and evaluation protocol shared by the bundled classifiers.

Classifiers are trained on the MESA training set, evaluated on the MESA validation set
(for model development), and tested on SHHS (for reporting). The splits are fixed in
`splits.json` (see `make_splits.py`).

Subject data and annotations of a split are downloaded from NSRR with parallel
connections; files that were already downloaded are skipped. When NSRR limits the
request rate, downloads wait and try again. Extracted features are
cached in `--cache-dir`, keyed by split and feature extraction parameters, so that only
the first run has to read and process records. Delete the cache after changing the
feature extraction code.

During training, the classifier is evaluated on the MESA validation set after each
epoch, and these metrics are saved with the results. To develop a model change, train
it with `--validation-only` and different `--classifiers-dir` and `--results-dir`, and
compare its results to the baseline with `compare.py`. Training uses few CPU cores
efficiently, so several runs with `--threads 2` (or `3`) can run in parallel.
"""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
from pathlib import Path

import numpy as np
import requests
import torch
from tqdm import tqdm

from sleepecg import (
    evaluate,
    extract_features,
    load_classifier,
    prepare_data,
    print_class_balance,
    read_mesa,
    read_shhs,
    save_classifier,
    set_nsrr_token,
)
from sleepecg.config import get_config_value
from sleepecg.io.nsrr import _download_nsrr_file, _get_nsrr_url, _list_nsrr
from sleepecg.models import GRUClassifier
from sleepecg.utils import _STAGE_NAMES

SPLITS = json.loads((Path(__file__).parent / "splits.json").read_text())

RATE_LIMIT_WAIT = 300  # seconds to wait after a download is rate-limited
RATE_LIMIT_ATTEMPTS = 12


def download_file(url, target, checksum):
    """Download a file from NSRR, waiting out rate limits.

    Downloads already retry for about two minutes when rate-limited, which is not
    always enough for NSRR. Messages only contain the filename, because the URL
    contains the NSRR token.
    """
    for _ in range(RATE_LIMIT_ATTEMPTS):
        try:
            _download_nsrr_file(url, target, checksum)
            return
        except requests.exceptions.RetryError:
            tqdm.write(
                f"Rate-limited while downloading {target.name}, waiting "
                f"{RATE_LIMIT_WAIT // 60} minutes..."
            )
            time.sleep(RATE_LIMIT_WAIT)
    raise RuntimeError(f"Downloading {target.name} failed because of rate limiting.")


def download_split(split, connections):
    """Download subject data and annotations of a split with parallel connections.

    The readers list NSRR folders and verify subject data files for every record they
    read, so this lists each folder only once and downloads files in parallel.
    """
    db_slug = "mesa" if split.startswith("mesa") else "shhs"
    prefix = "mesa-sleep-" if db_slug == "mesa" else ""
    record_ids = {prefix + record_id for record_id in SPLITS[split]}

    subject_data_pattern = (
        "mesa-sleep-dataset-*.csv" if db_slug == "mesa" else "shhs?-dataset-*.csv"
    )
    files = _list_nsrr(db_slug, "datasets", subject_data_pattern, shallow=True)
    for folder, suffix in (
        ("polysomnography/annotations-events-nsrr", "-nsrr.xml"),
        ("polysomnography/annotations-rpoints", "-rpoint.csv"),
    ):
        files += [
            (path, checksum)
            for path, checksum in _list_nsrr(
                db_slug, folder, f"*{suffix}", shallow=db_slug == "mesa"
            )
            if Path(path).name.removesuffix(suffix) in record_ids
        ]

    db_dir = Path(get_config_value("data_dir")).expanduser() / db_slug
    url = _get_nsrr_url(db_slug)
    with ThreadPoolExecutor(connections) as pool:
        futures = [
            pool.submit(download_file, url + path, db_dir / path, checksum)
            for path, checksum in files
        ]
        for future in tqdm(
            as_completed(futures), total=len(futures), desc=f"Downloading {split}"
        ):
            future.result()


def read_split(split):
    """Read all records of a split from local files."""
    reader = read_mesa if split.startswith("mesa") else read_shhs
    for record_id in tqdm(SPLITS[split], desc=f"Reading {split}"):
        yield from reader(record_id, offline=True)


def load_features(split, feature_extraction_params, args):
    """Extract features of a split, or load them from the cache."""
    key = json.dumps([SPLITS[split], feature_extraction_params], sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    cache_file = Path(args.cache_dir) / f"{split}-{digest}.npz"

    if cache_file.exists():
        data = np.load(cache_file)
        splits = np.cumsum(data["lengths"])[:-1]
        return np.split(data["features"], splits), np.split(data["stages"], splits)

    if not args.offline:
        download_split(split, args.connections)
    records = list(read_split(split))
    features, stages, _ = extract_features(
        tqdm(records, desc=f"Extracting features ({split})"),
        **feature_extraction_params,
        n_jobs=-1,
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_file,
        features=np.vstack(features),
        stages=np.concatenate(stages),
        lengths=[len(s) for s in stages],
        record_ids=[record.id for record in records],
    )
    return features, stages


def cohen_kappa(confmat):
    """Compute Cohen's kappa from a confusion matrix."""
    n = confmat.sum()
    p_observed = np.trace(confmat) / n
    p_expected = confmat.sum(0) @ confmat.sum(1) / n**2
    return (p_observed - p_expected) / (1 - p_expected)


def compute_metrics(stages_true, stages_proba, stages_mode):
    """Compute pooled and per-night metrics for defined (annotated) samples."""
    n_classes = len(_STAGE_NAMES[stages_mode])
    stages_pred = stages_proba[..., 1:].argmax(-1) + 1
    defined = stages_true != 0

    def confusion_matrix(true, pred):
        return np.bincount(
            (true - 1) * n_classes + pred - 1, minlength=n_classes**2
        ).reshape(n_classes, n_classes)

    confmat = confusion_matrix(stages_true[defined], stages_pred[defined])
    tp = np.diag(confmat)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = 2 * tp / (confmat.sum(0) + confmat.sum(1))
        kappa_per_night = np.array(
            [
                cohen_kappa(confusion_matrix(true[d], pred[d]))
                for true, pred, d in zip(stages_true, stages_pred, defined)
                if d.any()
            ]
        )

    return {
        "n_nights": len(kappa_per_night),
        "n_samples": int(confmat.sum()),
        "accuracy": tp.sum() / confmat.sum(),
        "kappa": cohen_kappa(confmat),
        "f1": dict(zip(_STAGE_NAMES[stages_mode], f1.tolist())),
        "macro_f1": f1.mean(),
        "kappa_per_night_median": np.nanmedian(kappa_per_night),
        "kappa_per_night_iqr": np.nanpercentile(kappa_per_night, [25, 75]).tolist(),
        "confusion_matrix": confmat.tolist(),
    }


def main(name, stages_mode, feature_extraction_params, epochs, weighted):
    """Train a classifier on MESA and evaluate it on MESA validation and SHHS."""
    parser = argparse.ArgumentParser(description=f"Train and evaluate {name}.")
    parser.add_argument(
        "--offline", action="store_true", help="only use local data (no NSRR token)"
    )
    parser.add_argument(
        "--skip-training", action="store_true", help="evaluate a saved classifier"
    )
    parser.add_argument(
        "--connections", type=int, default=4, help="parallel downloads (default 4)"
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--epochs", type=int, default=epochs, help=f"training epochs (default {epochs})"
    )
    parser.add_argument(
        "--threads", type=int, help="PyTorch threads (fewer allow parallel runs)"
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="skip the SHHS test set (for model development)",
    )
    parser.add_argument("--cache-dir", default="./features", help="feature cache")
    parser.add_argument("--classifiers-dir", default="./classifiers")
    parser.add_argument("--results-dir", default="./results")
    args = parser.parse_args()

    if not args.offline:
        set_nsrr_token(getpass("NSRR token: "))
    if args.threads:
        torch.set_num_threads(args.threads)

    results = {"name": name, "seed": args.seed}
    results_file = Path(args.results_dir) / f"{name}.json"
    if args.skip_training and results_file.exists():
        # keep the training history of the saved classifier
        results = json.loads(results_file.read_text()) | results
    if not args.skip_training:
        print(f"‣  Training {name}...")
        features, stages = load_features("mesa_train", feature_extraction_params, args)
        x, y, sample_weight = prepare_data(features, stages, stages_mode)
        print_class_balance(y, stages_mode)
        features, stages = load_features(
            "mesa_validation", feature_extraction_params, args
        )
        x_val, y_val, _ = prepare_data(features, stages, stages_mode)

        torch.manual_seed(args.seed)
        model = GRUClassifier(x.shape[2], stages_mode)
        # the default optimizer of `fit`, created here to keep its state across epochs
        optimizer = torch.optim.RMSprop(
            model.parameters(), lr=0.001, alpha=0.9, eps=1e-7
        )
        results["epochs"] = []
        for epoch in range(1, args.epochs + 1):
            (loss,) = model.fit(
                x,
                y,
                sample_weight if weighted else None,
                epochs=1,
                optimizer=optimizer,
                verbose=False,
            )
            metrics = compute_metrics(y_val, model.predict(x_val), stages_mode)
            results["epochs"].append(
                {
                    "epoch": epoch,
                    "loss": loss,
                    "validation_macro_f1": metrics["macro_f1"],
                    "validation_kappa": metrics["kappa"],
                }
            )
            print(
                f"Epoch {epoch}/{args.epochs}: loss {loss:.4f}, validation macro F1 "
                f"{metrics['macro_f1']:.4f}, validation kappa {metrics['kappa']:.4f}"
            )
        save_classifier(name, model, feature_extraction_params, args.classifiers_dir)

    clf = load_classifier(name, args.classifiers_dir)
    splits = (
        ["mesa_validation"]
        if args.validation_only
        else ["mesa_validation", "shhs_test"]
    )
    for split in splits:
        print(f"‣  Evaluating {name} on {split}...")
        features, stages = load_features(split, clf.feature_extraction_params, args)
        x, y, _ = prepare_data(features, stages, clf.stages_mode)
        proba = clf.model.predict(x)
        evaluate(y, proba, clf.stages_mode)
        results[split] = compute_metrics(y, proba, clf.stages_mode)
        print(
            f"Macro F1: {results[split]['macro_f1']:.4f}, median kappa per night: "
            f"{results[split]['kappa_per_night_median']:.4f}"
        )

    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"‣  Results saved to {results_file}")
