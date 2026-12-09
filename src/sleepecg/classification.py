# © SleepECG developers
#
# License: BSD (3-clause)

"""Functions related to classifier training and evaluation."""

from __future__ import annotations

import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol
from zipfile import ZipFile

import numpy as np
import yaml

from sleepecg.config import get_config_value
from sleepecg.feature_extraction import extract_features
from sleepecg.io.sleep_readers import SleepRecord, SleepStage
from sleepecg.utils import _STAGE_NAMES, _merge_sleep_stages


def _import_keras():
    """Import Keras, defaulting to the PyTorch backend.

    Keras reads `KERAS_BACKEND` (or `~/.keras/keras.json`, which defaults to
    `'tensorflow'`) exactly once, at first import, so the environment variable has to be
    set before that happens.
    """
    import os

    os.environ.setdefault("KERAS_BACKEND", "torch")

    import keras

    if keras.backend.backend() != "torch":
        warnings.warn(
            f"Keras is using the {keras.backend.backend()!r} backend, but SleepECG is "
            "tested with 'torch'. Set the KERAS_BACKEND environment variable to "
            "'torch' before importing keras (or sleepecg) to avoid this.",
            stacklevel=2,
        )

    return keras


def _pad_sequences(
    sequences: list[np.ndarray],
    value: float = 0.0,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    """Pre-pad a list of arrays with `value` to a common length along axis 0."""
    arrays = [np.asarray(seq) for seq in sequences]
    if dtype is None:
        dtype = arrays[0].dtype
    max_len = max(len(array) for array in arrays)
    padded = np.full((len(arrays), max_len, *arrays[0].shape[1:]), value, dtype=dtype)
    for i, array in enumerate(arrays):
        padded[i, max_len - len(array) :] = array
    return padded


def _to_categorical(y: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    """One-hot encode integer labels.

    If `num_classes` is `None`, the number of classes is `y.max() + 1`.
    """
    y = np.asarray(y, dtype=np.int64)
    if num_classes is None:
        num_classes = int(np.max(y)) + 1
    return np.eye(num_classes, dtype="float32")[y]


def _predicted_stages(stages_proba: np.ndarray) -> np.ndarray:
    """Return the most probable defined stage (never `SleepStage.UNDEFINED`)."""
    return stages_proba[..., 1:].argmax(-1) + 1


def prepare_data_keras(
    features: list[np.ndarray],
    stages: list[np.ndarray],
    stages_mode: str,
    mask_value: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask and pad data and calculate sample weights for a Keras model.

    The following steps are performed:

    - Merge sleep stages in `stages` according to `stage_mode`.
    - Set features corresponding to `SleepStage.UNDEFINED` to `mask_value`.
    - Replace `np.nan` and `np.inf` in `features` with `mask_value`.
    - Pad to a common length, where `mask_value` is used for `features` and
      `SleepStage.UNDEFINED` (i.e `0`) is used for stages.
    - One-hot encode stages.
    - Calculate sample weights with class weights taken as `n_samples /
      (n_classes * np.bincount(y))`, where only samples with a defined stage are
      counted. Samples of `SleepStage.UNDEFINED` (and classes without samples) get a
      weight of `0`.

    Parameters
    ----------
    features : list[np.ndarray]
        Each 2D array in this list is a feature matrix of shape `(n_samples,
        n_features)` corresponding to a single record as returned by
        `extract_features()`.
    stages : list[np.ndarray]
        Each 1D array in this list contains the sleep stages of a single record as
        returned by `extract_features()`.
    stages_mode : str
        Identifier of the grouping mode. Can be any of `'wake-sleep'`,
        `'wake-rem-nrem'`, `'wake-rem-light-n3'`, `'wake-rem-n1-n2-n3'`.
    mask_value : int, optional
        Value used to pad features and replace `np.nan` and `np.inf`, by default `-1`.
        Remember to pass the same value to `layers.Masking` in your model.

    Returns
    -------
    features_padded : np.ndarray
        A 3D array of shape `(n_records, max_n_samples, n_features)`, where `n_records`
        is the length of `features`/`stages` and `max_n_samples` is the maximum number
        of rows of all feature matrices in `features`.
    stages_padded_onehot : np.ndarray
        A 3D array of shape `(n_records, max_n_samples, n_classes+1)`, where `n_classes`
        is the number of classes remaining after merging sleep stages (excluding
        `SleepStage.UNDEFINED`).
    sample_weight : np.ndarray
        A 2D array of shape `(n_records, max_n_samples)`.
    """
    n_classes = len(_STAGE_NAMES[stages_mode])
    stages_merged = _merge_sleep_stages(stages, stages_mode)
    stages_padded = _pad_sequences(stages_merged, value=SleepStage.UNDEFINED)
    stages_padded_onehot = _to_categorical(stages_padded, n_classes + 1)

    features_padded = _pad_sequences(features, dtype=float, value=mask_value)
    features_padded[stages_padded == SleepStage.UNDEFINED, :] = mask_value
    features_padded[~np.isfinite(features_padded)] = mask_value

    # samples corresponding to SleepStage.UNDEFINED are ignored, so they get a weight
    # of 0 and their count doesn't influence the other class weights
    stage_counts = np.bincount(stages_padded.ravel(), minlength=n_classes + 1)[1:]
    class_weight = np.zeros(n_classes + 1)
    np.divide(
        stage_counts.sum(),
        n_classes * stage_counts,
        out=class_weight[1:],
        where=stage_counts > 0,
    )
    sample_weight = class_weight[stages_padded]

    return features_padded, stages_padded_onehot, sample_weight


def print_class_balance(stages: np.ndarray, stages_mode: str | None = None) -> None:
    """Print the number of samples and percentages of each class in `stages`.

    Parameters
    ----------
    stages : np.ndarray
        A 2D array of shape `(n_records, n_samples)` containing integer class labels or
        a 3D array of shape `(n_records, n_samples, n_classes)` containing one-hot
        encoded class labels.
    stages_mode : str, optional
        Identifier of the grouping mode. Can be any of `'wake-sleep'`,
        `'wake-rem-nrem'`, `'wake-rem-light-n3'`, `'wake-rem-n1-n2-n3'`. If `None`
        (default), no class labels are printed.
    """
    if stages.ndim == 3:
        stages = stages.argmax(2)

    if stages_mode is not None:
        stage_names = ["UNDEFINED"] + _STAGE_NAMES[stages_mode]
    else:
        stage_names = [str(n) for n in range(6)]

    print("Class balance:")

    unique_stages, counts = np.unique(stages, return_counts=True)
    max_len_counts = len(str(max(counts)))
    max_len_stages = max(len(str(s)) for s in stage_names)
    total_count = counts.sum()
    for stage, count, fraction in zip(unique_stages, counts, counts / total_count):
        print(
            f"    {stage_names[stage]:>{max_len_stages}}: {count:{max_len_counts}} "
            f"({fraction:3.0%})"
        )


def save_classifier(
    name: str,
    model: Any,
    stages_mode: str,
    feature_extraction_params: dict[str, Any],
    mask_value: int | None = None,
    classifiers_dir: str | Path | None = None,
) -> None:
    """Save a trained classifier to disk.

    The `model` itself and a `.yml` file containing classifier metadata are stored as
    `<name>.zip` in `classifiers_dir`. Model serialization is performed as suggested by
    the respective package documentation. Currently only Keras models are supported.

    Parameters
    ----------
    name : str
        An identifier which is used as the filename.
    model : Any
        The classification model, should have `fit()` and `predict()` methods.
    stages_mode : str
        Identifier of the grouping mode. Can be any of `'wake-sleep'`,
        `'wake-rem-nrem'`, `'wake-rem-light-n3'`, or `'wake-rem-n1-n2-n3'`.
    feature_extraction_params : dict[str, typing.Any]
        The parameters passed to `extract_features()`, as a dictionary mapping string
        parameter names to values. Should not include `records` and `n_jobs`.
    mask_value : int, optional
        Only required for Keras models, as passed to `prepare_data_keras()` and
        `keras.layers.Masking`, by default `None`.
    classifiers_dir : str | pathlib.Path, optional
        Directory in which the `.zip` file is stored. If `None` (default), the value is
        taken from the configuration.

    See Also
    --------
    load_classifier : Load classifiers saved with this function.
    """
    if classifiers_dir is None:
        classifiers_dir = get_config_value("classifiers_dir")

    target_file = Path(classifiers_dir).expanduser() / name

    model_type = model.__module__.split(".")[0]
    classifier_info = {
        "model_type": model_type,
        "stages_mode": stages_mode,
        "feature_extraction_params": feature_extraction_params,
    }
    if mask_value is not None:
        classifier_info["mask_value"] = mask_value

    with TemporaryDirectory() as tmpdir:
        with open(f"{tmpdir}/info.yml", "w") as infofile:
            yaml.dump(classifier_info, infofile)

        if model_type == "keras":
            model.save(f"{tmpdir}/classifier.keras")
        else:
            raise ValueError(f"Saving model of type {type(model)} is not supported")

        shutil.make_archive(str(target_file), "zip", tmpdir)


class _Model(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass
class SleepClassifier:
    """Store a sleep classifier model and metadata.

    Attributes
    ----------
    model : _Model
        The classification model, should have `fit` and `predict` methods.
    stages_mode : str
        Identifier of the grouping mode. Can be any of `'wake-sleep'`,
        `'wake-rem-nrem'`, `'wake-rem-light-n3'`, or `'wake-rem-n1-n2-n3'`.
    feature_extraction_params : dict[str, typing.Any]
        The parameters passed to `extract_features()`, as a dictionary mapping string
        parameter names to values. Does not include `records` and `n_jobs`.
    model_type : str
        A string identifying the model type, e.g. `'keras'` or `'sklearn'`. This is used
        by `stage()` to determine how to perform sleep stage predictions.
    mask_value : int, optional
        Only required for models of type `'keras'`, as passed to `prepare_data_keras()`
        and `keras.layers.Masking`, by default `None`.
    source_file : pathlib.Path, optional
        The file from which the classifier was loaded using `load_classifier()`, by
        default `None`.
    """

    model: _Model
    stages_mode: str
    feature_extraction_params: dict[str, Any]
    model_type: str
    mask_value: int | None = None
    source_file: Path | None = None

    def __repr__(self) -> str:
        if self.source_file is not None:
            return (
                f"<SleepClassifier | {self.stages_mode}, {self.model_type}, "
                f"{self.source_file.name}>"
            )
        return f"<SleepClassifier | {self.stages_mode}, {self.model_type}>"

    def __str__(self) -> str:
        features = ", ".join(self.feature_extraction_params["feature_selection"])
        return (
            f"SleepClassifier for {self.stages_mode.upper()}\n"
            f"    features: {features}\n"
            f"    model type: {self.model_type}\n"
            f"    source file: {self.source_file}\n"
        )


def load_classifier(
    name: str,
    classifiers_dir: str | Path | None = None,
    silence_tf_messages: bool = True,
) -> SleepClassifier:
    """Load a `SleepClassifier` from disk.

    This functions reads `.zip` files saved by `save_classifier()`. Pass `'SleepECG'` as
    the second argument to load a classifier bundled with SleepECG.

    Parameters
    ----------
    name : str
        The identifier of the classifier to load.
    classifiers_dir : str | pathlib.Path, optional
        Directory in which to look for `<name>.zip`. If `None` (default), the value is
        taken from the configuration. If `'SleepECG'`, load classifiers from
        `site-packages/sleepecg/classifiers`.
    silence_tf_messages : bool, optional
        Whether or not to silence TensorFlow's log messages when loading a model. Only
        relevant if Keras is running on the TensorFlow backend; has no effect on the
        default PyTorch backend. By default `True`.

    Returns
    -------
    SleepClassifier
        Contains the model and metadata required for feature extraction and
        preprocessing. Can be passed to `stage()`.

    See Also
    --------
    list_classifiers : Show information about available classifiers.
    """
    if classifiers_dir == "SleepECG":
        classifiers_dir = Path(__file__).parent / "classifiers"
    elif classifiers_dir is None:
        classifiers_dir = get_config_value("classifiers_dir")

    source_file = Path(classifiers_dir).expanduser() / f"{name}.zip"

    with TemporaryDirectory() as tmpdir:
        shutil.unpack_archive(source_file, tmpdir)

        with open(f"{tmpdir}/info.yml") as infofile:
            classifier_info = yaml.safe_load(infofile)

        if classifier_info["model_type"] == "keras":
            import os

            log_level_orig = os.environ.get("TF_CPP_MIN_LOG_LEVEL")
            if silence_tf_messages:
                # harmless when Keras isn't running on the TensorFlow backend
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

            try:
                keras = _import_keras()
                classifier = keras.models.load_model(f"{tmpdir}/classifier.keras")
            finally:
                if log_level_orig is None:
                    os.environ.pop("TF_CPP_MIN_LOG_LEVEL", None)
                else:
                    os.environ["TF_CPP_MIN_LOG_LEVEL"] = log_level_orig

        else:
            raise ValueError(
                f"Loading model of type {classifier_info['model_type']} is not "
                "supported"
            )

    return SleepClassifier(
        model=classifier,
        source_file=source_file,
        **classifier_info,
    )


def list_classifiers(classifiers_dir: str | Path | None = None) -> None:
    """List available classifiers.

    Parameters
    ----------
    classifiers_dir : str | pathlib.Path, optional
        Directory in which to look for classifiers. If `None` (default), the value is
        taken from the configuration. If `'SleepECG'`,
        `site-packages/sleepecg/classifiers` is used.

    See Also
    --------
    load_classifier : Load classifiers.
    """
    if classifiers_dir == "SleepECG":
        classifiers_dir = Path(__file__).parent / "classifiers"
        print("Classifiers in SleepECG:")
    elif classifiers_dir is None:
        classifiers_dir = get_config_value("classifiers_dir")
        print(f"Classifiers in {classifiers_dir}:")
    else:
        print(f"Classifiers in {classifiers_dir}:")

    classifiers_dir = Path(classifiers_dir).expanduser()

    for classifier_filepath in classifiers_dir.glob("*.zip"):
        with (
            ZipFile(classifier_filepath, "r") as zip_file,
            zip_file.open("info.yml") as infofile,
        ):
            classifier_info = yaml.safe_load(infofile)
            features = ", ".join(
                classifier_info["feature_extraction_params"]["feature_selection"]
            )
            print(
                f"  {classifier_filepath.stem}\n"
                f"      stages_mode: {classifier_info['stages_mode'].upper()}\n"
                f"      model type: {classifier_info['model_type']}\n"
                f"      features: {features}\n"
            )


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, N: int) -> np.ndarray:
    """Compute confusion matrix.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth (correct) target values.
    y_pred : np.ndarray
        Estimated targets as returned by a classifier.
    N : int
        Number of unique classes.

    Returns
    -------
    np.ndarray
        Confusion matrix whose i-th row and j-th column entry indicates the number of
        samples with true label being i-th class and predicted label being j-th class.
    """
    return np.bincount(N * y_true + y_pred, minlength=N * N).reshape(N, N)


def _cohen_kappa(confmat: np.ndarray) -> float:
    """Compute Cohen's kappa (which measures inter-annotator agreement).

    Implementation modified from `sklearn.metrics.cohen_kappa_score`.

    Parameters
    ----------
    confmat : np.ndarray
        A confusion matrix, as returned by `confusion_matrix()`.

    Returns
    -------
    float
        The kappa statistic, which is a number between -1 and 1. The maximum value means
        complete agreement; zero or lower means chance agreement.
    """
    n_classes = confmat.shape[0]
    sum0 = np.sum(confmat, axis=0)
    sum1 = np.sum(confmat, axis=1)
    expected = np.outer(sum0, sum1) / np.sum(sum0)
    w_mat = 1 - np.eye(n_classes, dtype=int)
    k: float = np.sum(w_mat * confmat) / np.sum(w_mat * expected)
    return 1 - k


def evaluate(
    stages_true: np.ndarray,
    stages_pred: np.ndarray,
    stages_mode: str,
    show_undefined: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Evaluate the performance of a sleep stage classifier.

    Prints overall accuracy, Cohen's kappa, confusion matrix, per-class precision,
    recall, and F1 score.

    Parameters
    ----------
    stages_true : np.ndarray
        The annotated (ground truth) sleep stages as a 2D array of shape
        `(n_records, n_samples)` containing integer class labels, or a 3D array of shape
        `(n_records, n_samples, n_classes)` containing one-hot encoded class labels.
    stages_pred : np.ndarray
        The predicted sleep stages as a 2D array of shape `(n_records, n_samples)`
        containing integer class labels, or a 3D array of shape
        `(n_records, n_samples, n_classes)` containing one-hot encoded class labels or
        class probabilities. For a 3D array, the most probable stage other than
        `SleepStage.UNDEFINED` is used.
    stages_mode : str
        Identifier of the grouping mode. Can be any of `'wake-sleep'`,
        `'wake-rem-nrem'`, `'wake-rem-light-n3'`, `'wake-rem-n1-n2-n3'`.
    show_undefined : bool, optional
        If `True`, include `SleepStage.UNDEFINED` (i.e `0`) in the confusion matrix
        output. This can be helpful during debugging. By default `False`.

    Returns
    -------
    conf_mat : np.ndarray
        Confusion matrix.
    stage_names : list[str]
        Sleep stage names.

    Notes
    -----
    Samples whose annotated stage is `SleepStage.UNDEFINED` are ignored. Samples with a
    defined annotated stage but predicted as `SleepStage.UNDEFINED` count as errors in
    accuracy, Cohen's kappa, and recall. Metrics of classes without samples are `nan`.
    """
    stage_names = _STAGE_NAMES[stages_mode]

    if stages_true.ndim == 3:
        stages_true = stages_true.argmax(2)
    if stages_pred.ndim == 3:
        stages_pred = _predicted_stages(stages_pred)

    confmat_full = _confusion_matrix(
        stages_true.ravel(),
        stages_pred.ravel(),
        len(stage_names) + 1,
    )
    # samples without a defined true stage are ignored, but predicting UNDEFINED for a
    # sample with a defined stage counts as an error
    confmat_defined = confmat_full.copy()
    confmat_defined[0] = 0
    confmat = confmat_full[1:, 1:]
    n_pred_undefined = confmat_defined[:, 0].sum()

    print(f"Confusion matrix ({stages_mode.upper()}):")
    if show_undefined:
        print(confmat_full)
    else:
        print(confmat)
    if n_pred_undefined > 0:
        print(f"Samples predicted as UNDEFINED: {n_pred_undefined}")

    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = _cohen_kappa(confmat_defined)
        tp = np.diag(confmat)
        support = confmat_defined.sum(1)[1:]
        n_predicted = confmat.sum(0)
        acc = tp.sum() / support.sum()
        precision = tp / n_predicted
        recall = tp / support
        f1 = 2 * tp / (support + n_predicted)

    print(f"Accuracy: {acc:.4f}")
    print(f"Cohen's kappa: {kappa:.4f}")
    print("       precision    recall  f1-score    support")
    for i, stage_name in enumerate(stage_names):
        print(
            f"{stage_name:>5}{precision[i]:11.2f}{recall[i]:10.2f}{f1[i]:10.2f}"
            f"{support[i]:11}"
        )
    print(f"{support.sum():47}")

    return confmat_full, stage_names


def stage(
    clf: SleepClassifier,
    record: SleepRecord,
    return_mode: str = "int",
) -> np.ndarray:
    """Predict sleep stages for a single record.

    Feature extraction and preprocessing are performed according to the information
    stored in `clf`.

    Parameters
    ----------
    clf : SleepClassifier
        A classifier object as loaded with `load_classifier()`.
    record : SleepRecord
        A single record (i.e. night).
    return_mode : str, optional
        If `'int'`, return the predicted sleep stages as a 1D array of integers. If
        `'prob'`, return a 2D array of probabilities. If `'str'`, return a 1D array of
        strings. Predicted stages (`'int'` and `'str'`) are never
        `SleepStage.UNDEFINED`.

    Returns
    -------
    np.ndarray
        Array of sleep stages. Depending on `return_mode`, this takes different forms.

    Warnings
    --------
    Note that the returned labels depend on `clf.stages_mode`, so they do not
    necessarily follow the stage-to-integer mapping defined in `SleepStage`. See
    [classification](../classification.md) for details.
    """
    return_modes = {"int", "prob", "str"}
    if return_mode not in return_modes:
        raise ValueError(
            f"Invalid return_mode: {return_mode!r}. Possible options: {return_modes}"
        )

    stage_names = ["UNDEFINED"] + _STAGE_NAMES[clf.stages_mode]

    features = extract_features(records=[record], **clf.feature_extraction_params)[0][0]
    if clf.model_type == "keras":
        features[~np.isfinite(features)] = clf.mask_value
        stages_pred_proba: np.ndarray = clf.model.predict(features[np.newaxis, ...])[0]
        stages_pred = _predicted_stages(stages_pred_proba)
    else:
        raise ValueError(f"Staging with model of type {type(clf)} is not supported")

    if return_mode == "prob":
        return stages_pred_proba
    elif return_mode == "str":
        return np.array([stage_names[s] for s in stages_pred])
    return stages_pred
