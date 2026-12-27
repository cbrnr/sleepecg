## [UNRELEASED] - YYYY-MM-DD
### Fixed
- Include the complete test suite in the source distribution ([#407](https://github.com/cbrnr/sleepecg/pull/407) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `extract_features` shifting sleep stages and returning them as floats when `sleep_stage_duration` differs from the duration in the record ([#408](https://github.com/cbrnr/sleepecg/pull/408) by [Ranjan Sharma](https://github.com/Konseptt))
- Fix `read_mesa` skipping records with actigraphy that starts on an earlier day than the PSG or with a PSG that ends between midnight and 1 a.m. ([#409](https://github.com/cbrnr/sleepecg/pull/409) by [Ranjan Sharma](https://github.com/Konseptt))
- Fix `read_mesa` shifting activity counts by two epochs relative to the sleep stages; use `activity_source="actigraphy"` to regenerate cached activity counts ([#410](https://github.com/cbrnr/sleepecg/pull/410) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `read_mesa` skipping records with zero-padded times in the actigraphy file ([#410](https://github.com/cbrnr/sleepecg/pull/410) by [Clemens Brunner](https://github.com/cbrnr))
- Fix misaligned activity counts in `read_mesa` for records where the clocks of the actigraphy device and the PSG differ ([#411](https://github.com/cbrnr/sleepecg/pull/411) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `plot_hypnogram` leaving out predicted stages where `UNDEFINED` is the most probable class ([#412](https://github.com/cbrnr/sleepecg/pull/412) by [Ranjan Sharma](https://github.com/Konseptt))
- Fix `rri_similarity` raising a `ValueError` for some heartbeat positions when `fs_resample` is not a power of two ([#413](https://github.com/cbrnr/sleepecg/pull/413) by [Huihao Jing](https://github.com/Egbertjing))
- Fix `extract_features` discarding frequency domain features for windows with exactly the allowed fraction of missing samples ([#414](https://github.com/cbrnr/sleepecg/pull/414) by [Aidan Meier](https://github.com/ajmeier2))
- Fix `detect_heartbeats` missing peaks above both detection thresholds after an unsuccessful searchback ([#415](https://github.com/cbrnr/sleepecg/pull/415) by [Aidan Meier](https://github.com/ajmeier2))
- Fix the PhysioNet readers downloading metadata and trying to read unavailable records with `offline=True` ([#416](https://github.com/cbrnr/sleepecg/pull/416) by [Aidan Meier](https://github.com/ajmeier2))
- Fix `detect_heartbeats` getting stuck if searchback finds a T wave after the first heartbeat ([#417](https://github.com/cbrnr/sleepecg/pull/417) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `plot_hypnogram` requiring `sleep_stage_duration` for records without annotated sleep stages ([#418](https://github.com/cbrnr/sleepecg/pull/418) by [Aidan Meier](https://github.com/ajmeier2))

## [1.0.0] - 2026-12-11
### Added
- List record IDs that can be passed directly to the PhysioNet and NSRR readers without downloading recordings ([#360](https://github.com/cbrnr/sleepecg/pull/360) by [Daria Agafonova](https://github.com/viranovskaya))
- Add support for Python 3.15 ([#385](https://github.com/cbrnr/sleepecg/pull/385) by [Clemens Brunner](https://github.com/cbrnr))

### Changed
- Add urllib3 >= 2.0.0 as a dependency ([#399](https://github.com/cbrnr/sleepecg/pull/399) by [Clemens Brunner](https://github.com/cbrnr))
- Raise minimum version of wfdb to 6.0.0 and use its new `read_record` and `read_annotations` API ([#367](https://github.com/cbrnr/sleepecg/pull/367) by [Clemens Brunner](https://github.com/cbrnr))
- `rri_similarity` requires the keyword argument `fs` and returns the RMSE in seconds ([#366](https://github.com/cbrnr/sleepecg/pull/366) by [Clemens Brunner](https://github.com/cbrnr))
- `detect_heartbeats` raises a `ValueError` for sampling frequencies of 60 Hz or lower and for non-finite ECG values ([#368](https://github.com/cbrnr/sleepecg/pull/368) by [Clemens Brunner](https://github.com/cbrnr))
- `extract_features` raises a `ValueError` for unsorted heartbeat times ([#372](https://github.com/cbrnr/sleepecg/pull/372) by [Clemens Brunner](https://github.com/cbrnr))
- Speed up splitting heartbeats into windows for time domain features ([#379](https://github.com/cbrnr/sleepecg/pull/379) by [Clemens Brunner](https://github.com/cbrnr))
- Replace Keras with PyTorch; classifiers are now `GRUClassifier` models, and classifiers saved with Keras can no longer be loaded ([#384](https://github.com/cbrnr/sleepecg/pull/384) by [Clemens Brunner](https://github.com/cbrnr))
- The `recording_start_time` feature is now given in hours since noon instead of seconds since midnight ([#390](https://github.com/cbrnr/sleepecg/pull/390) by [Clemens Brunner](https://github.com/cbrnr))
- `GRUClassifier` standardizes features with statistics of the training data and replaces missing values with the training mean instead of `-1` ([#391](https://github.com/cbrnr/sleepecg/pull/391) by [Clemens Brunner](https://github.com/cbrnr))
- Remove the `mask_value` parameter of `prepare_data` and `GRUClassifier`; padding and `UNDEFINED` samples are now marked with `np.nan` ([#391](https://github.com/cbrnr/sleepecg/pull/391) by [Clemens Brunner](https://github.com/cbrnr))
- The `activity_counts` feature is now log-transformed with `log1p`, and negative activity counts raise a `ValueError` ([#391](https://github.com/cbrnr/sleepecg/pull/391) by [Clemens Brunner](https://github.com/cbrnr))
- Rename `prepare_data_keras` to `prepare_data`, which returns integer instead of one-hot encoded stages ([#384](https://github.com/cbrnr/sleepecg/pull/384) by [Clemens Brunner](https://github.com/cbrnr))
- `save_classifier` takes the stages mode and mask value from the model, and `load_classifier` no longer has a `silence_tf_messages` parameter ([#384](https://github.com/cbrnr/sleepecg/pull/384) by [Clemens Brunner](https://github.com/cbrnr))
- `GRUClassifier.fit` trains with AdamW and a cosine learning rate schedule, returns the history of each epoch, and accepts an `on_epoch_end` function instead of an optimizer ([#400](https://github.com/cbrnr/sleepecg/pull/400) by [Clemens Brunner](https://github.com/cbrnr))
- `edfio`, `joblib`, and `matplotlib` are now core dependencies; the `numba`, `wfdb`, and `torch` extras install the remaining optional dependencies, and the `full` and `cibw` extras are removed ([#401](https://github.com/cbrnr/sleepecg/pull/401) by [Clemens Brunner](https://github.com/cbrnr))
- `load_classifier` predicts with NumPy, so the bundled classifiers no longer require PyTorch; classifiers are saved with NumPy weights ([#401](https://github.com/cbrnr/sleepecg/pull/401) by [Clemens Brunner](https://github.com/cbrnr))
- Retrain the bundled classifiers with the current features on fixed MESA training, MESA validation, and SHHS test splits ([#397](https://github.com/cbrnr/sleepecg/pull/397) by [Clemens Brunner](https://github.com/cbrnr))
- `GRUClassifier` uses 32 instead of 8 GRU units by default, and the bundled classifiers are retrained with 32 GRU units, a lookback of 120 s, and a lookforward of 150 s ([#403](https://github.com/cbrnr/sleepecg/pull/403) by [Clemens Brunner](https://github.com/cbrnr))

### Fixed
- Fix `pNN50` and `pNN20` being too low when windows contain different numbers of RR intervals ([#347](https://github.com/cbrnr/sleepecg/issues/347) by [Clemens Brunner](https://github.com/cbrnr))
- Compute `cvSD` as `RMSSD` divided by `meanNN` because the previous definition was numerically unstable ([#347](https://github.com/cbrnr/sleepecg/issues/347) by [Clemens Brunner](https://github.com/cbrnr))
- Expand leading `~` in dataset, classifier, and ECG export paths ([#361](https://github.com/cbrnr/sleepecg/issues/361) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `read_shhs` raising an `UnboundLocalError` with `heartbeats_source="cached"` because it did not load the cached heartbeats ([#362](https://github.com/cbrnr/sleepecg/pull/362) by [Chen-Yang Su](https://github.com/chenyangsu))
- Fix `plot_hypnogram` crashing for records without sleep stages and `plot_ecg` crashing for some signal lengths ([#364](https://github.com/cbrnr/sleepecg/pull/364) by [Clemens Brunner](https://github.com/cbrnr))
- Count ventricular beats and other PhysioNet beat types, but not artifacts, as heartbeats in `read_mitdb` and `read_ltdb` ([#365](https://github.com/cbrnr/sleepecg/pull/365) by [Clemens Brunner](https://github.com/cbrnr))
- Match detections and annotations one-to-one in `compare_heartbeats` ([#366](https://github.com/cbrnr/sleepecg/pull/366) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `rri_similarity` resampling in samples instead of seconds ([#366](https://github.com/cbrnr/sleepecg/pull/366) by [Clemens Brunner](https://github.com/cbrnr))
- Fix out-of-bounds reads in the C backend of `detect_heartbeats` for signals shorter than two seconds ([#368](https://github.com/cbrnr/sleepecg/pull/368) by [Clemens Brunner](https://github.com/cbrnr))
- Fix how `detect_heartbeats` updates its signal peak estimates after a searchback and for rejected T waves ([#369](https://github.com/cbrnr/sleepecg/pull/369) by [Clemens Brunner](https://github.com/cbrnr))
- Count samples predicted as `UNDEFINED` as errors in `evaluate`, and never predict `UNDEFINED` in `stage` ([#370](https://github.com/cbrnr/sleepecg/pull/370) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `evaluate` warning for classes without samples ([#370](https://github.com/cbrnr/sleepecg/pull/370) by [Clemens Brunner](https://github.com/cbrnr))
- Fix class weights and one-hot encoding in `prepare_data_keras` for `UNDEFINED` samples and missing classes ([#370](https://github.com/cbrnr/sleepecg/pull/370) by [Clemens Brunner](https://github.com/cbrnr))
- Sort heartbeat times read from SHHS R-point annotations in `read_shhs` ([#372](https://github.com/cbrnr/sleepecg/pull/372) by [Clemens Brunner](https://github.com/cbrnr))
- Skip records without an EDF file instead of aborting in `read_mesa` and `read_shhs` with `heartbeats_source="ecg"` ([#373](https://github.com/cbrnr/sleepecg/pull/373) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `read_mesa` and `read_shhs` failing for records missing from the subject data file ([#373](https://github.com/cbrnr/sleepecg/pull/373) by [Clemens Brunner](https://github.com/cbrnr))
- Only list EDF and R-point files on NSRR when `read_mesa` and `read_shhs` need them ([#373](https://github.com/cbrnr/sleepecg/pull/373) by [Clemens Brunner](https://github.com/cbrnr))
- Stream downloads to a temporary file so that interrupted or corrupt downloads leave no partial files ([#374](https://github.com/cbrnr/sleepecg/pull/374) by [Clemens Brunner](https://github.com/cbrnr))
- Create the classifiers directory in `save_classifier` if it doesn't exist ([#396](https://github.com/cbrnr/sleepecg/pull/396) by [Clemens Brunner](https://github.com/cbrnr))
- Retry downloads for about two minutes when rate-limited ([#394](https://github.com/cbrnr/sleepecg/pull/394) by [Clemens Brunner](https://github.com/cbrnr))
- Store the detector version with cached heartbeats and warn when reading heartbeats cached by an older version ([#375](https://github.com/cbrnr/sleepecg/pull/375) by [Clemens Brunner](https://github.com/cbrnr))
- Place NSRR sleep stages at their start times and treat unknown stages as `UNDEFINED` in `read_mesa` and `read_shhs` ([#376](https://github.com/cbrnr/sleepecg/pull/376) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `read_slpdb` crashing for records with empty or no sleep stage annotations ([#377](https://github.com/cbrnr/sleepecg/pull/377) by [Clemens Brunner](https://github.com/cbrnr))
- Fix frequency domain features being misaligned with sleep stages for some values of `fs_rri_resample`, and crashing when no window is free of missing values ([#378](https://github.com/cbrnr/sleepecg/pull/378) by [Clemens Brunner](https://github.com/cbrnr))
- Fix bundled classifiers failing to load with Keras 3.16 ([#384](https://github.com/cbrnr/sleepecg/pull/384) by [Clemens Brunner](https://github.com/cbrnr))
- Use a Hann window for all frequency domain features and interpolate gaps instead of joining valid parts ([#389](https://github.com/cbrnr/sleepecg/pull/389) by [Clemens Brunner](https://github.com/cbrnr))
- Fix VLF, LF, HF, and total power being too low, and VLF always being 0 for 30 s windows ([#389](https://github.com/cbrnr/sleepecg/pull/389) by [Clemens Brunner](https://github.com/cbrnr))

## [0.6.0] - 2026-10-07
### Added
- Add a reader for the CAP Sleep Database ([#35](https://github.com/cbrnr/sleepecg/issues/35) by [Daria Agafonova](https://github.com/viranovskaya))
- Add support for activity counts feature ([#262](https://github.com/cbrnr/sleepecg/pull/262) by [Simon Pusterhofer](https://github.com/simon-p-2000))
- Add Python 3.14 support ([#346](https://github.com/cbrnr/sleepecg/pull/346) by [Clemens Brunner](https://github.com/cbrnr))

### Changed
- Replace TensorFlow with standalone Keras 3 running on the PyTorch backend ([#338](https://github.com/cbrnr/sleepecg/pull/338) by [Clemens Brunner](https://github.com/cbrnr))
- Raise minimum versions of NumPy (2.3.2), SciPy (1.16.1), PyYAML (6.0.3), tqdm (4.67.0), Numba (0.63.0), Matplotlib (3.10.5), wfdb (4.3.1), and PyTorch (2.12.0) to ensure compatibility with Python 3.11 through 3.14 ([#346](https://github.com/cbrnr/sleepecg/pull/346) by [Clemens Brunner](https://github.com/cbrnr))

### Removed
- Remove support for macOS on Intel architecture (x86_64) ([#301](https://github.com/cbrnr/sleepecg/pull/301) by [Clemens Brunner](https://github.com/cbrnr))
- Remove Python 3.10 support ([#338](https://github.com/cbrnr/sleepecg/pull/338) by [Clemens Brunner](https://github.com/cbrnr))

### Fixed
- Fix `read_gudb` raising an `AttributeError` because it called `.to_numpy()` on NumPy arrays ([#346](https://github.com/cbrnr/sleepecg/pull/346) by [Clemens Brunner](https://github.com/cbrnr))
- Avoid repeated searchback scans when heartbeat detection encounters long unusable ECG intervals ([#319](https://github.com/cbrnr/sleepecg/pull/319) by [Daria Agafonova](https://github.com/viranovskaya))

## [0.5.9] - 2025-02-01
### Added
- Add support to store NSRR token in environment variable or user config ([#243](https://github.com/cbrnr/sleepecg/pull/243) by [Simon Pusterhofer](https://github.com/simon-p-2000))
- Add support for downloading and storing activity counts for the MESA dataset ([#249](https://github.com/cbrnr/sleepecg/pull/249) by [Simon Pusterhofer](https://github.com/simon-p-2000))
- Add Python 3.13+ support by transforming wheel builds using ABI3 mode ([#251](https://github.com/cbrnr/sleepecg/pull/251) by [Eric Larson](https://github.com/larsoner))

### Changed
- Split `get_config` function into `get_config` and `get_config_value` to get the entire configuration (as a dictionary) or an individual configuration key, respectively ([#229](https://github.com/cbrnr/sleepecg/pull/225) by [Clemens Brunner](https://github.com/cbrnr))

### Removed
- Remove Python 3.9 support ([#241](https://github.com/cbrnr/sleepecg/pull/241) by [Clemens Brunner](https://github.com/cbrnr))

### Fixed
- Fix `plot_ecg` for newer versions of Matplotlib ([#225](https://github.com/cbrnr/sleepecg/pull/225) by [Clemens Brunner](https://github.com/cbrnr))

## [0.5.8] - 2024-05-21
### Changed
- Switch to Keras 3 classifiers ([#217](https://github.com/cbrnr/sleepecg/pull/217) by [Clemens Brunner](https://github.com/cbrnr))

## [0.5.7] - 2024-02-08
### Added
- Add support for Python 3.12 ([#207](https://github.com/cbrnr/sleepecg/pull/207) by [Clemens Brunner](https://github.com/cbrnr))

## [0.5.6] - 2023-12-22
### Changed
- Use [edfio](https://github.com/the-siesta-group/edfio) for reading and writing EDF files ([#195](https://github.com/cbrnr/sleepecg/pull/195) by [Florian Hofer](https://github.com/hofaflo))

## [0.5.5] - 2023-06-01
### Changed
- Use absolute imports internally ([#170](https://github.com/cbrnr/sleepecg/pull/170) by [Clemens Brunner](https://github.com/cbrnr))
- Move usage examples to documentation website ([#190](https://github.com/cbrnr/sleepecg/pull/190) by [Clemens Brunner](https://github.com/cbrnr))

## [0.5.4] - 2023-04-13
### Changed
- Remove dependency on pandas for `read_gudb` ([#134](https://github.com/cbrnr/sleepecg/pull/134) by [Florian Hofer](https://github.com/hofaflo))
- Update SHHS encoding and missing data handling for `read_shhs` ([#139](https://github.com/cbrnr/sleepecg/pull/139) by [Andrew Gilbert](https://github.com/adgilbert))
- Ignore expected warnings during feature extraction ([#142](https://github.com/cbrnr/sleepecg/pull/142) by [Florian Hofer](https://github.com/hofaflo))

## [0.5.3] - 2022-12-05
### Added
- Do not redownload GUDB data sets if they are already stored locally ([#112](https://github.com/cbrnr/sleepecg/pull/112) by [Clemens Brunner](https://github.com/cbrnr))
- Add `sleepecg.plot_ecg` and `sleepecg.ECGRecord.plot` functions for plotting ECG with beat annotations ([#116](https://github.com/cbrnr/sleepecg/pull/116) by [Clemens Brunner](https://github.com/cbrnr))

### Changed
- The detector benchmark example now requires only those packages that are actually used in the benchmark ([#114](https://github.com/cbrnr/sleepecg/pull/114) by [Clemens Brunner](https://github.com/cbrnr))
- The Pan-Tompkins detector detects flat data at the beginning of a recording to avoid messing up its thresholds ([#87](https://github.com/cbrnr/sleepecg/pull/87) by [Raphael Vallat](https://github.com/raphaelvallat))
- Switch documentation from Sphinx to MkDocs ([#119](https://github.com/cbrnr/sleepecg/pull/119) by [Clemens Brunner](https://github.com/cbrnr))
- Remove unnecessary detection of first zero-crossing in Pan-Tompkins detector ([#120](https://github.com/cbrnr/sleepecg/pull/120) by [Clemens Brunner](https://github.com/cbrnr))
- Move `data_dir` parameter in `download_physionet` to last position ([#129](https://github.com/cbrnr/sleepecg/pull/129) by [Clemens Brunner](https://github.com/cbrnr))

### Fixed
- Fix bug where setting user config values lets `get_config` retrieve the wrong key ([#123](https://github.com/cbrnr/sleepecg/pull/123) by [Florian Hofer](https://github.com/hofaflo))

## [0.5.2] - 2022-08-02
### Fixed
- Include classifiers and tests ([#104](https://github.com/cbrnr/sleepecg/pull/104) by [Clemens Brunner](https://github.com/cbrnr))

## [0.5.1] - 2022-07-21
### Added
- Add more tests and documentation for the Pan-Tompkins detector ([#89](https://github.com/cbrnr/sleepecg/pull/89) by [Raphael Vallat](https://github.com/raphaelvallat))

### Changed
- The `preprocess_rri` function no longer operates in-place and instead returns a copy of the input array ([#91](https://github.com/cbrnr/sleepecg/pull/91) by [Raphael Vallat](https://github.com/raphaelvallat))

## [0.5.0] - 2022-03-22
### Added
- Add metadata feature extraction ([#70](https://github.com/cbrnr/sleepecg/pull/70) by [Florian Hofer](https://github.com/hofaflo))
- Add ability to read annotated heartbeats and subject data from SHHS ([#72](https://github.com/cbrnr/sleepecg/pull/72) by [Florian Hofer](https://github.com/hofaflo))
- Add function `export_ecg_record` to export ECG records to text files ([#71](https://github.com/cbrnr/sleepecg/pull/71) by [Clemens Brunner](https://github.com/cbrnr))
- Add support for Python 3.10 ([#75](https://github.com/cbrnr/sleepecg/pull/75) by [Florian Hofer](https://github.com/hofaflo))
- Add functions for classification ([#78](https://github.com/cbrnr/sleepecg/pull/78) by [Florian Hofer](https://github.com/hofaflo))
- Add a WAKE-SLEEP classifier trained on MESA ([#78](https://github.com/cbrnr/sleepecg/pull/78) by [Florian Hofer](https://github.com/hofaflo))
- Add two WAKE-REM-NREM classifiers trained on MESA ([#84](https://github.com/cbrnr/sleepecg/pull/84) by [Florian Hofer](https://github.com/hofaflo))

## [0.4.1] - 2022-01-14
### Fixed
- Fix `reader_dispatch` in `examples/benchmark/utils.py` not yielding anything  ([#68](https://github.com/cbrnr/sleepecg/pull/68) by [Florian Hofer](https://github.com/hofaflo))

## [0.4.0] - 2022-01-11
### Added
- Configuration via a YAML file ([#39](https://github.com/cbrnr/sleepecg/pull/39) by [Florian Hofer](https://github.com/hofaflo))
- Add function for reading data from the [MESA](https://sleepdata.org/datasets/mesa) datasets ([#28](https://github.com/cbrnr/sleepecg/pull/28) by [Florian Hofer](https://github.com/hofaflo))
- Add heart rate variability (HRV) feature extraction ([#36](https://github.com/cbrnr/sleepecg/pull/36) by [Florian Hofer](https://github.com/hofaflo))
- Add reader function for [SLPDB](https://physionet.org/content/slpdb) ([#47](https://github.com/cbrnr/sleepecg/pull/47)) by [Florian Hofer](https://github.com/hofaflo))
- Add reader function for [SHHS](https://sleepdata.org/datasets/shhs) ([#48](https://github.com/cbrnr/sleepecg/pull/48)) by [Florian Hofer](https://github.com/hofaflo))

### Changed
- Export members of `sleepecg.io` to main package ([#56](https://github.com/cbrnr/sleepecg/pull/56) by [Florian Hofer](https://github.com/hofaflo))
- Reader functions now have `records_pattern` as their first parameter and `data_dir` is the last one ([#65](https://github.com/cbrnr/sleepecg/pull/65) by [Florian Hofer](https://github.com/hofaflo))

## [0.3.0] - 2021-08-25
### Added
- Example containing code used for benchmarks ([#22](https://github.com/cbrnr/sleepecg/pull/22) by [Florian Hofer](https://github.com/hofaflo))

### Changed
- Shorten names of some functions and modules ([#18](https://github.com/cbrnr/sleepecg/pull/18) by [Clemens Brunner](https://github.com/cbrnr) and [Florian Hofer](https://github.com/hofaflo))
- Separate reader functions per database ([#32](https://github.com/cbrnr/sleepecg/pull/32) by [Florian Hofer](https://github.com/hofaflo))
- Use `~/.sleepecg/datasets` as default `data_dir` for readers ([#33](https://github.com/cbrnr/sleepecg/pull/33) by [Florian Hofer](https://github.com/hofaflo))

## [0.2.0] - 2021-08-11
### Added
- Add interface to download NSRR data ([#8](https://github.com/cbrnr/sleepecg/pull/8) by [Florian Hofer](https://github.com/hofaflo))
- Add pure Python and Numba implementations of heartbeat detection ([#10](https://github.com/cbrnr/sleepecg/pull/10) by [Florian Hofer](https://github.com/hofaflo))

### Fixed
- Fix MemoryError in case of invalid checksum ([#3](https://github.com/cbrnr/sleepecg/pull/3) by [Florian Hofer](https://github.com/hofaflo))

## [0.1.0] - 2021-07-29
### Added
- Initial release (by [Florian Hofer](https://github.com/hofaflo) and [Clemens Brunner](https://github.com/cbrnr))
