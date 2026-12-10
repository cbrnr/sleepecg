# SleepECG

SleepECG provides tools for sleep stage classification when [EEG](https://en.wikipedia.org/wiki/Electroencephalography) signals are not available. Based only on [ECG](https://en.wikipedia.org/wiki/Electrocardiography), SleepECG provides functions for

- downloading and reading open polysomnography datasets,
- detecting heartbeats from ECG signals, and
- classifying sleep stages (which includes preprocessing, feature extraction, and classification).


## Installation

SleepECG is available on PyPI and can be installed with [pip](https://pip.pypa.io/en/stable/):

```
pip install sleepecg
```

Some features require optional dependencies, which can be installed as extras (e.g. `pip install "sleepecg[wfdb,torch]"`):

- `wfdb`: reading PhysioNet datasets
- `numba`: the `numba` backend for heartbeat detection
- `torch`: training classifiers with [PyTorch](https://pytorch.org/) (the bundled classifiers don't require it)

On Linux, the default PyTorch package includes several gigabytes of NVIDIA CUDA libraries. If you don't need GPU support, install the much smaller CPU-only version first:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If you want the latest development version, use the following command:

```
pip install git+https://github.com/cbrnr/sleepecg
```


## Contributing

The [contributing guide](https://github.com/cbrnr/sleepecg/blob/main/CONTRIBUTING.md) contains detailed instructions on how to contribute to SleepECG.
