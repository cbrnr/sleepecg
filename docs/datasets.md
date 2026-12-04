# Datasets
SleepECG provides reader functions for various datasets. All required files will be downloaded to the location specified by the `data_dir` argument (by default `~/.sleepecg/datasets`). While all supported [PhysioNet](https://physionet.org/about/database/) datasets are publicly accessible, all [NSRR](https://sleepdata.org/datasets) datasets require [submitting a data access request](#nsrr-data-access).


## Listing available records

List record IDs before downloading any recordings. The returned strings can be passed directly to the corresponding reader's `records_pattern` argument:

```python
from sleepecg import list_nsrr_records, list_physionet_records, read_capslpdb, read_mesa

cap_ids = list_physionet_records("capslpdb", pattern="brux*")  # e.g. "brux1"
cap = read_capslpdb(records_pattern=cap_ids[0])

mesa_ids = list_nsrr_records("mesa", pattern="00*")  # e.g. "0001"
mesa = read_mesa(records_pattern=mesa_ids[0])
```

PhysioNet listing supports CAPSLPDB, LTDB, MITDB, and SLPDB. NSRR listing supports MESA and SHHS; it uses public event annotation filenames and needs no token. MESA IDs retain their leading zeros, and SHHS IDs include the visit (e.g. `shhs1-200001`). Downloading NSRR records still requires [data access](#nsrr-data-access); not all records have heartbeat annotations.

## Sleep readers
|Reader|Dataset name|Annotated records|Raw data size|Access|
|-|-|-|-|-|
|[`read_capslpdb()`][sleepecg.read_capslpdb]|[CAP Sleep Database](https://physionet.org/content/capslpdb/)|108 (107 with ECG)|40.1 GB|open|
|[`read_mesa()`][sleepecg.read_mesa]|[Multi-Ethnic Study of Atherosclerosis](https://sleepdata.org/datasets/mesa/)|2056|385 GB|[request](https://sleepdata.org/data/requests/mesa/start)|
|[`read_shhs()`][sleepecg.read_shhs]|[Sleep Heart Health Study](https://sleepdata.org/datasets/shhs/)|8444|356 GB|[request](https://sleepdata.org/data/requests/shhs/start)|
|[`read_slpdb()`][sleepecg.read_slpdb]|[MIT-BIH Polysomnographic Database](https://physionet.org/content/slpdb)|18|632 MB|open|

CAPSLPDB record `n16` has no ECG channel. It is omitted from the record list; `read_capslpdb` warns when the requested pattern includes it.

The raw data size is the size of the entire dataset, including the raw polysomnography `.edf` files. With the default `heartbeats_source="annotation"`, [`read_mesa()`][sleepecg.read_mesa] and [`read_shhs()`][sleepecg.read_shhs] do not download any `.edf` files. They only fetch the sleep stage annotations, the annotated heartbeat times (R-peaks), and the subject data tables, and skip records without R-peak annotations. As listed by NSRR in October 2026, this amounts to about 7.0 GB for MESA (1970 records) and about 4.4 GB for SHHS (1000 records). Using `heartbeats_source="ecg"` downloads the `.edf` files instead.


## ECG readers
|Reader|Dataset name|Records|Signals|Raw data size|
|-|-|-|-|-|
|[`read_gudb()`][sleepecg.read_gudb]|[Glasgow University ECG database ](https://berndporr.github.io/ECG-GUDB/)|335|335|550 MB|
|[`read_ltdb()`][sleepecg.read_ltdb]|[MIT-BIH Long-Term ECG Database](https://physionet.org/content/ltdb)|7|15|205 MB|
|[`read_mitdb()`][sleepecg.read_mitdb]|[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb)|48|96|98.5 MB|


## NSRR data access
To gain access to a dataset provided by the [NSRR](https://sleepdata.org), complete the following steps:

- Create an account [here](https://sleepdata.org/join).
- To create a data access request, either
    - go to the [datasets overview](https://sleepdata.org/datasets/) and click on "Request Data Access" for the desired dataset on the right side, or
    - while browsing a dataset (e.g. [MESA](https://sleepdata.org/datasets/mesa)), click on "Request Data Access" at the top of the page, or
    - follow the "request" link in [this table](#sleep-readers).
- Fill out the data access request form and wait for approval (you will be notified via email, this can take a few days).
- Once the request is approved, you can
    - download files manually from the "Files" tab on the corresponding dataset page (e.g. [MESA EDFs](https://sleepdata.org/datasets/mesa/files/polysomnography/edfs)) or
    - use your [NSRR token](https://sleepdata.org/token) to download files via the NSRR API. Your token will always stay the same and is valid for all datasets you have been granted access to.

The following code snippet shows how to read all records in the [MESA](https://sleepdata.org/datasets/mesa) dataset with SleepECG:

```python
from sleepecg import read_mesa, set_nsrr_token

set_nsrr_token("<your-download-token-here>")
mesa = read_mesa()  # note that this is a generator
```

Instead of always using [`set_nsrr_token()`][sleepecg.set_nsrr_token], you can set the NSRR token via [`set_config(nsrr_token="YOUR_TOKEN")`][sleepecg.set_config] or as an environment variable (`NSRR_TOKEN`).

SleepECG checks for the NSRR token in the following order:

1. Token set via [`set_nsrr_token()`][sleepecg.set_nsrr_token]
2. Token set via environment variable `NSRR_TOKEN`
3. Token set in the user configuration

For example, if the token is set by both method 1 *and* method 3, method 1 takes precedence.

You can also select a subset of records from a dataset. This example will download and read all records having IDs starting with `00` (i.e. records `0001`–`0099`):

```python
from sleepecg import read_mesa, set_nsrr_token

set_nsrr_token("<your-download-token-here>")
mesa = read_mesa(records_pattern="00*")  # note that this is a generator
```

SleepECG supports downloading and storing activity counts for the MESA dataset. These metrics quantify a subject's movement based on accelerometer measurements recorded and processed using a proprietary algorithm in Philips Actiware. To access activity counts, call [`read_mesa()`][sleepecg.read_mesa] with `activity_source='actigraphy'` to download the data or `activity_source='cached'` to use previously downloaded counts.

!!! note
    Reader functions are generators, so they do not return the data directly. To access the data, you need to consume the generator, either by iterating over it or with subsequent calls of `next()`.

If you just want to download NSRR data (like with the [NSRR Ruby Gem](https://github.com/nsrr/nsrr-gem)), use the workflow below. The example downloads all files within [`mesa/polysomnography/edfs`](https://sleepdata.org/datasets/mesa/files/polysomnography/edfs) matching `*-00*` to a local folder `./datasets` (subfolders are automatically created to preserve the original directory structure).

```python
from sleepecg import download_nsrr, set_nsrr_token

set_nsrr_token("<your-download-token-here>")
download_nsrr(
    db_slug="mesa",
    subfolder="polysomnography/edfs",
    pattern="*-00*",
    data_dir="./datasets",
)
```
