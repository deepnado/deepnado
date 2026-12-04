# 1. Overview

## Problem

Given a single weather-radar snapshot of a small region of sky, decide whether a tornado is present.

This is a **binary classification** problem: every input gets a score between 0 and 1, and a
threshold (0.5 by default) turns the score into yes/no. The system learns the mapping from labelled
examples rather than from hand-written rules, which is what "machine learning" means here.

`deepnado` reimplements the convolutional-network (CNN) baseline published by MIT Lincoln Laboratory
alongside the TorNet dataset, using PyTorch and PyTorch Lightning, and is the base for planned
improvements to that baseline.

## Background: what the radar measures

The US NEXRAD network is ~160 Doppler radars (WSR-88D). Each one spins, sweeping a beam around the
horizon at several **elevation angles** (also called **tilts** or **sweeps**). A sweep produces
measurements on a **polar grid**: each cell is addressed by **azimuth** (compass direction from the
radar) and **range** (distance along the beam).

Each cell carries several measured quantities. TorNet provides six:

| Variable | Unit | What it indicates |
| --- | --- | --- |
| `DBZ` (reflectivity) | dBZ | How much energy bounces back: rain/hail/debris intensity |
| `VEL` (radial velocity) | m/s | Speed toward/away from the radar. A tight couplet of inbound and outbound flow is the classic tornado signature. |
| `WIDTH` (spectrum width) | m/s | Spread of velocities in a cell: turbulence |
| `ZDR` (differential reflectivity) | dB | Horizontal vs. vertical return: particle shape |
| `RHOHV` (correlation coefficient) | 0–1 | How uniform the targets are. Low values in a storm can mean lofted debris. |
| `KDP` (specific differential phase) | °/km | Liquid water content |

Doppler velocity measurements can be **range folded**: the radar cannot tell which of several
possible distances an echo came from. TorNet supplies a `range_folded_mask` marking those cells.

## The TorNet dataset

TorNet (MIT-LL, 2024) cuts NEXRAD data into small, labelled samples. Every sample is one netCDF
(`.nc`) file holding:

- a **patch** of 120 azimuth bins × 240 range bins (60° of azimuth × 60 km of range at 250 m
  resolution), centred on a storm;
- **2 tilts** (the two lowest elevation angles);
- **4 time frames** a few minutes apart (deepnado uses only the last one);
- the six variables above, the range-folded mask, and metadata (label, EF rating, location, times).

Samples fall into three **categories**:

| Category | Meaning | Count | Label |
| --- | --- | --- | --- |
| `TOR` | A confirmed tornado was occurring | 13,857 | 1 |
| `WRN` | A tornado warning was issued but no tornado was confirmed | 64,510 | 0 |
| `NUL` | A random storm with no warning and no tornado | 124,766 | 0 |

That is 203,133 samples from 2013–2022, 142 radar sites, and 11,939 storm **episodes**. Only ~6.8%
are tornadic, which makes this an **imbalanced** problem and shapes many decisions downstream (see
[Training and evaluation](05-training-and-evaluation.md)). `WRN` samples are the hard negatives:
storms that looked dangerous enough for a forecaster to issue a warning.

TorNet ships with a fixed `train`/`test` split recorded in `catalog.csv` (171,666 train, 31,467
test). The catalog is a CSV index of every sample with its split, time, episode, site, EF number,
category and file path.

## System context

```mermaid
flowchart TB
    DEV(["Developer"])
    subgraph Machine["Training machine (Linux, 6× Pascal GPUs)"]
        CLI["deepnado CLI"]
        CACHECLI["deepnado-cache CLI"]
        DATA[("/opt/tornet_data<br/>TorNet .nc files, catalog.csv")]
        CACHE[("/opt/tornet_cache<br/>uncompressed sample cache")]
        LOGS[("./logs<br/>checkpoints")]
    end
    subgraph Mnemosyne["mnemosyne (network)"]
        MLF[("MLflow tracking server<br/>:5555")]
        MINIO[("MinIO object store<br/>:9000, bucket mlflow")]
    end

    DEV -- "deepnado -c config.json" --> CLI
    DEV -- "deepnado-cache ..." --> CACHECLI
    DATA --> CACHECLI --> CACHE
    DATA --> CLI
    CACHE --> CLI
    CLI --> LOGS
    CLI -- "params, metrics (HTTP API)" --> MLF
    CLI -- "images, checkpoints (S3 API)" --> MINIO
    MLF -. "reads artifacts" .-> MINIO
```

deepnado is a batch tool, not a service. A developer runs it from a shell with a JSON config; it
trains a model, records results, and exits. There is no inference API yet: the trained model exists
as checkpoint files.

## Scope

In scope today:

- Selecting samples by split, year and storm episode.
- Reading TorNet files, or a faster pre-built cache of them.
- Training the baseline CNN on one or more GPUs.
- Recording metrics, diagnostic charts, radar images and checkpoints to MLflow.
- Plotting radar samples (developer aid).

- A first multi-frame (temporal) model: the CNN + transformer `AttentionFusion`, which reads up to
  all 4 frames of a sample (`n_frames`, see [Model](04-model.md#temporal-model-cnn--transformer)).

Not in scope yet: serving predictions, live NEXRAD ingestion, and the other temporal architectures
in the [design](temporal_model/README.md).
