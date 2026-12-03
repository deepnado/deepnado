# 2. Architecture

## Building blocks

deepnado is a Python package built on three libraries. Knowing what each one owns makes the code
easier to follow.

| Library | Role |
| --- | --- |
| **PyTorch** | Tensors, GPU math, automatic gradients, neural-network layers, and the `Dataset`/`DataLoader` abstractions for feeding data. |
| **PyTorch Lightning** | The training loop. deepnado supplies "what to do with one batch" (`training_step`, `validation_step`, …) and Lightning handles epochs, multi-GPU coordination, checkpointing and logging hooks. |
| **torchmetrics** | Metrics (AUC, precision, …) that accumulate correctly over a whole epoch and across GPUs. |

Supporting libraries: `netCDF4` (reading `.nc` files), `pandas` (the catalog), `numpy` (arrays and
the memory-mapped cache), `mlflow` (experiment tracking), `boto3` (MLflow's uploads to MinIO), and
`matplotlib` (charts and radar images).

## Components

```mermaid
flowchart TB
    subgraph entry["Entry points"]
        MAIN["deepnado.py<br/>main(), DeepNadoEntry"]
        CACHEMAIN["data/cache.py<br/>main() (deepnado-cache)"]
    end

    subgraph cfg["config/"]
        CLIP["cli_parser.py<br/>CliArgParser"]
        APPC["config.py<br/>ApplicationConfig"]
        FP["file_parser.py<br/>FileParser (.dnrc)"]
    end

    subgraph trn["trainer.py"]
        TRAIN["train()"]
        VAL["validate_log_config()"]
        LW["LightningWrapper"]
        CKCB["best_checkpoint_callback()"]
    end

    VIS["visuals.py<br/>MlflowVisuals callback, charts, radar images"]

    subgraph data["data/"]
        UTIL["utils.py<br/>query_catalog, in_holdout"]
        LOADER["loader.py<br/>TornadoDataLoader + transforms"]
        PRE["preprocess.py<br/>coordinates, weights, x/y split"]
        DS["dataset.py<br/>TornadoDataset"]
        CDS["cache.py<br/>CachedTornadoDataset, build_year"]
    end

    subgraph models["models/"]
        BASE["baseline.py<br/>TornadoLikelihood, VggBlock"]
        CC["coordconv.py<br/>CoordConv2D (vendored)"]
    end

    CONST["common/constants.py"]
    PLOT["plotting/<br/>plot_radar, colormaps"]

    MAIN --> CLIP
    MAIN --> APPC --> FP
    MAIN --> TRAIN
    TRAIN --> VAL
    TRAIN --> LOADER
    TRAIN --> LW --> BASE --> CC
    TRAIN --> CKCB
    TRAIN --> VIS
    VIS --> PLOT
    LOADER --> UTIL
    LOADER --> PRE
    LOADER --> DS
    LOADER --> CDS
    CACHEMAIN --> CDS
    CDS --> DS
    BASE --> CONST
    DS --> CONST
    PLOT --> CONST
```

| Module | Responsibility |
| --- | --- |
| `deepnado.py` | Parses arguments, configures logging, resolves the data root, calls `train()`. |
| `config/` | Command-line parsing and the `.dnrc` file that names the data root. Application settings only; training settings live in the JSON config. |
| `trainer.py` | Validates the training config, builds data loaders, wraps the model for Lightning, configures the MLflow logger, checkpoints and callbacks, and runs fit + test. |
| `visuals.py` | A Lightning callback that turns each validation/test pass into charts and radar images and logs them to MLflow. |
| `data/utils.py` | Chooses which files belong to a run (split, years, held-out episodes). |
| `data/dataset.py` | Reads one `.nc` file into a dictionary of NumPy arrays. |
| `data/cache.py` | Builds and reads the uncompressed sample cache. Also the `deepnado-cache` CLI. |
| `data/preprocess.py` / `data/loader.py` | Turn a raw sample dictionary into model inputs and wrap everything in a PyTorch `DataLoader`. |
| `models/` | The network. |
| `plotting/` | Polar radar plotting and the radar colormaps (used by `visuals.py`). |
| `common/constants.py` | Variable names, normalization ranges, log levels, `.dnrc` filename. |

## Two kinds of configuration

```mermaid
flowchart LR
    A["-d / --dataroot flag"] -->|wins if given| DR["DATA_ROOT"]
    B["./.dnrc"] -->|else| DR
    C["~/.dnrc"] -->|else| DR
    J["-c config.json"] --> V["validate_log_config()"] --> T["train()"]
    DR --> T
```

- **Application config:** where the data lives. It comes from `-d`, else `.dnrc` in the current
  directory, else `~/.dnrc`. It's machine-specific and gitignored.
- **Training config:** a JSON file passed with `-c`. It holds everything about the experiment: years,
  hyperparameters, devices, logging destinations, cache location. It's version-controlled under
  `config/`. See [Operations](06-operations.md#training-config-reference) for every key.

Keeping them apart means the same experiment config runs on any machine that has a `.dnrc`.

## What happens during a training run

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant Main as deepnado.main
    participant Cfg as ApplicationConfig
    participant Tr as trainer.train
    participant DL as TornadoDataLoader
    participant PL as Lightning Trainer
    participant LW as LightningWrapper
    participant Log as MLflow (+ MinIO)

    Dev->>Main: deepnado -v -c config.json
    Main->>Cfg: find and parse .dnrc
    Main->>Tr: train(logger, data_root, config path)
    Tr->>Tr: load JSON, validate_log_config()
    Tr->>DL: get_dataloader(train, fit subset, weights)
    Tr->>DL: get_dataloader(validation)
    opt test_years set
        Tr->>DL: get_dataloader(test)
    end
    Tr->>LW: LightningWrapper(config) builds TornadoLikelihood
    Tr->>Log: create loggers, log hyperparameters
    Tr->>PL: Trainer(devices, max_epochs, callbacks)
    Tr->>PL: fit(model, train, val)
    loop each epoch
        loop each training batch (per GPU)
            PL->>LW: training_step(batch)
            LW-->>PL: weighted loss
            PL->>PL: backprop, sync gradients, optimizer + LR step
        end
        loop each validation batch
            PL->>LW: validation_step(batch)
            LW-->>PL: loss, per-sample probabilities, likelihood maps
        end
        PL->>Log: epoch metrics (train_*, val_*, lr)
        PL->>Log: MlflowVisuals: charts and radar images (step = epoch)
        PL->>LW: on_train_epoch_end: gap = train_AUCPR − val_AUCPR
        PL->>PL: save best checkpoint within the gap limit, and last.ckpt
        PL->>PL: stop early if the gap is over the limit N epochs in a row
    end
    PL->>Log: upload best and last checkpoints
    Tr->>Log: best checkpoint, epoch, gap, gap_limit_met
    opt test_years set
        Tr->>PL: test(ckpt_path="best")
        PL->>Log: test_* metrics, test_* charts and images
    end
```

## Deployment view

```mermaid
flowchart TB
    subgraph host["Training host"]
        direction TB
        CPU["CPU: DataLoader worker processes<br/>(nworkers per GPU process)"]
        subgraph gpus["GPUs (DDP, one process each)"]
            G0["GPU 0<br/>model copy"]
            G1["GPU 1<br/>model copy"]
            GN["GPU …<br/>model copy"]
        end
        DISK[("Local disk<br/>TorNet + cache")]
    end
    subgraph mnemosyne["mnemosyne"]
        MLF[("MLflow server :5555")]
        MINIO[("MinIO :9000")]
    end

    DISK --> CPU
    CPU -- "pinned-memory batches" --> G0 & G1 & GN
    G0 <-. "gradient all-reduce" .-> G1
    G1 <-. "gradient all-reduce" .-> GN
    G0 -- "rank 0: metrics, params" --> MLF
    G0 -- "rank 0: images, checkpoints" --> MINIO
```

Only rank 0 (the first GPU process) talks to MLflow. Metrics and parameters go through the MLflow
server's HTTP API. Files (images and checkpoints) don't pass through the server: the client
uploads them straight to the MinIO bucket the server uses as its artifact store, which is why
training needs a MinIO access key (`~/.aws/credentials`) and the endpoint
(`mlflow_s3_endpoint_url`).

With `devices: -1`, Lightning starts one process per visible GPU and uses **DDP**: each GPU holds a
full copy of the model, each reads a different slice of every epoch's data, and after each backward
pass their gradients are averaged so all copies stay identical. Each GPU process runs its own pool
of `nworkers` CPU processes that read and prepare samples.

The development machine has mixed GTX 1080/1070 (Pascal, compute capability 6.1) GPUs. That is why
`torch` is pinned to 2.7.1: later builds drop Pascal support. Its full specification and the GPU power caps it needs are in
[Hardware: test rig](hardware/test-rig.md).

The CPU, not the GPUs, is usually the bottleneck, because the `.nc` files are zlib-compressed. The
[sample cache](03-data-pipeline.md#the-sample-cache) exists to fix this.
