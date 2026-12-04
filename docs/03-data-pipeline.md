# 3. Data pipeline

The data pipeline turns "train on 2016–2020" into a stream of GPU-ready batches. It has four stages.

```mermaid
flowchart LR
    Q["1. Select<br/>query_catalog()"] --> R["2. Read<br/>TornadoDataset or<br/>CachedTornadoDataset"]
    R --> T["3. Transform<br/>to torch, last frame,<br/>coordinates, x/y, weights"]
    T --> B["4. Batch<br/>torch DataLoader"]
    B --> GPU(("GPU"))
```

## 1. Select: which samples belong to a run

`data/utils.py:query_catalog` filters `catalog.csv`:

1. Keep rows whose `type` is the requested split (`train` or `test`).
2. Keep rows whose `start_time` year is in the requested years.
3. Optionally keep only the `fit` or `holdout` subset (below).
4. Shuffle with a fixed seed (`random_state=1234`) and return absolute file paths.

This shuffle fixes the order of the validation and test sets. The training `DataLoader` is built
with `shuffle=True`, so training samples are also reshuffled every epoch. Under multi-GPU training
Lightning replaces its sampler with a `DistributedSampler` that keeps the shuffle, seeded from the
config's `seed`.

### Held-out validation episodes

A model needs three disjoint data sets: one to learn from (**train**), one to pick the best epoch
(**validation**), and one to report a final score that played no part in any decision (**test**).
TorNet only provides train and test, so when `val_fraction` is set deepnado carves a validation set
out of the train split.

The split is by **storm episode**, not by sample. Samples from the same storm are minutes apart and
look almost the same, so putting some in training and others in validation would let the model
"recognise" validation samples it has effectively already seen. This is called **leakage**, and it
inflates scores.

```mermaid
flowchart TB
    S["Sample (train split)"] --> E["episode_id"]
    E --> H["crc32(str(episode_id)) mod 10000"]
    H --> C{"less than<br/>val_fraction × 10000?"}
    C -- yes --> HO["holdout subset<br/>(validation)"]
    C -- no --> FIT["fit subset<br/>(training)"]
```

A hash is used instead of a random draw so that an episode's side never changes: not between runs,
and not when `train_years` changes. `tests/unit/test_holdout.py` covers this.

```mermaid
flowchart LR
    subgraph TorNet
        TR["train split"]
        TE["test split"]
    end
    TR -->|"fit episodes"| TRAIN["Training"]
    TR -->|"holdout episodes<br/>(val_fraction)"| VAL["Validation<br/>(choose best epoch)"]
    TE -->|"test_years"| TEST["Final test<br/>(report this)"]
    TE -. "val_years<br/>(only if val_fraction = 0)" .-> VAL
```

## 2. Read: one sample from disk

### From the original files

`data/dataset.py:TornadoDataset` is a PyTorch `Dataset`: an object with `__len__` and
`__getitem__(i)`. `__getitem__` opens one `.nc` file with `netCDF4` and returns a dictionary:

| Key | Shape (`tilt_last=False`) | Notes |
| --- | --- | --- |
| `DBZ`, `VEL`, `KDP`, `RHOHV`, `ZDR`, `WIDTH` | `[1, 2, 120, 240]` | `[time, tilt, azimuth, range]`. Missing cells (`_FillValue`) become NaN. |
| `range_folded_mask` | `[1, 2, 120, 240]` | float 0/1 |
| `label` | `[1]` | 1 = tornado. Forced to agree with `ef_number >= 0` (fixes TorNet v1.0). |
| `category` | `[1]` | 0 = TOR, 1 = NUL, 2 = WRN |
| `ef_number` | `[1]` | −1 for no tornado, else the EF rating 0–5 |
| `event_id` | `[1]` | |
| `az_lower`, `az_upper`, `rng_lower`, `rng_upper` | `[1]` | Where the patch sits relative to the radar |
| `time`, `tornado_start_time`, `tornado_end_time` | `[1]` | Unix seconds (0 if not applicable) |

The baseline reads only the last of the four time frames (`n_frames=1`). With `n_frames` > 1 the
radar variables and the mask keep a time axis, `[time, tilt, az, rng]` (oldest frame first), and
`label` and `time` hold every frame's value; the loader's `keep_frames` transform then keeps the
time axis for radar and mask only and takes the last frame's label and metadata, so a batch is
`[batch, time, tilt, az, rng]` with one label per sample. One set of coordinates serves every
frame (the patch doesn't move), and the azimuth shift moves all frames by the same draw.

### The four time frames

Each file holds 4 frames: radar snapshots of the same storm at 4 times. Their times are in the
`time` variable (Unix seconds), and `frame_labels` gives each frame its own 0/1 tornado label
(1 = a confirmed tornado within 3 minutes of that frame). The training `label` is the last
frame's. A scan of every file on 2026-12-02 found:

- **Uniform spacing.** All 203,133 files (train and test, 2013–2022) have exactly 4 frames
  stamped exactly 300 s (5 min) apart, so every sample spans 15 minutes. There were no exceptions.
- **The stamps are requested times, not scan times.** TorNet fills each frame with the radar sweep
  nearest *before* its stamp, and a radar repeats its scan roughly every 4–10 minutes depending on
  its scan mode. So a frame's data can be anything from a moment to several minutes older than its
  stamp. The files don't record the actual scan times, so this jitter can't be measured.
- **A few samples repeat a scan.** 1,577 of all 203,133 samples (0.8%) have two consecutive
  frames with identical reflectivity and velocity: the radar hadn't finished a new scan within 5
  minutes. (Full count from the 4-frame cache check on 2026-12-03; an earlier estimate from 3,000
  random samples gave 0.6%.) It varies by year, from 0.1% (test/2017) to 3.2% (test/2020), and is
  barely linked to the label: train 1.12% of tornado samples vs. 0.73% of nulls, test 0.80% vs.
  0.91%. See [frame dropout](temporal_model/04-training-features-and-hyperparameters.md#frame-dropout).
- **How the per-frame labels fall:**

  | Frames 1–4 | Samples | Share |
  | --- | --- | --- |
  | 0 0 0 0 (never tornadic) | 189,276 | 93.2% |
  | 0 0 0 1 | 6,201 | 3.1% |
  | 0 0 1 1 | 4,388 | 2.2% |
  | 0 1 1 1 | 1,709 | 0.8% |
  | 1 1 1 1 | 1,559 | 0.8% |

  About 12,300 samples turn tornadic part-way through, so their earlier frames show the storm
  before the tornado.

For a multi-frame model this means the frames can be stacked as channels with a fixed 5-minute
step. A repeated frame reads as "no change" and is rare enough to leave in. See
[Results and recommendations](08-results-and-recommendations.md#3-use-the-temporal-data).

Two implementation notes:

- The reader uses `netCDF4` directly. An earlier version used `xarray`, which was ~2.6× slower per
  sample. `tests/unit/test_dataset.py` checks that the two give identical output
  (`tests/unit/xarray_reference.py` keeps the old reader for that purpose).
- **Layout matters.** The file stores `[time, azimuth, range, tilt]` ("tilt last"). The model wants
  tilt as the channel dimension: `[tilt, azimuth, range]`. `train()` passes `tilt_last=False`. If you
  get this wrong nothing crashes, but the model treats azimuth as channels and cannot learn (AUC
  stays at 0.5). `tests/unit/test_baseline.py` guards against it.

### The sample cache

Decompressing a TorNet file costs ~35–50 ms of CPU. A training step on six GPUs with batch size 32
needs ~200 samples, and a 4-core CPU cannot decompress that many fast enough, so the GPUs sit idle.

`deepnado-cache` decompresses everything once and writes plain arrays that are read by
**memory mapping**: the OS maps the file into the process's address space and pages in only the
bytes touched. A sample is then a ~0.75 MB contiguous read with no CPU-heavy decoding. This roughly
doubled training throughput.

```mermaid
flowchart LR
    subgraph build["Build (once per split/year)"]
        CAT["catalog.csv<br/>split + year"] --> LIST["sorted file list"]
        LIST --> POOL["multiprocessing Pool<br/>(-j workers)"]
        POOL -->|"_read_file, last frame"| W["write row i of<br/>radar.npy / mask.npy"]
        W --> META["meta.npz<br/>labels, metadata, filenames"]
        META --> DONE["COMPLETE marker,<br/>rename .partial → final"]
    end
    subgraph read["Read (training)"]
        REL["relative path<br/>train/2020/x.nc"] --> IDX["filename → row index"]
        IDX --> MM["memmap radar[row], mask[row]"]
        MM --> DICT["same dict as TornadoDataset"]
    end
    DONE -.-> REL
```

On-disk layout, one directory per split and year. The year is the sample's catalog `start_time`
year, the same year `train_years` and `--years` select on. It is usually, but not always, the year
in the file's path: two samples that start at 23:50 on 2021-12-31 are stored in `train/2022/` but
belong to the 2021 cache.

```
<cache_dir>/train/2020/
├── radar.npy   [N, 6 vars, 2 tilts, 120, 240]  float16, NaN preserved
├── mask.npy    [N, 2, 120, 240]                uint8
├── meta.npz    labels, ef_number, category, coordinates, times, filenames, variable order
├── COMPLETE    written last
│   (with --frames 4, added beside the files above, which are left untouched:)
├── radar_prev.npy  [N, 3 frames, 6 vars, 2 tilts, 120, 240]  float16: frames 1–3
├── mask_prev.npy   [N, 3, 2, 120, 240]                        uint8
├── meta_prev.npz   frame_labels and frame_times [N, 4] (all frames), filenames
└── PREV_COMPLETE   written last
```

**Earlier frames.** `deepnado-cache --frames 4` (`build_prev_year`) adds frames 1–3 for the
temporal model next to an existing last-frame year, in the same row order (checked against
`meta.npz`), writing `*.partial` files and renaming them before `PREV_COMPLETE`. The last-frame
files are not rewritten, so 1-frame training reads exactly the same bytes as before. They take
3× the space of the last frame (~426 GB for all years; 568 GB in total with frame 4). `CachedTornadoDataset(n_frames=...)` reads them when a config sets `n_frames` > 1, slicing only the
frames it needs from each row; a year without `PREV_COMPLETE` is an error naming the build command.
See [Temporal model design](temporal_model/02-changes-to-baseline.md).
`scripts/verify_cache.py` checks a built 4-frame cache end to end (all rows read, a sample compared
with the `.nc` files); the full check on 2026-12-03 found no problems.

Design points:

- **float16 is lossless** for TorNet's values, and halves the size compared with float32. The cache
  is about 0.75 MB per sample (~68 GB for train 2016–2020 plus test 2021–2022).
- **Crash safety.** Each year is built in `<year>.partial/` and renamed only after `COMPLETE` is
  written. A directory without `COMPLETE` counts as missing, and is skipped when reading and rebuilt
  by the next build.
- **Drop-in.** `CachedTornadoDataset` returns exactly the same dictionary as `TornadoDataset`, so
  nothing downstream knows which one it is using. `tests/unit/test_cache.py` checks this.
- **Lazy, per-worker file handles.** Memory maps are opened on first use inside each DataLoader
  worker and are excluded from pickling (`__getstate__`), so worker processes don't inherit open
  handles.
- **No change tracking.** The cache does not know whether the reader code has changed. If
  `_read_file` changes what it returns, delete the affected year directories and rebuild.

Setting `cache_dir` in the training config switches the loader to the cache. If a needed year isn't
cached, training stops with an error that prints the exact `deepnado-cache` command to run.

## 3. Transform: from raw sample to model input

`data/loader.py` composes a chain of transforms that run on every sample inside the worker
processes:

```mermaid
flowchart LR
    A["dict of numpy arrays"] --> B["numpy_to_torch"]
    B --> C["remove_time_dim<br/>[1,2,120,240] → [2,120,240]"]
    C --> D["add_coordinates<br/>+ coordinates [2,120,240]"]
    D --> AUG{"augment_az_shift<br/>> 0 and train?"}
    AUG -- yes --> S["random_azimuth_shift<br/>rotate by ±N azimuth bins"]
    AUG -- no --> E
    S --> E["split_x_y<br/>(x = dict, y = label)"]
    E --> F{"weights<br/>configured?"}
    F -- train --> G["compute_sample_weight<br/>(x, y, w)"]
    F -- val/test --> H["(x, y)"]
```

- **Coordinates.** For each cell, `add_coordinates` computes its range from the radar `r` (scaled by
  1e-5, floored at the radar's minimum range) and `1/r`. The model needs these because the same
  storm looks different near and far from the radar: beams spread with distance, so features get
  coarser. A plain CNN cannot tell where in the patch it is looking, so position is supplied
  explicitly. See [CoordConv](04-model.md#coordconv).
- **Augmentation (training only).** **Augmentation** means randomly altering training samples so
  the model sees a slightly different version each time and can't memorize them. With
  `augment_az_shift: N`, `random_azimuth_shift` shifts every radar variable and the range-folded
  mask by the same random number of azimuth bins in [−N, N] (one bin is 0.5°), as if the storm sat
  at a slightly different bearing from the radar. The bins shifted in from the edge become "no
  data" (NaN, or 0 for the mask). This is a rotation about the radar, so radial velocity stays
  valid and the storm keeps its direction of rotation. A mirror flip would reverse it, so the
  pipeline never mirrors. The coordinates (`r`, `1/r`) don't depend on azimuth and stay put.
  Validation and test samples are never shifted.
- **Sample weights.** Training samples get a weight by type, which scales their share of the loss:

  | Sample type | Config key | Example value |
  | --- | --- | --- |
  | Random null (`NUL`) | `wN` | 1.0 |
  | Warning without tornado (`WRN`) | `wW` | 0.5 |
  | EF0 tornado | `w0` | 1.0 |
  | EF1 tornado | `w1` | 1.0 |
  | EF2+ tornado | `w2` | 2.0 |

  The example doubles the importance of strong tornadoes and halves the importance of warnings.
  Validation and test loaders get no weights, so their losses are comparable across runs.

Transforms that take arguments are written as small classes (`TransformAddCoordinates`, …) rather
than closures, because worker processes receive them by pickling, and closures can't be pickled.

## 4. Batch: the DataLoader

PyTorch's `DataLoader` calls `__getitem__` from `workers` background processes, stacks samples into
batches (adding a leading batch dimension), and hands them to the training loop:

- `persistent_workers=True` keeps workers alive between epochs instead of re-spawning them.
- `pin_memory=True` puts batches in page-locked RAM so the copy to the GPU is faster.
- Under DDP, Lightning automatically gives each GPU a disjoint shard of the dataset.

A training batch arrives on the GPU as `(x, y, w)`:

```
x["DBZ"] … x["WIDTH"]      [B, 2, 120, 240]
x["range_folded_mask"]     [B, 2, 120, 240]
x["coordinates"]           [B, 2, 120, 240]
x["label"], metadata       [B]
y                          [B]
w                          [B]
```
