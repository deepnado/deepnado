# 7. Design decisions and known issues

## Decisions

Short records of choices that shape the system, and why they were made.

### Use PyTorch Lightning for the training loop
**Context:** The TorNet baseline is Keras. Rewriting it in plain PyTorch means hand-writing the
epoch loop, DDP setup, checkpointing and logging.
**Decision:** Use Lightning; deepnado writes only per-batch logic.
**Consequence:** Multi-GPU training, checkpointing and dual TensorBoard/MLflow logging come almost
free. Some behaviour (sharding, metric syncing) is implicit and has to be understood from Lightning's
docs.

### Read `.nc` files with netCDF4, not xarray
**Context:** xarray's open/decode overhead was about two thirds of per-sample load time.
**Decision:** Read with `netCDF4` and reproduce xarray's decoding by hand.
**Consequence:** ~2.6× faster reads. An equivalence test keeps the old xarray reader as a reference.

### Pre-build an uncompressed, memory-mapped cache
**Context:** Even with netCDF4, zlib decompression kept a 4-core CPU from feeding 6 GPUs.
**Decision:** A one-off `deepnado-cache` step writes float16 memmaps of the last frame per sample.
**Consequence:** ~2× training throughput at ~0.75 MB/sample of disk. The cache must be rebuilt by
hand when the reader changes, and it only supports single-frame training.

### Hold out validation by storm episode, using a hash
**Context:** Validating on the test split and choosing the best epoch on it biased the reported
scores. Splitting by sample would leak near-duplicates between sets.
**Decision:** `val_fraction` holds out whole `episode_id`s from the train split, chosen by
`crc32(episode_id)`.
**Consequence:** Unbiased `test_*` scores, and a holdout that stays the same across runs and year
selections. The legacy test-split validation is still the default when `val_fraction` is 0.

### Select checkpoints on AUCPR
**Context:** With ~7% positives, AUC and accuracy can look good while the model rarely finds
tornadoes precisely.
**Decision:** Keep the epoch with the best `val_AUCPR`.

### Decay the learning rate per step, Keras-style
**Context:** An earlier `StepLR` was stepped per epoch with `step_size=lr_decay_steps` (1386), so the
LR never decayed.
**Decision:** `LambdaLR` stepped every optimizer step, matching Keras `ExponentialDecay`.

### Pin torch 2.7.1
**Context:** The training machine has Pascal GPUs (sm_61); newer torch builds drop them.
**Decision:** Pin `torch==2.7.1`. Don't bump without checking Pascal support.

### Vendor `coordconv.py` verbatim
**Context:** It is MIT-LL code under its own notice.
**Decision:** Copy it unchanged, with per-file flake8 ignores, and don't restyle it.

## Known issues

Current gaps between what the configuration suggests and what the code does. Each is a candidate for
a fix.

| Issue | Where | Effect |
| --- | --- | --- |
| `start_filters` is ignored | `LightningWrapper.__init__` calls `TornadoLikelihood()` with no arguments | Configs set 48, but the model always uses 64 (~8.1 M params) |
| `l2_reg` is ignored | not read anywhere | Only `weight_decay` regularizes |
| `head` is validated but not used | `trainer.py` hard-codes global max pooling | Only `"maxpool"` exists, so harmless for now |
| `hinge` and `mae` losses don't work from `train()` | `_compute_loss` rejects sample weights for non-`cce` losses, and `train()` always passes weights | Training fails at the first step. `hinge` would also need labels in {−1, 1}. |
| `deepnado` without `-c` crashes | `DeepNadoEntry.run` reads `_training_config_path`, which is only set when `-c` is given | `AttributeError` instead of a usage message |
| Same sample order every epoch | `query_catalog` shuffles once; the `DataLoader` has `shuffle=False` | Batches are identical each epoch, which can slightly hurt training |
| Unused metric classes | `FromLogitsMetric`, `F1Score`, `ConfusionMatrixMetrics` in `trainer.py` | Dead code; torchmetrics' built-ins are used instead |
| Subcommand scaffolding is a stub | `cli_parser.py` | No subcommands exist yet |
| Undeclared dependencies | `matplotlib`, `torchmetrics` | Arrive transitively via mlflow and lightning; not in `requirements.txt` |
| Only the last frame is used | `n_frames=1` throughout; the cache stores one frame | The temporal information in TorNet's 4 frames is unused |
