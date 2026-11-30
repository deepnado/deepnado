# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

`deepnado` is a PyTorch Lightning reimplementation of, and planned improvement on, the MIT-LL TorNet
CNN baseline for detecting tornadoes in NEXRAD radar data (netCDF files). The installed CLI is
`deepnado` (entry point `deepnado.deepnado:main`).

## Commands

```bash
python -m venv venv && . ./venv/bin/activate
pip install -e .[test]                      # dev install (add [plotting] for PyQt5)
pytest                                      # all tests (tests/unit, sample data in tests/unit/resources)
pytest tests/unit/test_dataloader.py -k data_loader   # a single test
black . --config=pyproject.toml             # format (line length 100)
flake8 . --config=.flake8                   # lint (max line 110; tests/ and venv/ excluded)
deepnado -v -c src/deepnado/config/example_train_config.json -d /path/to/tornet_data
```

## Layout and data flow

- `src/deepnado/deepnado.py`: `main()` parses the CLI, sets up logging, and builds `DeepNadoEntry`,
  which calls `trainer.train()` when `-c` is passed.
- `config/`: `cli_parser.py` (argparse; flags `-v -d -l -c`; the subcommand scaffolding is a stub),
  `config.py` (`ApplicationConfig`, which finds `.dnrc` in the current directory and then `~`),
  `file_parser.py` (reads the `[DEEPNADO] dataroot=` INI file).
- `data/`: `utils.query_catalog` filters `<data_root>/catalog.csv` by `type` (train/test) and by
  year, then shuffles the result. `dataset.TornadoDataset` reads one `.nc` file with xarray and
  returns a dict of numpy arrays. `loader.TornadoDataLoader.get_dataloader` chains the transforms
  numpy→torch → drop the time dimension → add coordinates (r, 1/r) → split into (x, y) → optional
  sample weights, then wraps everything in a torch `DataLoader`. Transforms that take arguments are
  classes rather than closures so they can be pickled for worker processes.
- `models/baseline.py`: `TornadoLikelihood` is a stack of VGG-style blocks built from `CoordConv2D`
  layers, and it outputs a 1-channel likelihood map. `models/coordconv.py` is copied verbatim from
  mit-ll/tornet (it keeps the MIT notice and has per-file flake8 ignores), so don't restyle it.
- `trainer.py`: `LightningWrapper` max-pools the likelihood map into logits, turns them into
  2-class logits `[-z, z]`, and applies the configured loss. `validate_log_config` asserts that the
  JSON config is well formed. `train()` logs to TensorBoard and MLflow.
- `plotting/`: polar radar plots (`plot.py`), with colormaps in `legacy.py` and `cmaps.pkl`.
- `common/constants.py`: radar variable names, `CHANNEL_MIN_MAX` normalization ranges, and the log
  level map.
- `scripts/`: developer scratch scripts, not packaged.

## Gotchas

- The MLflow tracking URI comes from the optional `mlflow_tracking_uri` key in the training JSON.
  If it's missing, MLflow falls back to `$MLFLOW_TRACKING_URI` and then to `./mlruns`.
- `train()` reads training data from the `train` split and validation data from the `test` split.
  The bundled sample data (`tests/unit/resources`, mirrored in `scripts/resources`) holds only 4
  `test` files from 2020, so a training run against it gets an empty training set.
- Running `deepnado` without `-c` raises `AttributeError`, because `_training_config_path` is only
  set when a config is provided.
- The default log level is `critical`, so pass `-v` to see any output.
- Tensor layout: the model expects channels-first `[batch, tilt, az, rng]` (default
  `shape=(2, 120, 240)`), so `train()` passes `tilt_last=False` to the loader. The loader's own
  default is still `tilt_last=True` (`[batch, az, rng, tilt]`), so pass `tilt_last=False` anywhere
  else you feed the model. The wrong layout still runs without error but cannot learn (AUC 0.5);
  `tests/unit/test_baseline.py` guards the shapes.
- The version comes from `VERSION.txt` (read by `setup.py`), and `src/deepnado/__init__.py` holds
  `__version__ = "0.0.0"`, which `tests/unit/test_version.py` checks. `version.py` is a release
  helper that bumps `VERSION.txt` and computes RC numbers from (Test)PyPI.
- `matplotlib` and `torchmetrics` are imported but not listed in `requirements.txt`. They currently
  arrive as transitive dependencies of mlflow and lightning.
- `.dnrc` and `output.txt` are local files. `.dnrc` is gitignored, so never commit either one.

## Conventions

- Format with black (line length 100) and keep flake8 clean. pre-commit runs both.
- License: AGPL-3.0.
