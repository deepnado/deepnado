# deepnado

A PyTorch / PyTorch Lightning tornado-detection model built on the
[TorNet](https://github.com/mit-ll/tornet) dataset and modeled on the TorNet CNN baseline. It
classifies NEXRAD radar samples (stored as netCDF) as tornadic or non-tornadic.

## Quickstart

```bash
# 1. Clone and create a virtual environment (Python >= 3.10)
git clone <this-repo> deepnado && cd deepnado
python -m venv venv
. ./venv/bin/activate

# 2. Install the package along with the test and code-quality tools
pip install -e .[test]

# 3. Check that the install works (uses the small sample data in tests/unit/resources)
pytest

# 4. Point deepnado at your TorNet data (the folder that contains catalog.csv)
cat > .dnrc <<'EOF'
[DEEPNADO]
dataroot=/path/to/tornet_data
EOF

# 5. Copy the example training config and edit it as needed
cp src/deepnado/config/example_train_config.json my_config.json

# 6. Train
deepnado -v -c my_config.json
```

> **MLflow:** runs are sent to the server named by `mlflow_tracking_uri` in the training config.
> The example config writes runs to a local `./mlruns` folder. To use a server, set it to something
> like `http://my-mlflow-host:5000/`.

### Getting the data

Download TorNet using the instructions in the
[mit-ll/tornet](https://github.com/mit-ll/tornet) repository. Your data root should look like this:

```
tornet_data/
├── catalog.csv
├── train/2013/*.nc ... train/2022/*.nc
└── test/2013/*.nc  ... test/2022/*.nc
```

`catalog.csv` is used to pick out files by split (`type` = `train`/`test`) and by year. The sample
in `tests/unit/resources` contains only four `test`-split files from 2020. That is enough for the
unit tests, but not for a real training run.

## Usage

```
deepnado [-h] [-v] [-d [DATAROOT]] [-l {critical,error,warn,warning,info,debug}] [-c CONFIG]
```

| Flag | Description |
| --- | --- |
| `-c, --config` | Path to a JSON training config. Training runs only when this flag is given. |
| `-d, --dataroot` | Path to the TorNet data root. Overrides the value in `.dnrc`. |
| `-l, --loglevel` | Log level (default `critical`, which hides almost all output). |
| `-v, --verbose` | Sets the log level to DEBUG. |

### Data root config (`.dnrc`)

deepnado looks for a `.dnrc` INI file in the current directory first, then in your home directory.
Passing `-d` on the command line overrides whatever the file says.

```ini
[DEEPNADO]
dataroot=/opt/tornet_data
```

### Training config

See [`example_train_config.json`](src/deepnado/config/example_train_config.json). The main keys:

| Key | Meaning |
| --- | --- |
| `model` | `baseline` (the only option so far) |
| `epochs`, `batch_size`, `nworkers` | Training-loop settings |
| `train_years`, `val_years` | Lists of years (2013–2022). The train data is read from the `train` split and the validation data from the `test` split. |
| `learning_rate`, `weight_decay`, `lr_decay_steps`, `lr_decay_rate` | Adam settings plus a StepLR schedule |
| `loss` | `cce`, `hinge`, or `mae` |
| `label_smooth` | Label smoothing for `cce` |
| `head` | `maxpool` |
| `wN`, `w0`, `w1`, `w2`, `wW` | Sample weights for null, EF0, EF1, EF2+ and warning samples |
| `mlflow_name`, `job_name`, `log_dir` | Experiment tracking: MLflow experiment, run name, TensorBoard directory |
| `mlflow_tracking_uri` | Optional. Where MLflow sends runs, e.g. `http://host:5000/` or `file:./mlruns`. If you leave it out, MLflow uses `$MLFLOW_TRACKING_URI`, or `./mlruns` when that isn't set. |
| `devices` | `-1` uses every available device; a list such as `[0, 1]` picks specific GPUs |

Logs go to both TensorBoard (`tensorboard --logdir <log_dir>`) and MLflow.

## Development

```bash
pip install -e .[test]        # pytest, black, flake8, coverage, pre-commit
pip install -e .[plotting]    # PyQt5 for interactive plots
pre-commit install            # run black + flake8 on every commit

pytest                        # run the tests
pytest --cov=deepnado         # run the tests with coverage
black . --config=pyproject.toml
flake8 . --config=.flake8
```

### Scripts

The `scripts/` folder is not part of the installed package. Developers use it to try out ideas
before they move into the CLI. For example, `python scripts/plot_example.py` plots a sample radar
image (it needs the `plotting` extra and `matplotlib`). See the [scripts README](scripts/README.md).

## Reference

1. TorNet: https://github.com/mit-ll/tornet

## License

AGPL-3.0. See [LICENSE](LICENSE). `src/deepnado/models/coordconv.py` is vendored from mit-ll/tornet
and keeps its original notice.
