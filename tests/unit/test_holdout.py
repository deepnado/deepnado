import json
import logging
import os
import shutil

import pandas as pd
import pytest
import torch

from deepnado.data.utils import in_holdout, query_catalog
from deepnado.trainer import CHECKPOINT_METRIC, train

RESOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
EXAMPLE_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "src",
    "deepnado",
    "config",
    "example_train_config.json",
)


def _catalog(n_episodes=200, per_episode=5):
    rows = [
        {
            "type": "train",
            "start_time": pd.Timestamp(f"{2016 + ep % 3}-05-01"),
            "episode_id": 1000 + ep,
            "filename": f"train/x/{ep}_{i}.nc",
        }
        for ep in range(n_episodes)
        for i in range(per_episode)
    ]
    return pd.DataFrame(rows)


def _query(catalog, subset, years=(2016, 2017, 2018), fraction=0.2):
    return query_catalog(
        "/root", "train", list(years), 0, catalog=catalog, holdout_fraction=fraction, subset=subset
    )


def test_holdout_splits_whole_episodes():
    catalog = _catalog()
    fit, holdout, everything = (_query(catalog, s) for s in ("fit", "holdout", "all"))

    assert set(fit).isdisjoint(holdout)
    assert sorted(fit + holdout) == sorted(everything)
    episode = dict(zip(catalog.filename, catalog.episode_id))
    episodes = lambda files: {episode[os.path.relpath(f, "/root")] for f in files}  # noqa: E731
    assert episodes(fit).isdisjoint(episodes(holdout)), "an episode was split across subsets"
    assert 0.1 < len(holdout) / len(everything) < 0.3  # ~20% requested


def test_holdout_is_stable_across_year_selections():
    """An episode's side must not depend on which years were queried."""
    catalog = _catalog()
    holdout_all = set(_query(catalog, "holdout"))
    holdout_one = set(_query(catalog, "holdout", years=[2017]))
    assert holdout_one and holdout_one <= holdout_all


def test_zero_fraction_holds_out_nothing():
    assert not _query(_catalog(), "holdout", fraction=0.0)
    assert not any(in_holdout(e, 0.0) for e in range(1000))


@pytest.fixture
def train_data_root(tmp_path):
    """Sample data root with a train split (made-up episodes 2, 3 -> fit; 1, 5 -> 50% holdout)
    built from the 4 bundled test files, plus the original test split."""
    root = tmp_path / "data"
    shutil.copytree(os.path.join(RESOURCE_DIR, "test"), root / "test")
    test = pd.read_csv(os.path.join(RESOURCE_DIR, "catalog.csv"))
    train = test.copy()
    train["type"] = "train"
    train["episode_id"] = [2, 3, 1, 5]
    assert [in_holdout(e, 0.5) for e in train.episode_id] == [False, False, True, True]
    pd.concat([train, test]).to_csv(root / "catalog.csv", index=False)
    return root


def test_train_keeps_best_checkpoint_and_tests_it(train_data_root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow's sqlite store puts artifacts in ./mlruns
    with open(EXAMPLE_CONFIG) as f:
        config = json.load(f)
    config.update(
        {
            "epochs": 2,
            "batch_size": 2,
            "nworkers": 0,
            "val_fraction": 0.5,
            "test_years": [2020],
            "devices": 1,
            "log_dir": str(tmp_path / "logs"),
            "mlflow_tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
        }
    )
    del config["val_years"]  # not needed when validating on held-out train episodes
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    train(logging.getLogger("test"), str(train_data_root), str(config_path))

    ckpts = [
        os.path.join(d, f)
        for d, _, files in os.walk(config["log_dir"])
        for f in files
        if f.endswith(".ckpt")
    ]
    names = sorted(os.path.basename(c) for c in ckpts)
    assert "last.ckpt" in names
    best = [n for n in names if n.startswith("best-epoch")]
    assert len(best) == 1 and CHECKPOINT_METRIC in best[0]

    # The final test pass ran on the test split and logged test_* metrics to MLflow.
    import mlflow

    client = mlflow.tracking.MlflowClient(config["mlflow_tracking_uri"])
    [exp] = [e for e in client.search_experiments() if e.name == config["mlflow_name"]]
    [run] = client.search_runs([exp.experiment_id])
    for key in ("test_loss", "test_AUC", "test_AUCPR", f"best_{CHECKPOINT_METRIC}"):
        assert key in run.data.metrics, f"{key} not logged"
    assert run.data.tags["best_checkpoint"].endswith(".ckpt")
    state = torch.load(run.data.tags["best_checkpoint"], map_location="cpu", weights_only=False)
    assert "state_dict" in state
    assert os.sep.join([config["job_name"], run.info.run_id, "checkpoints"]) in (
        run.data.tags["best_checkpoint"]
    )

    # Checkpoints and the chart/radar images were uploaded as run artifacts.
    def walk(path=None):
        for a in client.list_artifacts(run.info.run_id, path):
            yield from walk(a.path) if a.is_dir else [a.path]

    artifacts = list(walk())
    assert any(a.endswith("last.ckpt") for a in artifacts), artifacts
    for key in (
        "val_pr_roc",
        "val_score_hist",
        "val_recall_by_ef",
        "val_calibration",
        "val_confusion",
        "val_false_alarms",
        "val_misses",
        "val_gallery",
        "test_pr_roc",
        "test_false_alarms",
    ):
        assert any(f"/{key}" in a for a in artifacts), f"{key} image not logged"
