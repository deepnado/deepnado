import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "epoch_curve.py")


@pytest.fixture(scope="module")
def epoch_curve():
    sys.path.insert(0, os.path.dirname(SCRIPT))
    spec = importlib.util.spec_from_file_location("epoch_curve", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_dir(tmp_path, n_epochs=2):
    """A fake run directory with one checkpoint per epoch of a small temporal model."""
    from deepnado.trainer import LightningWrapper
    from tests.unit.test_temporal import _temporal_config

    config = _temporal_config(n_frames=2)
    config.update(train_years=[2020], test_years=[2020], val_fraction=0.1)
    run = tmp_path / "t5_job" / "0123abcd"
    (run / "checkpoints").mkdir(parents=True)
    for epoch in range(n_epochs):
        torch.manual_seed(epoch)
        module = LightningWrapper(config).eval()
        torch.save(
            {"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)},
            run / "checkpoints" / f"epoch{epoch:02d}.ckpt",
        )
    (run / "checkpoints" / "last.ckpt").write_bytes(b"not an epoch checkpoint")
    return run


def test_scores_every_epoch_on_the_sample_data(tmp_path, epoch_curve, monkeypatch):
    from tests.unit.test_trainer import RESOURCE_DIR

    run = _run_dir(tmp_path)
    assert list(epoch_curve.epoch_checkpoints(str(run))) == [1, 2]
    out = str(tmp_path / "out" / "t5")
    argv = ["epoch_curve.py", "-d", RESOURCE_DIR, "--run-dir", str(run), "--out", out]
    monkeypatch.setattr(sys, "argv", argv + ["--devices", "cpu", "--workers", "0", "--no-mlflow"])
    epoch_curve.main()
    rows = json.load(open(out + ".json"))["rows"]
    # The sample data has 4 test files from 2020 and no train files, so no validation set.
    assert {r["set"] for r in rows} == {"test"}
    assert {(r["epoch"], r["view"], r["year"]) for r in rows} >= {
        (e, v, "all") for e in (1, 2) for v in ("NC", "RC", "WC")
    } | {(1, "NC", 2020), (2, "NC", 2020)}
    with np.load(out + "_test.npz") as z:
        assert set(z.files) == {"labels", "category", "years", "e01", "e02"}
        assert len(z["e01"]) == 4 and (z["years"] == 2020).all()
        assert not np.allclose(z["e01"], z["e02"])  # each epoch's own weights
    for suffix in ("_aucpr.png", "_views.png", "_years.png", ".csv"):
        assert os.path.getsize(out + suffix) > 0


def test_no_epoch_checkpoints_is_explained(tmp_path, epoch_curve):
    (tmp_path / "checkpoints").mkdir()
    with pytest.raises(SystemExit, match="save_every_epoch"):
        epoch_curve.epoch_checkpoints(str(tmp_path))


def test_figures_with_validation_and_logged_curves(tmp_path, epoch_curve):
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    category = rng.integers(0, 3, 200)
    years = rng.choice([2019, 2020], 200)
    probs = {f"e{e:02d}": np.clip(labels * 0.1 * e + rng.random(200), 0, 1) for e in (1, 2, 3)}
    rows = epoch_curve.metric_rows("test", labels, category, probs, years)
    rows += epoch_curve.metric_rows("validation", labels, category, probs, years)
    assert {r["view"] for r in rows if r["set"] == "validation"} == {"NC"}
    curves = {
        "train_AUCPR": {1: 0.5, 2: 0.7, 3: 0.9},
        "val_AUCPR": {1: 0.5, 2: 0.6, 3: 0.6},
        "train_val_gap": {1: 0.0, 2: 0.1, 3: 0.3},
    }
    assert epoch_curve._over_gap_epochs(curves, 0.05) == [2, 3]
    config = {"max_train_val_gap": 0.05}
    epoch_curve.plot_aucpr(rows, curves, config, "t", str(tmp_path / "a.png"))
    epoch_curve.plot_views(rows, curves, config, "t", str(tmp_path / "v.png"))
    epoch_curve.plot_aucpr(rows, curves, config, "t", str(tmp_path / "a2.png"), paper=False)
    epoch_curve.plot_views(rows, curves, config, "t", str(tmp_path / "v2.png"), paper=False)
    epoch_curve.plot_years(rows, "t", str(tmp_path / "y.png"))
    assert all(
        os.path.getsize(tmp_path / f) > 0 for f in ("a.png", "v.png", "y.png", "a2.png", "v2.png")
    )
