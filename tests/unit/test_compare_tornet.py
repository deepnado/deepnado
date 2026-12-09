import importlib.util
import os

import numpy as np
import pytest

from deepnado.trainer import apply_seed_override, validate_log_config
from tests.unit.test_trainer import EXAMPLE_CONFIG

_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "compare_tornet.py")
_spec = importlib.util.spec_from_file_location("compare_tornet", _SCRIPT)
compare_tornet = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_tornet)


def test_parse_checkpoints_groups_repeats_and_globs(tmp_path):
    for i in (1, 2, 3):
        (tmp_path / f"seed{i}.ckpt").touch()
    members, groups = compare_tornet.parse_checkpoints(
        ["one=a.ckpt", f"base={tmp_path}/seed*.ckpt", "pair=x.ckpt", "pair=y.ckpt"]
    )
    assert members["one"] == "a.ckpt"
    assert groups["base"] == ["base#1", "base#2", "base#3"]
    assert members["base#3"].endswith("seed3.ckpt")
    assert groups["pair"] == ["pair#1", "pair#2"] and members["pair#2"] == "y.ckpt"
    assert "one" not in groups
    with pytest.raises(SystemExit):
        compare_tornet.parse_checkpoints([f"none={tmp_path}/missing*.ckpt"])


def test_summarize_mean_and_sample_std():
    values = [0.50, 0.52, 0.54]
    results = {
        f"g#{i + 1}": {
            view: {m: v for m in compare_tornet.SUMMARY_METRICS} for view in compare_tornet.VIEWS
        }
        for i, v in enumerate(values)
    }
    summary = compare_tornet.summarize(results, {"g": ["g#1", "g#2", "g#3"]})
    mean, std, n = summary["g"]["NC"]["AUC_PD_ap"]
    assert mean == pytest.approx(0.52) and std == pytest.approx(np.std(values, ddof=1)) and n == 3


def test_seed_override_sets_seed_and_job_name():
    import json

    with open(EXAMPLE_CONFIG) as f:
        config = validate_log_config(json.load(f))
    assert apply_seed_override(config, None) is config
    seeded = apply_seed_override(config, 7)
    assert seeded["seed"] == 7 and seeded["job_name"] == config["job_name"] + "_seed7"
    assert config.get("seed") != 7  # the original is not modified


def test_single_runs_are_summarized_against_the_paper():
    results = {
        name: {
            view: {m: 0.5 for m in compare_tornet.SUMMARY_METRICS} for view in compare_tornet.VIEWS
        }
        for name in ("t1", "g#1", "g#2")
    }
    summary = compare_tornet.summarize(results, {"g": ["g#1", "g#2"]})
    assert set(summary) == {"g", "t1"}  # the ungrouped run gets its own row, n=1, no std
    mean, std, n = summary["t1"]["NC"]["AUC"]
    assert mean == 0.5 and np.isnan(std) and n == 1


def test_shards_merge_to_the_single_device_result(tmp_path):
    """Splitting the test set across devices must give the same scores in the same order."""
    import torch

    from deepnado.trainer import LightningWrapper
    from tests.unit.test_temporal import _temporal_config
    from tests.unit.test_trainer import RESOURCE_DIR

    path = str(tmp_path / "t.ckpt")
    module = LightningWrapper(_temporal_config(n_frames=2)).eval()
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)
    opts = dict(data_root=RESOURCE_DIR, years=[2020], batch_size=3, workers=0, cache_dir=None)
    whole = compare_tornet.merge_shards(
        [compare_tornet.score_shard(0, 1, "cpu", {"m": path}, opts)]
    )
    parts = [compare_tornet.score_shard(i, 3, "cpu", {"m": path}, opts) for i in range(3)]
    assert sorted(np.concatenate([p[0] for p in parts]).tolist()) == [0, 1, 2, 3]
    split = compare_tornet.merge_shards(parts)
    np.testing.assert_array_equal(split[0], whole[0])
    np.testing.assert_array_equal(split[1], whole[1])
    np.testing.assert_allclose(split[2]["m"], whole[2]["m"], rtol=1e-5)
    np.testing.assert_array_equal(split[3], whole[3])
    assert (whole[3] == 2020).all()  # each sample's catalog year
