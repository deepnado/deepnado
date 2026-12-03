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
