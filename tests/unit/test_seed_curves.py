import importlib.util
import json
import os
import sys

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "seed_curves.py")


@pytest.fixture(scope="module")
def seed_curves():
    sys.path.insert(0, os.path.dirname(SCRIPT))
    spec = importlib.util.spec_from_file_location("seed_curves", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runs():
    runs = []
    for seed, late in [(1, 0.04), (2, 0.07)]:
        gap = {1: -0.05, 2: 0.0, 3: 0.02, 4: late}
        val = {e: 0.5 + 0.02 * e for e in gap}
        runs.append(
            {
                "job": f"t6_x_seed{seed}",
                "label": f"seed {seed}",
                "config": {"max_train_val_gap": 0.05},
                "curves": {
                    "train_val_gap": gap,
                    "val_AUCPR": val,
                    "train_AUCPR": {e: val[e] + gap[e] for e in gap},
                },
            }
        )
    return runs


def test_seed_label(seed_curves):
    assert seed_curves.seed_label("t6_attention_4f_10ep_nostop_seed3") == "seed 3"
    assert seed_curves.seed_label("t1_attention_4f_10ep") == "t1_attention_4f_10ep"


def test_table_and_test_scores_from_epoch_curve_json(tmp_path, seed_curves):
    runs = _runs()
    rows = [
        {"set": "test", "view": "NC", "year": "all", "epoch": e, "AUC_PD_ap": 0.4 + e / 100}
        for e in (1, 2, 3, 4)
    ]
    path = tmp_path / "t6_seed1.json"
    path.write_text(json.dumps({"job": "t6_x_seed1", "rows": rows}))
    seed_curves.attach_test(runs, [str(path)])
    assert runs[0]["test"][4] == pytest.approx(0.44) and runs[1]["test"] == {}
    table = seed_curves.table(runs)
    assert len(table) == 8 and table[3]["train_val_gap"] == 0.04
    assert table[3]["test_AUCPR"] == pytest.approx(0.44) and table[7]["test_AUCPR"] is None


def test_figures(tmp_path, seed_curves):
    runs = _runs()
    runs[0]["test"] = {1: 0.4, 2: 0.45, 3: 0.5, 4: 0.52}
    seed_curves.plot_gap(runs, 0.05, "t", str(tmp_path / "gap.png"))
    seed_curves.plot_aucpr(runs, 0.05, "t", str(tmp_path / "aucpr.png"))
    assert os.path.getsize(tmp_path / "gap.png") > 0 and os.path.getsize(tmp_path / "aucpr.png") > 0
