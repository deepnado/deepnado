import numpy as np
import pytest
import torch

from deepnado import visuals


def _rgb(fig):
    a = visuals.figure_to_array(fig)
    assert a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8
    return a


@pytest.fixture
def predictions():
    rng = np.random.default_rng(0)
    n = 500
    category = rng.choice([0, 1, 2], size=n, p=[0.1, 0.6, 0.3])
    labels = (category == 0).astype(np.int64)
    ef = np.where(labels == 1, rng.integers(0, 4, size=n), -1)
    probs = np.clip(0.6 * labels + rng.normal(0.2, 0.15, size=n), 0, 1).astype(np.float32)
    return probs, labels, category, ef


def test_charts_render(predictions):
    probs, labels, category, ef = predictions
    _rgb(visuals.plot_pr_roc(probs, labels))
    _rgb(visuals.plot_score_histograms(probs, category))
    _rgb(visuals.plot_recall_by_ef(probs, ef))
    _rgb(visuals.plot_calibration(probs, labels))
    _rgb(visuals.plot_confusion(probs, labels))


def test_charts_handle_a_single_class():
    """Small validation sets (like the bundled sample data) can have no tornadoes."""
    probs = np.array([0.1, 0.2, 0.7], dtype=np.float32)
    labels = np.zeros(3, dtype=np.int64)
    _rgb(visuals.plot_pr_roc(probs, labels))
    _rgb(visuals.plot_recall_by_ef(probs, np.full(3, -1)))
    _rgb(visuals.plot_calibration(probs, labels))
    _rgb(visuals.plot_samples([], "empty"))


def test_plot_samples_with_nans_and_a_wedge_across_north():
    dbz = np.full((120, 240), np.nan, dtype=np.float32)
    dbz[40:80, 100:150] = 45.0
    sample = {
        "DBZ": dbz,
        "VEL": np.zeros((120, 240), dtype=np.float32),
        "likelihood": np.random.default_rng(0).random((8, 15)),
        "az_lower": 330.0,
        "az_upper": 30.0,
        "rng_lower": 20000.0,
        "rng_upper": 80000.0,
        "caption": visuals.caption(0, 2, 1, 0.91),
    }
    _rgb(visuals.plot_samples([sample, sample], "test"))
    assert visuals.caption(1, -1, 0, 0.05) == "NUL, no tornado, label=0, P=0.05"


def _candidates(scores):
    n = len(scores)
    d = {
        "DBZ": torch.zeros(n, 4, 6),
        "VEL": torch.zeros(n, 4, 6),
        "maps": torch.zeros(n, 2, 3),
        "prob": torch.tensor(scores, dtype=torch.float32),
        "label": torch.zeros(n, dtype=torch.long),
        "score": torch.tensor(scores, dtype=torch.float32),
    }
    for k in visuals.META_KEYS:
        d[k] = torch.zeros(n, dtype=torch.float64)
    return d


def test_top_k_and_padding_keep_the_worst():
    merged = visuals._top_k(
        visuals._concat(_candidates([0.2, 0.9]), _candidates([0.5, 0.95, 0.1])), 3
    )
    assert merged["score"].tolist() == pytest.approx([0.95, 0.9, 0.5])

    shapes = {k: v.shape[1:] for k, v in _candidates([0.0]).items() if k != "score"}
    padded = visuals._pad_to_k(_candidates([0.7]), 4, shapes)
    assert padded["DBZ"].shape == (4, 4, 6) and padded["score"][1:].isinf().all()
    assert visuals._top_k(padded, 4)["score"].tolist() == pytest.approx([0.7])

    # A rank that saw no candidates still contributes correctly shaped padding.
    empty = visuals._pad_to_k(None, 2, shapes)
    assert empty["maps"].shape == (2, 2, 3) and len(visuals._top_k(empty, 2)["score"]) == 0
