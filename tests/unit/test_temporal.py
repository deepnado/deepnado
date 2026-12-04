"""Multi-frame loading and the CNN + transformer temporal model (temporal.fusion "attention")."""

import copy
import importlib.util
import os

import numpy as np
import pytest
import pytorch_lightning as pl
import torch

from deepnado.common.constants import ALL_VARIABLES
from deepnado.data import preprocess
from deepnado.data.cache import CachedTornadoDataset, build_prev_year, build_year
from deepnado.data.dataset import TornadoDataset
from deepnado.data.loader import TornadoDataLoader
from deepnado.models.baseline import TornadoLikelihood
from deepnado.models.temporal import AttentionFusion
from deepnado.trainer import (
    LightningWrapper,
    build_model,
    flatten_params,
    validate_log_config,
)
from tests.unit.test_cache import RADAR_VARS, _files
from tests.unit.test_trainer import RESOURCE_DIR, _load_config

FRAME_KEYS = list(ALL_VARIABLES) + ["range_folded_mask"]


def _temporal_config(n_frames=4, **temporal):
    config = _load_config()
    config.update(n_frames=n_frames, start_filters=8, temporal={"fusion": "attention", **temporal})
    return validate_log_config(config)


def _random_batch(b=2, t=4):
    d = {v: torch.randn(b, t, 2, 120, 240) for v in ALL_VARIABLES}
    d["range_folded_mask"] = torch.zeros(b, t, 2, 120, 240)
    d["coordinates"] = torch.rand(b, 2, 120, 240)
    return d


# --- model -----------------------------------------------------------------------------------


@pytest.mark.parametrize("t", [2, 4])
def test_attention_output_matches_baseline_map(t):
    model = AttentionFusion(n_frames=t, start_filters=8).eval()
    with torch.no_grad():
        out = model(_random_batch(t=t))
    assert out.shape == (2, 1, 8, 15)  # the baseline's likelihood map, so the trainer is unchanged
    assert not torch.allclose(out[0], out[1])


def test_attention_reads_earlier_frames_and_their_order():
    # At initialization the head is nearly flat (outputs move ~1e-7), so check gradients and
    # exact equality rather than allclose.
    model = AttentionFusion(n_frames=4, start_filters=8).eval()
    x = _random_batch()
    x["DBZ"].requires_grad_(True)
    model(x).sum().backward()
    grad = x["DBZ"].grad.abs().sum(dim=(0, 2, 3, 4))  # per frame
    assert (grad > 0).all(), grad  # every frame, the oldest included, reaches the output
    with torch.no_grad():
        ref = model(x)
        swapped = {k: (v[:, [1, 0, 2, 3]] if k in FRAME_KEYS else v) for k, v in x.items()}
        assert not torch.equal(model(swapped), ref)  # the time embedding tells frames apart


def test_attention_rejects_the_wrong_number_of_frames():
    model = AttentionFusion(n_frames=4, start_filters=8)
    with pytest.raises(ValueError, match="n_frames=4"):
        model(_random_batch(t=2))
    with pytest.raises(ValueError, match="attention_heads"):
        AttentionFusion(n_frames=4, start_filters=8, attention_heads=5)


def test_one_frame_builds_the_baseline_with_the_same_state_dict():
    config = _load_config()
    model = build_model(config)
    assert type(model) is TornadoLikelihood
    assert list(model.state_dict()) == list(TornadoLikelihood().state_dict())


def test_attention_shares_the_baseline_blocks():
    """The temporal model's CNN keys are the baseline's, plus the transformer's own."""
    model = build_model(_temporal_config())
    assert isinstance(model, AttentionFusion)
    base = set(TornadoLikelihood(start_filters=8).state_dict())
    extra = set(model.state_dict()) - base
    assert base <= set(model.state_dict())
    assert extra and all(k.startswith(("time_embedding", "transformer.")) for k in extra)


# --- config ----------------------------------------------------------------------------------


def test_temporal_defaults_are_filled_and_flattened():
    config = _temporal_config()
    assert config["temporal"] == {
        "fusion": "attention",
        "attention_layers": 2,
        "attention_heads": 4,
        "attention_dropout": 0.1,
    }
    flat = flatten_params(config)
    assert "temporal" not in flat
    assert flat["temporal.fusion"] == "attention" and flat["n_frames"] == 4


@pytest.mark.parametrize(
    "change, match",
    [
        ({"n_frames": 1}, "temporal block needs n_frames > 1"),
        ({"n_frames": 5}, "n_frames"),
        ({"temporal": None}, "needs a temporal block"),
        ({"temporal": {"attention_layers": 2}}, "needs a temporal block"),
        ({"temporal": {"fusion": "late"}}, "not implemented"),
        ({"temporal": {"fusion": "attention", "fusion_blocks": 3}}, "Unknown temporal keys"),
        ({"temporal": {"fusion": "attention", "attention_heads": 5}}, "divide"),
        ({"temporal": {"fusion": "attention", "attention_dropout": 1.0}}, "attention_dropout"),
        ({"accumulate_grad_batches": 0}, "accumulate_grad_batches"),
    ],
)
def test_validate_rejects_bad_temporal_configs(change, match):
    config = {**_load_config(), "n_frames": 4, "temporal": {"fusion": "attention"}, **change}
    if config["temporal"] is None:
        del config["temporal"]
    with pytest.raises(AssertionError, match=match):
        validate_log_config(config)


# --- data ------------------------------------------------------------------------------------


def test_loader_keeps_frames_and_the_last_frame_label():
    kw = dict(years=[2020], batch_size=4, workers=0, tilt_last=False)
    x1, y1 = next(iter(TornadoDataLoader().get_dataloader(RESOURCE_DIR, "test", **kw)))
    x4, y4 = next(iter(TornadoDataLoader().get_dataloader(RESOURCE_DIR, "test", n_frames=4, **kw)))
    for k in FRAME_KEYS:
        assert x4[k].shape == (4, 4, 2, 120, 240), k  # [batch, time, tilt, az, rng]
        torch.testing.assert_close(x4[k][:, -1], x1[k], equal_nan=True)
    assert x4["coordinates"].shape == (4, 2, 120, 240)  # one set for all frames
    assert torch.equal(y4, y1) and y4.shape == (4,)
    for k in ("category", "ef_number", "time", "az_lower"):
        assert torch.equal(x4[k], x1[k]), k


def test_azimuth_shift_moves_every_frame_alike(monkeypatch):
    monkeypatch.setattr(torch, "randint", lambda *a, **k: torch.tensor([2]))
    shape = (3, 2, 6, 4)  # time, tilt, az, rng
    d = {v: torch.arange(144, dtype=torch.float32).reshape(shape) for v in ALL_VARIABLES}
    d["range_folded_mask"] = torch.ones(shape)
    original = copy.deepcopy(d)
    out = preprocess.random_azimuth_shift(d, 3, tilt_last=False)
    for v in ALL_VARIABLES:
        assert torch.isnan(out[v][:, :, :2]).all()
        assert torch.equal(out[v][:, :, 2:], original[v][:, :, :4])


@pytest.fixture(scope="module")
def prev_cache(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("cache4"))
    build_year(RESOURCE_DIR, out, "test", 2020, workers=2)
    build_prev_year(RESOURCE_DIR, out, "test", 2020, workers=2)
    return out


@pytest.mark.parametrize("n_frames", [2, 4])
@pytest.mark.parametrize("tilt_last", [True, False])
def test_cached_frames_match_netcdf(prev_cache, n_frames, tilt_last):
    files = _files()
    reader = TornadoDataset(files, n_frames=n_frames, tilt_last=tilt_last)
    cached = CachedTornadoDataset(
        files, prev_cache, RESOURCE_DIR, tilt_last=tilt_last, n_frames=n_frames
    )
    for i in range(len(files)):
        a, b = reader[i], cached[i]
        assert a.keys() == b.keys()
        for k in a:
            assert a[k].dtype == b[k].dtype, k
            assert a[k].shape == b[k].shape, k
            if k in RADAR_VARS:
                np.testing.assert_array_equal(np.isnan(a[k]), np.isnan(b[k]), err_msg=k)
                np.testing.assert_allclose(a[k], b[k], rtol=1e-3, atol=1e-3, equal_nan=True)
            else:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_multi_frame_cache_needs_the_earlier_frames(tmp_path):
    build_year(RESOURCE_DIR, str(tmp_path), "test", 2020, workers=2)
    CachedTornadoDataset(_files(), str(tmp_path), RESOURCE_DIR)  # 1 frame still works
    with pytest.raises(FileNotFoundError, match="--frames 4"):
        CachedTornadoDataset(_files(), str(tmp_path), RESOURCE_DIR, n_frames=4)


# --- training --------------------------------------------------------------------------------


def test_fit_attention_with_accumulation(prev_cache):
    config = _temporal_config(n_frames=4, attention_layers=1)
    weights = {k: config[k] for k in ["wN", "w0", "w1", "w2", "wW"]}
    kw = dict(years=[2020], batch_size=2, workers=0, tilt_last=False, n_frames=4)
    train_loader = TornadoDataLoader().get_dataloader(
        RESOURCE_DIR, "test", weights=weights, az_shift=4, cache_dir=prev_cache, **kw
    )
    val_loader = TornadoDataLoader().get_dataloader(RESOURCE_DIR, "test", **kw)
    module = LightningWrapper(config)
    before = module.model.time_embedding.detach().clone()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        accumulate_grad_batches=2,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    assert trainer.state.finished and trainer.global_step == 1  # 2 batches, one update
    assert "val_AUCPR" in trainer.callback_metrics
    assert not torch.equal(module.model.time_embedding, before)
    assert module.hparams["temporal"]["fusion"] == "attention"


def test_compare_tornet_rebuilds_a_temporal_checkpoint(tmp_path):
    script = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "compare_tornet.py")
    spec = importlib.util.spec_from_file_location("compare_tornet_t", script)
    compare_tornet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_tornet)

    module = LightningWrapper(_temporal_config(n_frames=2))
    path = str(tmp_path / "t.ckpt")
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)
    model, width, n_frames = compare_tornet.load_model(path, "cpu")
    assert isinstance(model, AttentionFusion) and width == 8 and n_frames == 2

    x = _random_batch(t=4)
    two = compare_tornet.frames_for(x, 2, 4)
    one = compare_tornet.frames_for(x, 1, 4)
    assert two["DBZ"].shape == (2, 2, 2, 120, 240) and torch.equal(two["DBZ"], x["DBZ"][:, 2:])
    assert one["DBZ"].shape == (2, 2, 120, 240) and torch.equal(one["DBZ"], x["DBZ"][:, -1])
    with torch.no_grad():
        assert model(two).shape == (2, 1, 8, 15)
