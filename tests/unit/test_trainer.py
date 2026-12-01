import json
import os

import pytorch_lightning as pl
import pytest
import torch

from deepnado.data.loader import TornadoDataLoader
from deepnado.trainer import LightningWrapper, validate_log_config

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


def test_fit_with_final_batch_of_one():
    """4 sample files with batch_size=3 leaves a final batch of size 1, which must not
    lose its batch dimension in training or validation."""
    with open(EXAMPLE_CONFIG) as f:
        config = validate_log_config(json.load(f))
    weights = {k: config[k] for k in ["wN", "w0", "w1", "w2", "wW"]}

    loader = TornadoDataLoader()
    train_loader = loader.get_dataloader(
        RESOURCE_DIR,
        "test",
        years=[2020],
        batch_size=3,
        weights=weights,
        workers=0,
        tilt_last=False,
    )
    val_loader = loader.get_dataloader(
        RESOURCE_DIR, "test", years=[2020], batch_size=3, workers=0, tilt_last=False
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(
        LightningWrapper(config), train_dataloaders=train_loader, val_dataloaders=val_loader
    )

    assert trainer.state.finished
    assert "train_loss_epoch" in trainer.callback_metrics
    assert "val_loss" in trainer.callback_metrics
    for split in ("train", "val"):
        for name in (
            "AUC",
            "AUCPR",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "PosRate",
            "MeanProb",
        ):
            assert f"{split}_{name}" in trainer.callback_metrics, f"{split}_{name} not logged"
    # All 4 sample files are non-tornadic, so the positive rate must be exactly 0.
    assert trainer.callback_metrics["val_PosRate"].item() == 0.0


def _load_config():
    with open(EXAMPLE_CONFIG) as f:
        return validate_log_config(json.load(f))


def test_compute_loss_applies_sample_weights():
    module = LightningWrapper(_load_config())
    logits = torch.tensor([[-1.0, 1.0], [2.0, -2.0], [0.5, -0.5]])
    y = torch.tensor([0, 0, 1])
    w = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)  # loader yields float64 weights

    per_sample = torch.nn.functional.cross_entropy(logits, y, reduction="none")
    assert torch.isclose(module._compute_loss(logits, y), per_sample.mean())
    assert torch.isclose(module._compute_loss(logits, y, w), (per_sample * w.float()).mean())


def test_training_step_receives_config_weights():
    config = _load_config()
    config["wN"] = 3.0  # all 4 sample files are random nulls, so every weight must be wN
    weights = {k: config[k] for k in ["wN", "w0", "w1", "w2", "wW"]}
    train_loader = TornadoDataLoader().get_dataloader(
        RESOURCE_DIR,
        "test",
        years=[2020],
        batch_size=4,
        weights=weights,
        workers=0,
        tilt_last=False,
    )

    module = LightningWrapper(config)
    seen = []
    original = module._compute_loss

    def spy(logits, y, sample_weights=None):
        seen.append(sample_weights)
        return original(logits, y, sample_weights)

    module._compute_loss = spy
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
    )
    trainer.fit(module, train_dataloaders=train_loader)

    assert seen and all(w is not None for w in seen)
    assert torch.all(torch.cat(seen) == 3.0)


def test_lr_decays_exponentially_per_step():
    config = _load_config()
    config.update({"learning_rate": 1e-3, "lr_decay_rate": 0.5, "lr_decay_steps": 10})
    module = LightningWrapper(config)
    [optimizer], [sched] = module.configure_optimizers()
    assert sched["interval"] == "step"
    for _ in range(20):
        optimizer.step()
        sched["scheduler"].step()
    # 20 steps with decay_steps=10 and rate=0.5 -> 1e-3 * 0.5**2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2.5e-4)


def test_cosine_with_warmup_shape():
    from deepnado.trainer import cosine_with_warmup

    total, warmup = 100, 10
    lrs = [cosine_with_warmup(s, total, warmup) for s in range(total + 1)]
    assert lrs[0] == pytest.approx(0.1)  # first warmup step
    assert lrs[warmup - 1] == pytest.approx(1.0)  # warmup ends at the full LR
    assert lrs[warmup] == pytest.approx(1.0)
    assert lrs[55] == pytest.approx(0.5)  # half way through the cosine
    assert lrs[total] == pytest.approx(0.0)
    assert all(a >= b for a, b in zip(lrs[warmup:], lrs[warmup + 1 :]))  # monotone decay


def test_cosine_schedule_uses_run_length():
    config = _load_config()
    config.update({"lr_schedule": "cosine", "warmup_epochs": 1, "epochs": 4, "learning_rate": 1e-3})
    config = validate_log_config(config)
    module = LightningWrapper(config)
    train_loader = TornadoDataLoader().get_dataloader(
        RESOURCE_DIR, "test", years=[2020], batch_size=1, workers=0, tilt_last=False
    )  # 4 samples -> 4 steps/epoch, 16 steps in all, 4 of them warmup
    lrs = []

    class Spy(pl.Callback):
        def on_train_batch_start(self, trainer, *_):
            lrs.append(trainer.optimizers[0].param_groups[0]["lr"])

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=4,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
        callbacks=[Spy()],
    )
    trainer.fit(module, train_dataloaders=train_loader)
    assert isinstance(trainer.optimizers[0], torch.optim.AdamW)
    assert len(lrs) == 16
    assert lrs[0] == pytest.approx(2.5e-4) and lrs[3] == pytest.approx(1e-3)
    assert lrs[-1] < 1e-4


def test_start_filters_reaches_model():
    config = _load_config()
    config["start_filters"] = 8
    assert LightningWrapper(config).model.blk1.n_output_channels == 8


def test_validate_rejects_bad_schedule_settings():
    config = _load_config()
    with pytest.raises(AssertionError):
        validate_log_config({**config, "lr_schedule": "step"})
    with pytest.raises(AssertionError):
        validate_log_config({**config, "warmup_epochs": 1})  # warmup needs cosine
    with pytest.raises(AssertionError):
        validate_log_config({**config, "seed": "1"})
    cosine = {k: v for k, v in config.items() if not k.startswith("lr_decay")}
    validate_log_config({**cosine, "lr_schedule": "cosine", "seed": 7})


def test_train_loader_shuffles_only_when_asked():
    from torch.utils.data import RandomSampler, SequentialSampler

    loader = TornadoDataLoader()
    kw = dict(years=[2020], batch_size=2, workers=0, tilt_last=False)
    assert isinstance(
        loader.get_dataloader(RESOURCE_DIR, "test", shuffle=True, **kw).sampler, RandomSampler
    )
    assert isinstance(loader.get_dataloader(RESOURCE_DIR, "test", **kw).sampler, SequentialSampler)


def test_dropout_reaches_model():
    config = _load_config()
    config["dropout"] = 0.3
    model = LightningWrapper(validate_log_config(config)).model
    assert model.blk1.drop.p == 0.3 and model.blk4.drop.p == 0.3
