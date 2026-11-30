import json
import os

import pytorch_lightning as pl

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
