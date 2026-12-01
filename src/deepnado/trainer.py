import pytorch_lightning as pl
import functools
import json
import math
import os
import torch
from torch import optim, nn
from deepnado.data.loader import TornadoDataLoader
from torch.optim.lr_scheduler import LambdaLR
import torch.nn.functional as F
from torchmetrics import (
    MeanMetric,
    MetricCollection,
    Metric,
    Precision,
    Recall,
    ConfusionMatrix,
)
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
)


from deepnado.models.baseline import TornadoLikelihood
from deepnado.visuals import MlflowVisuals


class _MeanOf(MeanMetric):
    """Mean of either the predictions or the targets passed to update(preds, target)."""

    def __init__(self, which):
        super().__init__()
        self.which = which

    def update(self, preds, target):
        super().update((preds if self.which == "preds" else target).float())


# Custom wrapper to handle logits
class FromLogitsMetric(Metric):
    def __init__(self, base_metric, from_logits=True):
        super().__init__()
        self.metric = base_metric
        self.from_logits = from_logits

    def update(self, y_pred, y_true):
        if self.from_logits:
            y_pred = torch.sigmoid(y_pred)
        self.metric.update(y_pred, y_true)

    def compute(self):
        return self.metric.compute()

    def reset(self):
        self.metric.reset()


# Define F1Score
class F1Score(Metric):
    def __init__(self, from_logits=True):
        super().__init__()
        self.precision = FromLogitsMetric(Precision(task="binary"), from_logits)
        self.recall = FromLogitsMetric(Recall(task="binary"), from_logits)

    def update(self, y_pred, y_true):
        self.precision.update(y_pred, y_true)
        self.recall.update(y_pred, y_true)

    def compute(self):
        precision = self.precision.compute()
        recall = self.recall.compute()
        return 2 * (precision * recall) / (precision + recall + 1e-7)

    def reset(self):
        self.precision.reset()
        self.recall.reset()


class ConfusionMatrixMetrics(Metric):
    def __init__(self, task="binary", threshold=0.5):
        super().__init__()
        self.threshold = threshold
        self.conf_matrix = ConfusionMatrix(task=task)

    def update(self, y_pred, y_true):
        # Apply threshold if using probabilities/logits
        y_pred_binary = (y_pred >= self.threshold).int()
        self.conf_matrix.update(y_pred_binary, y_true)

    def compute(self):
        conf_matrix = self.conf_matrix.compute()
        tn, fp, fn, tp = conf_matrix.ravel()  # Unpack the confusion matrix
        return {
            "TruePositives": tp.item(),
            "FalsePositives": fp.item(),
            "TrueNegatives": tn.item(),
            "FalseNegatives": fn.item(),
        }

    def reset(self):
        self.conf_matrix.reset()


class LightningWrapper(pl.LightningModule):
    """
    Fits tornado classifier
    """

    def __init__(self, config):
        super().__init__()
        self.model = None
        if config["model"] == "baseline":
            self.model = TornadoLikelihood(
                start_filters=config.get("start_filters", 64),
                drop_rate=config.get("dropout", 0.1),
            )
        self.lr = config["learning_rate"]
        self.label_smoothing = config["label_smooth"]
        self.weight_decay = config["weight_decay"]
        self.lr_schedule = config.get("lr_schedule", "exponential")
        self.warmup_epochs = config.get("warmup_epochs", 0)
        self.lr_decay_rate = config.get("lr_decay_rate")
        self.lr_decay_steps = config.get("lr_decay_steps")
        if config["loss"] == "cce":
            # Per-sample losses (reduction="none") so the w* sample weights can be applied.
            self.loss = nn.CrossEntropyLoss(
                label_smoothing=config["label_smooth"], reduction="none"
            )
        elif config["loss"] == "hinge":
            self.loss = (
                nn.HingeEmbeddingLoss()
            )  # probably need to convert labels to -1, 1 if using this?
        elif config["loss"] == "mae":
            self.loss = nn.L1Loss()
        # Binary metrics on the tornado probability p = softmax([-z, z])[:, 1]. They are logged
        # as Metric objects, so Lightning computes them over the whole epoch and syncs them
        # across DDP ranks (instead of averaging per-batch values, which is wrong for AUC).
        metrics = MetricCollection(
            {
                "AUC": BinaryAUROC(),
                "AUCPR": BinaryAveragePrecision(),
                "Accuracy": BinaryAccuracy(),
                "Precision": BinaryPrecision(),
                "Recall": BinaryRecall(),
                "F1": BinaryF1Score(),
                # Diagnostics: how often tornadoes occur vs. how often the model predicts them.
                "PosRate": _MeanOf("target"),
                "MeanProb": _MeanOf("preds"),
            },
            compute_groups=False,
        )
        self.train_metrics = metrics.clone(prefix="train_")
        self.valid_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")

    def forward(self, batch):
        return self.model(batch)

    def _compute_loss(self, logits, y, sample_weights=None):
        """
        Mean loss over the batch. With sample_weights this is mean(w * loss), matching Keras
        sample_weight semantics used by the TorNet baseline.
        """
        loss = self.loss(logits, y)
        if loss.dim() == 0:  # hinge/mae reduce internally and cannot take per-sample weights
            if sample_weights is not None:
                raise ValueError("Sample weights (w*) are only supported with the 'cce' loss.")
            return loss
        if sample_weights is not None:
            loss = loss * sample_weights.reshape(-1).to(loss.dtype)
        return loss.mean()

    def training_step(self, batch, _):
        # With weights in the config the loader yields (x, y, w), otherwise (x, y).
        sample_weights = batch[2] if len(batch) > 2 else None
        batch = batch[0]
        y = batch.pop("label").reshape(-1)  # [batch]
        logits = self.model(batch)  # [batch,1,L,W]
        logits = F.max_pool2d(logits, kernel_size=logits.size()[2:])  # [batch,1,1,1]
        logits = torch.cat((-logits, logits), axis=1)  # [batch,2,1,1]
        # flatten (not squeeze) so a final batch of size 1 keeps its batch dim
        logits = torch.flatten(logits, start_dim=1)  # [batch,2] for binary classification
        loss = self._compute_loss(logits, y, sample_weights)

        # Logging..
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        if self.train_metrics:
            self._log_metrics(self.train_metrics, y, logits)
        return loss

    def validation_step(self, batch, _):
        y, logits, loss, maps = self._shared_eval(batch[0])

        # Logging..
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        if self.valid_metrics:
            self._log_metrics(self.valid_metrics, y, logits)
        return self._eval_outputs(loss, logits, maps)

    def test_step(self, batch, _):
        y, logits, loss, maps = self._shared_eval(batch[0])

        # Logging..
        self.log(
            "test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        if self.test_metrics:
            self._log_metrics(self.test_metrics, y, logits)
        return self._eval_outputs(loss, logits, maps)

    def _shared_eval(self, batch):
        y = batch["label"].reshape(-1)  # [batch]
        maps = self.model(batch)  # [batch,1,L,W] likelihood map
        logits = F.max_pool2d(maps, kernel_size=maps.size()[2:])  # [batch,1,1,1]
        logits = torch.cat((-logits, logits), axis=1)  # [batch,2,1,1]
        # flatten (not squeeze) so a final batch of size 1 keeps its batch dim
        logits = torch.flatten(logits, start_dim=1)  # [batch,2] for binary classification
        loss = self._compute_loss(logits, y)  # validation/test loss is unweighted
        return y, logits, loss, maps

    @staticmethod
    def _eval_outputs(loss, logits, maps):
        # Per-sample outputs for the MlflowVisuals callback (charts and radar images).
        probs = torch.softmax(logits.detach(), dim=1)[:, 1]  # P(tornado), [batch]
        return {"loss": loss, "probs": probs, "maps": maps.detach()}

    def _log_metrics(self, metrics, y, logits):
        probs = torch.softmax(logits.detach(), dim=1)[:, 1]  # P(tornado), [batch]
        metrics.update(probs, y.int())
        # Logging the Metric objects (not values) makes Lightning compute them once per epoch
        # over all samples and sync them across ranks itself, so sync_dist is not needed.
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=False, logger=True)

    def configure_optimizers(self):
        # AdamW: weight decay is applied to the weights directly ("decoupled"), rather than added
        # to the gradient as an L2 penalty that Adam's per-weight step sizes would then rescale.
        optimizer = optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        if self.lr_schedule == "cosine":
            # Linear warmup over warmup_epochs, then a half cosine down to 0 at the last step.
            # estimated_stepping_batches is the whole run's optimizer steps on this rank, which
            # under DDP is the same on every rank.
            total = max(int(self.trainer.estimated_stepping_batches), 1)
            warmup = int(round(self.warmup_epochs * total / max(self.trainer.max_epochs, 1)))
            lr_lambda = functools.partial(
                cosine_with_warmup, total_steps=total, warmup_steps=warmup
            )
        else:
            # Exponential decay per optimizer step: lr * rate**(step / lr_decay_steps), i.e. Keras
            # ExponentialDecay(staircase=False) as in the TorNet baseline.
            lr_lambda = functools.partial(
                exponential_decay, rate=self.lr_decay_rate, decay_steps=self.lr_decay_steps
            )
        scheduler = {
            "scheduler": LambdaLR(optimizer, lr_lambda=lr_lambda),
            "interval": "step",
            "frequency": 1,
        }
        return [optimizer], [scheduler]


def exponential_decay(step, rate, decay_steps):
    """LR multiplier rate**(step / decay_steps) (Keras ExponentialDecay, staircase=False)."""
    return rate ** (step / decay_steps)


def cosine_with_warmup(step, total_steps, warmup_steps):
    """
    LR multiplier: rises linearly from 1/warmup_steps to 1 over the first warmup_steps steps, then
    follows a half cosine from 1 down to 0 at total_steps.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def validate_log_config(config):
    """
    Asserts that the config has reasonable things in it.
    """
    model_options = ["baseline"]
    loss_options = ["cce", "hinge", "mae"]
    head_options = ["maxpool"]
    assert (
        config["model"] in model_options
    ), f'Unknown model type {config["model"]}. Allowed options are {model_options}'
    assert config["batch_size"] >= 1 and config["batch_size"] <= 2048
    assert isinstance(config["train_years"], list) and all(
        isinstance(item, int) for item in config["train_years"]
    )
    val_fraction = config.get("val_fraction", 0.0)
    assert (
        isinstance(val_fraction, (int, float)) and 0 <= val_fraction < 1
    ), "val_fraction must be in [0, 1). 0 (or omitted) validates on the test split's val_years."
    if val_fraction == 0:
        assert isinstance(config.get("val_years"), list) and all(
            isinstance(item, int) for item in config["val_years"]
        ), "val_years must be a list of years (or set val_fraction to validate on train data)."
    test_years = config.get("test_years")
    assert test_years is None or (
        isinstance(test_years, list) and test_years and all(isinstance(y, int) for y in test_years)
    ), "test_years must be a non-empty list of years (or omitted to skip the final test)."
    assert 1e-10 <= config["learning_rate"] <= 5.0
    assert (
        config["loss"] in loss_options
    ), f'Unknown loss type {config["loss"]}. Allowed options are {loss_options}'
    assert (
        config["head"] in head_options
    ), f'Unknown head type {config["head"]}. Allowed options are {head_options}'
    assert (
        isinstance(config["job_name"], str) and not config["job_name"].strip() == ""
    ), "Please provide a valid string experiment name."
    assert isinstance(config["devices"], int) or isinstance(
        config["devices"], list
    ), "Please specify devices as -1 for default or device IDs like [0, 1, 2]"
    tracking_uri = config.get("mlflow_tracking_uri")
    assert tracking_uri is None or (
        isinstance(tracking_uri, str) and tracking_uri.strip() != ""
    ), "mlflow_tracking_uri must be a non-empty string (or omitted to use the MLflow default)."
    cache_dir = config.get("cache_dir")
    assert cache_dir is None or (
        isinstance(cache_dir, str) and cache_dir.strip() != ""
    ), "cache_dir must be a non-empty string (or omitted to read the .nc files directly)."
    s3_endpoint = config.get("mlflow_s3_endpoint_url")
    assert s3_endpoint is None or (
        isinstance(s3_endpoint, str) and s3_endpoint.strip() != ""
    ), "mlflow_s3_endpoint_url must be a non-empty string (or omitted)."
    for key in ("log_visuals", "mlflow_log_checkpoints"):
        assert isinstance(config.get(key, True), bool), f"{key} must be true or false."
    lr_schedule = config.get("lr_schedule", "exponential")
    assert lr_schedule in LR_SCHEDULES, f"lr_schedule must be one of {LR_SCHEDULES}"
    if lr_schedule == "exponential":
        assert config["lr_decay_steps"] > 0 and 0 < config["lr_decay_rate"] <= 1
    warmup_epochs = config.get("warmup_epochs", 0)
    assert (
        isinstance(warmup_epochs, (int, float)) and 0 <= warmup_epochs < config["epochs"]
    ), "warmup_epochs must be >= 0 and less than epochs."
    assert lr_schedule == "cosine" or warmup_epochs == 0, "warmup_epochs needs lr_schedule cosine."
    seed = config.get("seed")
    assert seed is None or (
        isinstance(seed, int) and not isinstance(seed, bool)
    ), "seed must be an integer (or omitted for an unseeded run)."
    dropout = config.get("dropout", 0.1)
    assert isinstance(dropout, (int, float)) and 0 <= dropout < 1, "dropout must be in [0, 1)."
    az_shift = config.get("augment_az_shift", 0)
    assert (
        isinstance(az_shift, int) and 0 <= az_shift < 60
    ), "augment_az_shift must be an integer number of azimuth bins in [0, 60)."
    start_filters = config.get("start_filters", 64)
    assert isinstance(start_filters, int) and start_filters >= 1, "start_filters must be >= 1."
    return config


LR_SCHEDULES = ["exponential", "cosine"]


CHECKPOINT_METRIC = "val_AUCPR"


def best_checkpoint_callback(dirpath=None):
    """
    Keeps the epoch with the best val_AUCPR plus the last epoch (last.ckpt, for resuming).
    AUCPR rather than AUC because tornadoes are ~6% of samples: AUCPR tracks how well the rare
    positives are found, while AUC can look good with poor precision.
    """
    return pl.callbacks.ModelCheckpoint(
        dirpath=dirpath,
        monitor=CHECKPOINT_METRIC,
        mode="max",
        save_top_k=1,
        save_last=True,
        filename="best-epoch{epoch:02d}-" + CHECKPOINT_METRIC + "{" + CHECKPOINT_METRIC + ":.4f}",
        auto_insert_metric_name=False,
    )


def train(logger, data_root, training_config):
    logger.debug("Training model...")
    logger.debug(f"Data root is configured to be {data_root}")
    logger.debug(f"Training config path is: {training_config}")
    # Read the config file
    with open(training_config) as f:
        config = validate_log_config(json.load(f))
    if config.get("seed") is not None:
        # Seeds Python, NumPy and torch in every process, and the data loader workers. It also sets
        # PL_GLOBAL_SEED, which Lightning's DistributedSampler uses for its per-epoch shuffle.
        # cuDNN kernels are still nondeterministic, so seeded runs are close, not bit-identical.
        pl.seed_everything(config["seed"], workers=True)
    if config.get("mlflow_s3_endpoint_url"):
        # Where MLflow uploads artifacts (images, checkpoints) when its artifact store is S3 or
        # MinIO. An existing environment variable wins. Credentials come from ~/.aws/credentials
        # or AWS_* variables, never from the config. DDP worker processes inherit the variable.
        os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", config["mlflow_s3_endpoint_url"])

    # Make the dataset and data loader
    logger.debug("Instantiating data loaders")
    weights = {
        "wN": config["wN"],
        "w0": config["w0"],
        "w1": config["w1"],
        "w2": config["w2"],
        "wW": config["wW"],
    }
    common = dict(
        batch_size=config["batch_size"],
        workers=config["nworkers"],
        tilt_last=False,  # the model expects [batch, tilt, az, rng]
        cache_dir=config.get("cache_dir"),
    )
    val_fraction = config.get("val_fraction", 0.0)
    if val_fraction > 0:
        # Validate on held-out storm episodes from the train split, leaving the test split
        # untouched for the final, unbiased test_* scores.
        logger.debug(f"Holding out {val_fraction:.0%} of train-split episodes for validation")
        split = dict(holdout_fraction=val_fraction)
        train_loader = TornadoDataLoader().get_dataloader(
            data_root,
            "train",
            config["train_years"],
            weights=weights,
            shuffle=True,  # reshuffle every epoch (the val and test loaders keep a fixed order)
            az_shift=config.get("augment_az_shift", 0),  # augmentation: training data only
            subset="fit",
            **split,
            **common,
        )
        val_loader = TornadoDataLoader().get_dataloader(
            data_root, "train", config["train_years"], subset="holdout", **split, **common
        )
    else:
        # Legacy behaviour: validate on the test split. Choosing the best epoch on it makes the
        # val_* (and any test_* on the same years) scores optimistic.
        train_loader = TornadoDataLoader().get_dataloader(
            data_root,
            "train",
            config["train_years"],
            weights=weights,
            shuffle=True,
            az_shift=config.get("augment_az_shift", 0),
            **common,
        )
        val_loader = TornadoDataLoader().get_dataloader(
            data_root, "test", config["val_years"], **common
        )
    test_loader = None
    if config.get("test_years"):
        test_loader = TornadoDataLoader().get_dataloader(
            data_root, "test", config["test_years"], **common
        )

    # Instantiate Model
    logger.debug("Instantiating model")
    model = LightningWrapper(config)

    # Instantiate Pytorch lightning trainer
    logger.debug("Beginning training")
    mlflow_logger = pl.loggers.MLFlowLogger(
        experiment_name=config["mlflow_name"],
        run_name=config["job_name"],
        # None falls back to $MLFLOW_TRACKING_URI, or a local ./mlruns directory if unset.
        tracking_uri=config.get("mlflow_tracking_uri"),
        # True uploads the best and last checkpoints as run artifacts when training ends.
        log_model=config.get("mlflow_log_checkpoints", True),
    )
    mlflow_logger.log_hyperparams(config)
    # <log_dir>/<job_name>/<MLflow run id>/checkpoints. Only rank 0 has the run id; Lightning
    # broadcasts rank 0's dirpath to the other ranks in ModelCheckpoint.setup.
    checkpoint = best_checkpoint_callback(
        os.path.join(
            config["log_dir"], config["job_name"], str(mlflow_logger.run_id), "checkpoints"
        )
    )
    callbacks = [pl.callbacks.LearningRateMonitor(logging_interval="epoch"), checkpoint]
    if config.get("log_visuals", True):
        callbacks.append(MlflowVisuals(mlflow_logger, gallery_dataset=val_loader.dataset))
    trainer = pl.Trainer(
        logger=[mlflow_logger],
        callbacks=callbacks,
        accelerator="auto",
        devices=config["devices"],
        num_sanity_val_steps=0,
        max_epochs=config["epochs"],
    )

    # Train the model
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    logger.debug("Completed Training.")
    logger.debug(
        f"Best checkpoint: {checkpoint.best_model_path} "
        f"({CHECKPOINT_METRIC}={checkpoint.best_model_score})"
    )
    if trainer.is_global_zero and checkpoint.best_model_score is not None:
        run_id = mlflow_logger.run_id
        mlflow_logger.experiment.set_tag(run_id, "best_checkpoint", checkpoint.best_model_path)
        mlflow_logger.experiment.log_metric(
            run_id, f"best_{CHECKPOINT_METRIC}", float(checkpoint.best_model_score)
        )

    if test_loader is not None:
        # Score the best epoch (not the last one) on the test split; logs test_* metrics.
        logger.debug(f"Testing best checkpoint on test split, years {config['test_years']}")
        trainer.test(model, dataloaders=test_loader, ckpt_path="best")
