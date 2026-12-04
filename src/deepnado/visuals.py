"""
Charts and radar images logged to MLflow during training.

At the end of every validation epoch (and once after the final test pass) MlflowVisuals logs,
with the epoch as the MLflow step so the UI can scrub through them:

    <prefix>_pr_roc          precision-recall and ROC curves
    <prefix>_score_hist      P(tornado) histograms for TOR / WRN / NUL samples
    <prefix>_recall_by_ef    recall at 0.5 for each EF rating
    <prefix>_calibration     predicted probability vs. observed tornado rate
    <prefix>_confusion       confusion matrix at 0.5
    <prefix>_false_alarms    highest-scoring non-tornadic samples (reflectivity, velocity, map)
    <prefix>_misses          lowest-scoring tornadic samples
    val_gallery              the same few validation samples every epoch

Charts are drawn with matplotlib's object API (no pyplot), so no display or backend is needed.
Only global rank 0 draws and uploads; every rank takes part in the all_gather calls.
"""

from typing import Dict, List, Optional

import numpy as np
import pytorch_lightning as pl
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from torchmetrics.functional.classification import (
    binary_auroc,
    binary_average_precision,
    binary_precision_recall_curve,
    binary_roc,
)

from deepnado.plotting.legacy import get_cmap

CATEGORY_NAMES = {0: "TOR", 1: "NUL", 2: "WRN"}
THRESHOLD = 0.5
META_KEYS = ["az_lower", "az_upper", "rng_lower", "rng_upper", "category", "ef_number"]


def figure_to_array(fig: Figure) -> np.ndarray:
    """Render a matplotlib Figure to an RGB uint8 array [H, W, 3]."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def _no_data(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


# --- charts -----------------------------------------------------------------------------------


def plot_pr_roc(probs: np.ndarray, labels: np.ndarray) -> Figure:
    fig = Figure(figsize=(10, 4.5), dpi=100, layout="constrained")
    ax_pr, ax_roc = fig.subplots(1, 2)
    p = torch.as_tensor(probs, dtype=torch.float32)
    y = torch.as_tensor(labels).int()
    if len(y) == 0 or y.min() == y.max():
        _no_data(ax_pr, "needs both tornadic and\nnon-tornadic samples")
        _no_data(ax_roc, "needs both tornadic and\nnon-tornadic samples")
        return fig

    precision, recall, _ = binary_precision_recall_curve(p, y)
    ap = binary_average_precision(p, y).item()
    pos_rate = y.float().mean().item()
    ax_pr.plot(recall.numpy(), precision.numpy(), lw=2, label=f"AUCPR = {ap:.3f}")
    ax_pr.axhline(pos_rate, ls="--", color="gray", label=f"chance = {pos_rate:.3f}")
    ax_pr.set(xlabel="Recall (probability of detection)", ylabel="Precision", xlim=(0, 1))
    ax_pr.set(ylim=(0, 1.02), title="Precision-recall")
    ax_pr.legend(loc="upper right")

    fpr, tpr, _ = binary_roc(p, y)
    auc = binary_auroc(p, y).item()
    ax_roc.plot(fpr.numpy(), tpr.numpy(), lw=2, label=f"AUC = {auc:.3f}")
    ax_roc.plot([0, 1], [0, 1], ls="--", color="gray", label="chance")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax_roc.set(xlim=(0, 1), ylim=(0, 1.02))
    ax_roc.legend(loc="lower right")
    return fig


def plot_score_histograms(probs: np.ndarray, category: np.ndarray) -> Figure:
    fig = Figure(figsize=(7, 4.5), dpi=100, layout="constrained")
    ax = fig.subplots()
    bins = np.linspace(0, 1, 41)
    for code in (1, 2, 0):  # NUL, WRN, TOR
        sel = category == code
        if sel.any():
            ax.hist(
                probs[sel],
                bins=bins,
                density=True,
                histtype="step",
                lw=2,
                label=f"{CATEGORY_NAMES[code]} (n={int(sel.sum())})",
            )
    ax.axvline(THRESHOLD, ls="--", color="gray")
    ax.set_yscale("log")
    ax.set(xlabel="Predicted P(tornado)", ylabel="Density (log)", xlim=(0, 1))
    ax.set_title("Score distribution by sample type")
    ax.legend()
    return fig


def plot_recall_by_ef(probs: np.ndarray, ef: np.ndarray) -> Figure:
    fig = Figure(figsize=(7, 4.5), dpi=100, layout="constrained")
    ax = fig.subplots()
    levels = [k for k in range(6) if (ef == k).any()]
    if not levels:
        _no_data(ax, "no tornadic samples")
        return fig
    recall = [float((probs[ef == k] >= THRESHOLD).mean()) for k in levels]
    counts = [int((ef == k).sum()) for k in levels]
    bars = ax.bar([f"EF{k}" for k in levels], recall, color="tab:red")
    for b, n in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"n={n}", ha="center")
    ax.set(ylim=(0, 1.1), ylabel=f"Recall at P ≥ {THRESHOLD}", title="Detection rate by EF rating")
    return fig


def plot_calibration(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Figure:
    fig = Figure(figsize=(6, 5), dpi=100, layout="constrained")
    ax = fig.subplots()
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(probs, edges) - 1, 0, n_bins - 1)
    mean_pred, observed, counts = [], [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            mean_pred.append(probs[sel].mean())
            observed.append(labels[sel].mean())
            counts.append(int(sel.sum()))
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="perfectly calibrated")
    if counts:
        ax.plot(mean_pred, observed, "o-", lw=2, label="model")
        for x, y, n in zip(mean_pred, observed, counts):
            ax.annotate(f"{n}", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set(xlabel="Mean predicted P(tornado)", ylabel="Observed tornado rate")
    ax.set(xlim=(0, 1), ylim=(0, 1), title="Calibration (labels: samples per bin)")
    ax.legend(loc="upper left")
    return fig


def plot_confusion(probs: np.ndarray, labels: np.ndarray) -> Figure:
    fig = Figure(figsize=(5, 4.5), dpi=100, layout="constrained")
    ax = fig.subplots()
    pred = probs >= THRESHOLD
    actual = labels.astype(bool)
    cells = np.array(
        [
            [(actual & pred).sum(), (actual & ~pred).sum()],
            [(~actual & pred).sum(), (~actual & ~pred).sum()],
        ]
    )
    names = [["Hit (TP)", "Miss (FN)"], ["False alarm (FP)", "Correct null (TN)"]]
    ax.imshow(np.log1p(cells), cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{cells[i, j]:,}", ha="center", va="center")
    ax.set_xticks([0, 1], ["Predicted: tornado", "Predicted: none"])
    ax.set_yticks([0, 1], ["Actual: tornado", "Actual: none"])
    ax.set_title(f"Confusion matrix at P ≥ {THRESHOLD}")
    return fig


# --- radar images -----------------------------------------------------------------------------


def _polar_panel(ax, values, az_lo, az_hi, rng_lo, rng_hi, cmap, norm, title):
    """Draw [az, rng] values on a compass-oriented polar wedge; range in km from the radar."""
    if az_hi < az_lo:  # wedge crosses north
        az_hi += 360.0
    na, nr = values.shape
    theta = np.deg2rad(np.linspace(az_lo, az_hi, na + 1))
    rmin, rmax = rng_lo / 1e3, rng_hi / 1e3
    r = np.linspace(0, rmax - rmin, nr + 1)  # plotted from the patch's inner edge...
    R, T = np.meshgrid(r, theta)
    im = ax.pcolormesh(T, R, np.ma.masked_invalid(values), cmap=cmap, norm=norm, shading="flat")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rorigin(-rmin)  # ...with the origin shifted so the geometry matches the true range
    ax.set_thetalim(theta[0], theta[-1])
    ax.set_rlim(0, rmax - rmin)
    ticks = np.linspace(0, rmax - rmin, 4)
    ax.set_rgrids(ticks, labels=[f"{t + rmin:.0f}" for t in ticks], fontsize=7)
    ax.set_xticklabels([])
    ax.grid(False)
    ax.set_title(title, fontsize=9)
    return im


def plot_samples(samples: List[Dict], title: str) -> Figure:
    """
    One row per sample: lowest-tilt reflectivity, lowest-tilt velocity, and the model's
    per-cell tornado probability. Each sample is a dict with DBZ and VEL [az, rng],
    likelihood [h, w] (probabilities), az_lower/az_upper (deg), rng_lower/rng_upper (m),
    and a caption.

    The likelihood colour scale runs from each sample's own minimum to maximum, so it shows
    where the model looks even while all probabilities are low; the colorbar keeps the real
    values.
    """
    n = max(len(samples), 1)
    fig = Figure(figsize=(12, 2.8 * n + 0.5), dpi=90, layout="constrained")
    fig.suptitle(title)
    if not samples:
        _no_data(fig.add_subplot(), "no samples")
        return fig
    dbz_cmap, dbz_norm = get_cmap("DBZ")
    vel_cmap, vel_norm = get_cmap("VEL")
    panels = [
        ("DBZ", dbz_cmap, dbz_norm, "Reflectivity (dBZ)"),
        ("VEL", vel_cmap, vel_norm, "Velocity (m/s)"),
        ("likelihood", "magma", None, "Model P(tornado) per cell (own scale)"),
    ]
    for i, s in enumerate(samples):
        lk = np.asarray(s["likelihood"], dtype=np.float32)
        lk_norm = Normalize(float(lk.min()), max(float(lk.max()), float(lk.min()) + 1e-3))
        for j, (key, cmap, norm, label) in enumerate(panels):
            norm = lk_norm if key == "likelihood" else norm
            ax = fig.add_subplot(n, 3, 3 * i + j + 1, projection="polar")
            im = _polar_panel(
                ax,
                np.asarray(s[key], dtype=np.float32),
                float(s["az_lower"]),
                float(s["az_upper"]),
                float(s["rng_lower"]),
                float(s["rng_upper"]),
                cmap,
                norm,
                f"{s['caption']}\n{label}" if j == 0 else label,
            )
            fig.colorbar(im, ax=ax, shrink=0.7, pad=0.08)
    return fig


def caption(category: int, ef: int, label: int, prob: float) -> str:
    ef_text = f"EF{ef}" if ef >= 0 else "no tornado"
    return f"{CATEGORY_NAMES.get(category, '?')}, {ef_text}, label={label}, P={prob:.2f}"


# --- Lightning callback -----------------------------------------------------------------------


class MlflowVisuals(pl.Callback):
    """
    Collects per-sample predictions during validation/test and logs charts and radar images to
    the MLflow run of `mlflow_logger`. Needs validation_step/test_step to return a dict with
    "probs" [B] and "maps" [B, 1, h, w] (see LightningWrapper._shared_eval).
    """

    def __init__(
        self,
        mlflow_logger,
        gallery_dataset=None,
        gallery_per_category: int = 2,
        n_worst: int = 4,
        max_gallery_scan: int = 2000,
    ):
        super().__init__()
        self.mlflow_logger = mlflow_logger
        self.gallery_dataset = gallery_dataset
        self.gallery_per_category = gallery_per_category
        self.n_worst = n_worst
        self.max_gallery_scan = max_gallery_scan
        self._gallery: Optional[List[Dict]] = None
        self._reset()

    # collection

    def _reset(self):
        self._probs, self._labels, self._category, self._ef = [], [], [], []
        self._worst = {"false_alarms": None, "misses": None}
        self._shapes = None

    def on_validation_epoch_start(self, trainer, pl_module):
        self._reset()

    def on_test_epoch_start(self, trainer, pl_module):
        self._reset()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args):
        self._collect(outputs, batch)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args):
        self._collect(outputs, batch)

    def _collect(self, outputs, batch):
        x = batch[0]
        probs = outputs["probs"].detach().float().cpu()
        labels = x["label"].reshape(-1).cpu().long()
        self._probs.append(probs)
        self._labels.append(labels)
        self._category.append(x["category"].reshape(-1).cpu().long())
        self._ef.append(x["ef_number"].reshape(-1).cpu().long())

        cand = {
            "DBZ": _lowest_tilt(x["DBZ"], batched=True).detach().float().cpu(),
            "VEL": _lowest_tilt(x["VEL"], batched=True).detach().float().cpu(),
            "maps": outputs["maps"][:, 0].detach().float().cpu(),
            "prob": probs,
            "label": labels,
        }
        for k in META_KEYS:
            cand[k] = x[k].reshape(-1).detach().double().cpu()
        self._shapes = {k: v.shape[1:] for k, v in cand.items()}
        # Worst false alarms: non-tornadic, highest P. Worst misses: tornadic, lowest P.
        for kind, sel, score in (
            ("false_alarms", labels == 0, probs),
            ("misses", labels == 1, 1 - probs),
        ):
            if sel.any():
                new = {k: v[sel] for k, v in cand.items()}
                new["score"] = score[sel]
                self._worst[kind] = _top_k(_concat(self._worst[kind], new), self.n_worst)

    # logging

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._log_all(trainer, pl_module, "val", trainer.current_epoch, gallery=True)

    def on_test_epoch_end(self, trainer, pl_module):
        self._log_all(trainer, pl_module, "test", 0, gallery=False)

    def _log_all(self, trainer, pl_module, prefix, step, gallery):
        if not self._probs:  # no batches (only possible without DDP)
            return
        gather = lambda t: _gather_cat(trainer, pl_module, t)  # noqa: E731
        probs = gather(torch.cat(self._probs)).numpy()
        labels = gather(torch.cat(self._labels)).numpy()
        category = gather(torch.cat(self._category)).numpy()
        ef = gather(torch.cat(self._ef)).numpy()
        worst = {}
        for kind, cand in self._worst.items():
            padded = _pad_to_k(cand, self.n_worst, self._shapes)
            merged = {k: gather(v) for k, v in padded.items()}
            worst[kind] = _top_k(merged, self.n_worst)

        if not trainer.is_global_zero:
            return
        figures = {
            "pr_roc": plot_pr_roc(probs, labels),
            "score_hist": plot_score_histograms(probs, category),
            "recall_by_ef": plot_recall_by_ef(probs, ef),
            "calibration": plot_calibration(probs, labels),
            "confusion": plot_confusion(probs, labels),
        }
        what = {"false_alarms": "highest-scoring non-tornadic", "misses": "lowest-scoring tornadic"}
        for kind, w in worst.items():
            figures[kind] = plot_samples(
                _to_samples(w), f"{prefix} epoch {step}: {what[kind]} samples"
            )
        if gallery and self.gallery_dataset is not None:
            figures["gallery"] = plot_samples(
                self._gallery_samples(pl_module), f"{prefix} epoch {step}: fixed sample gallery"
            )

        client, run_id = self.mlflow_logger.experiment, self.mlflow_logger.run_id
        for key, fig in figures.items():
            client.log_image(run_id, figure_to_array(fig), key=f"{prefix}_{key}", step=step)

    # fixed gallery

    def _choose_gallery(self) -> List[Dict]:
        """The first gallery_per_category TOR, WRN and NUL samples of the dataset."""
        chosen = {0: [], 2: [], 1: []}
        ds = self.gallery_dataset
        for i in range(min(len(ds), self.max_gallery_scan)):
            x = ds[i][0]
            c = int(x["category"])
            if c in chosen and len(chosen[c]) < self.gallery_per_category:
                chosen[c].append(x)
            if all(len(v) == self.gallery_per_category for v in chosen.values()):
                break
        return [x for c in (0, 2, 1) for x in chosen[c]]

    def _gallery_samples(self, pl_module) -> List[Dict]:
        if self._gallery is None:
            self._gallery = self._choose_gallery()
        if not self._gallery:
            return []
        model = pl_module.model
        keys = list(model.input_variables) + ["range_folded_mask", "coordinates"]
        batch = {k: torch.stack([x[k] for x in self._gallery]).to(pl_module.device) for k in keys}
        was_training = model.training
        model.eval()
        with torch.no_grad():
            maps = model(batch)[:, 0].float().cpu()  # [n, h, w]
        model.train(was_training)
        w = {
            k: torch.stack([torch.as_tensor(x[k]).reshape(()) for x in self._gallery]).double()
            for k in META_KEYS
        }
        w["DBZ"] = torch.stack([_lowest_tilt(x["DBZ"], batched=False) for x in self._gallery])
        w["VEL"] = torch.stack([_lowest_tilt(x["VEL"], batched=False) for x in self._gallery])
        w["maps"] = maps
        w["prob"] = torch.sigmoid(2 * maps.amax(dim=(1, 2)))
        w["label"] = torch.stack([torch.as_tensor(x["label"]).reshape(()) for x in self._gallery])
        return _to_samples(w)


# --- helpers ----------------------------------------------------------------------------------


def _lowest_tilt(x: torch.Tensor, batched: bool) -> torch.Tensor:
    """
    The lowest tilt of the latest frame, [batch, az, rng] (or [az, rng] for one sample), from
    [batch, tilt, az, rng] or, with several frames, [batch, time, tilt, az, rng].
    """
    if x.dim() == 4 + int(batched):  # has a time axis: take the latest frame
        x = x[:, -1] if batched else x[-1]
    return x[:, 0] if batched else x[0]


def _concat(a: Optional[Dict], b: Dict) -> Dict:
    return b if a is None else {k: torch.cat([a[k], b[k]]) for k in b}


def _top_k(d: Optional[Dict], k: int) -> Optional[Dict]:
    if d is None:
        return None
    keep = d["score"] > -np.inf
    d = {key: v[keep] for key, v in d.items()}
    order = torch.argsort(d["score"], descending=True)[:k]
    return {key: v[order] for key, v in d.items()}


def _pad_to_k(d: Optional[Dict], k: int, shapes: Dict) -> Dict:
    """Fixed-size [k, ...] tensors so every DDP rank gathers the same shapes; padding has
    score -inf and is dropped by _top_k."""
    out = {}
    n = 0 if d is None else len(d["score"])
    for key, shape in list(shapes.items()) + [("score", torch.Size())]:
        dtype = torch.float32 if d is None else d[key].dtype
        pad = torch.zeros((k - n,) + tuple(shape), dtype=dtype)
        if key == "score":
            pad = pad.fill_(-np.inf)
        out[key] = pad if d is None else torch.cat([d[key], pad])
    for key in ("label",):
        out[key] = out[key].long()
    for key in META_KEYS:
        out[key] = out[key].double()
    return out


def _gather_cat(trainer, pl_module, t: torch.Tensor) -> torch.Tensor:
    """Concatenate a tensor's rows across DDP ranks (rows may differ per rank). CPU result."""
    if trainer.world_size == 1:
        return t
    dev = pl_module.device
    n = torch.tensor([t.shape[0]], device=dev)
    counts = pl_module.all_gather(n).reshape(-1).tolist()
    m = max(counts)
    pad = torch.zeros((m - t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=dev)
    g = pl_module.all_gather(torch.cat([t.to(dev), pad]))  # [world, m, ...]
    return torch.cat([g[r, : counts[r]] for r in range(len(counts))]).cpu()


def _to_samples(w: Optional[Dict]) -> List[Dict]:
    if w is None:
        return []
    out = []
    for i in range(len(w["prob"])):
        out.append(
            {
                "DBZ": w["DBZ"][i].numpy(),
                "VEL": w["VEL"][i].numpy(),
                "likelihood": torch.sigmoid(2 * w["maps"][i]).numpy(),
                "az_lower": float(w["az_lower"][i]),
                "az_upper": float(w["az_upper"][i]),
                "rng_lower": float(w["rng_lower"][i]),
                "rng_upper": float(w["rng_upper"][i]),
                "caption": caption(
                    int(w["category"][i]),
                    int(w["ef_number"][i]),
                    int(w["label"][i]),
                    float(w["prob"][i]),
                ),
            }
        )
    return out
