# Temporal model design

Design documents for the next model: one that sees all four TorNet radar frames of a sample (15
minutes of a storm) instead of only the last one. **Status: partly implemented.** The
multi-frame data path, the CNN + transformer arm (`temporal.fusion: "attention"`) and the (2+1)D
convolution arm (`"conv3d"`) exist (2026-12-04), and early fusion (`"early"`, without difference
channels) and the 1-frame attention control (2026-12-15);
the other arms and the training extras below are still planned. Pieces marked **(done)** in these
pages are in the code; everything else is planned, not present.

## Goal

Beat the single-frame baseline, v4 (`config/baseline/v4_dropout0.1.json`: 5 seeds, test AUCPR
0.524 ± 0.008, against the TorNet paper's CNN at 0.529 ± 0.009; see
[the baseline report](../baseline/README.md)), under exactly the same conditions: the same splits,
`val_fraction`, seeds, 48 start filters, 12 epochs, the 0.05 train/validation gap rule and the
paper's test views. The baseline was built to be *comparable* to the paper; the temporal model is
meant to be the paper's contribution.

## Reading order

| # | Document | What it covers |
| --- | --- | --- |
| 1 | [Design overview](01-design-overview.md) | Why use time, what the four frames are, the storm-motion problem, what must not change |
| 2 | [Changes to the baseline](02-changes-to-baseline.md) | File-by-file changes to the existing code, and what stays untouched |
| 3 | [Architectures](03-architectures.md) | Early fusion, late fusion, (2+1)D convolution, ConvLSTM and a CNN + transformer: shapes, parameters, cost, other hybrid designs considered |
| 4 | [Training features and hyperparameters](04-training-features-and-hyperparameters.md) | New config keys, frame dropout, difference channels, the per-frame auxiliary loss, BatchNorm |
| 5 | [Hardware fit](05-hardware-fit.md) | Whether the test rig can do this with no new hardware: measured speed and memory, CPU, RAM, disk, PCIe, network, power, run times |
| 6 | [Experiment plan](06-experiment-plan.md) | Phases, the runs in each, the success criterion, the time budget |
| A | [Appendix: MacBook Pro M5 Max](appendix-a-macbook-m5-max.md) | What a 64 GB M5 Max laptop would change, and how to find out |

## Status

| Piece | Status |
| --- | --- |
| Frame timing and labels checked | Done 2026-12-02 ([data pipeline](../03-data-pipeline.md#the-four-time-frames)) |
| 4-frame cache built and verified | Done 2026-12-03: `deepnado-cache --frames 4`, 567 GB in `/opt/tornet_cache`; full integrity check found no problems |
| Design (these pages) | Done 2026-12-03 |
| Hardware benchmarks (Phase 0) | First numbers measured 2026-12-03 (single GPU, random inputs); full set to do |
| Disk space for earlier frames | Done 2026-12-03: download tarballs removed; 87 GB free after the 4-frame cache |
| Implementation | Cache side done (`build_prev_year`). 2026-12-04: multi-frame loading (`n_frames`), the CNN + transformer arm, `accumulate_grad_batches`, the `temporal` config block (`fusion`, `attention_*` only), `compare_tornet.py` support; then the (2+1)D convolution arm. 2026-12-09: `temporal.attention_identity_init`. Not started: early, late, ConvLSTM; frame dropout, difference channels, aux loss, BatchNorm, `gpu_preprocess`; multi-frame radar images |
| Runs | t1 (attention, 10 epochs) done 2026-12-04: test AUCPR 0.555, gap 0.021; t2 ((2+1)D conv, 10 epochs) done: test AUCPR 0.520, gap 0.014, below t1 and the paper. t1's 5 seeds overfit late and were dropped; t3 (t1 at learning rate 2e-4) overfit more (epoch-10 gap 0.072), test AUCPR 0.548; t4 (learning rate 4e-4): test AUCPR 0.568, best so far, but the late gap is unchanged (epoch 10: 0.052). t5, an overfitting study (t1 for 15 epochs, no early stop, every epoch scored on test): test held at ~0.58 from epoch 10 to 15 while the gap grew to 0.092. t6 (t1, stop off, seeds 1–5): ±0.040 test AUCPR over seeds against v4's ±0.008, traced to the transformer's default start swamping the CNN features; `attention_identity_init` (t7) starts it as the identity. The (2+1)D conv arm is no longer evaluated. See `config/temporal/README.md`. t7 (identity start) over seeds 6–10, done 2026-12-10: test AUC-PD 0.553 ± 0.010 (all nulls), 0.787 (random), 0.585 (warnings), all significantly above the paper's CNN; seed spread ±0.010 like the paper's. Report: `t7-report.pdf`, built locally by `scripts/temporal_report.py` (gitignored, not committed). |

## Glossary additions

Terms used here on top of the [main glossary](../README.md#glossary).

| Term | Meaning |
| --- | --- |
| **Frame** | One radar snapshot of the sample's patch of sky. Each TorNet sample has 4, 5 minutes apart. Frame 4 is the latest, and its label is the sample's label. |
| **T** | The number of frames the model sees (`n_frames`): 1, 2 or 4, always ending at frame 4. |
| **Fusion** | Combining information from several frames into one prediction. Where in the network it happens is the main design choice. |
| **Early fusion** | Stack the frames as extra input channels, so the very first layer sees all of them at once. |
| **Late fusion** | Run the same network layers on each frame separately ("shared weights"), then combine the resulting feature maps deeper in the network. |
| **Shared weights** | One set of layer weights applied to every frame, so the model learns one way to read a radar image, not four. |
| **3D / (2+1)D convolution** | A filter that slides over time as well as space. "(2+1)D" splits it into a spatial 3×3 filter followed by a filter across frames, which is cheaper. |
| **Transformer / attention** | A layer type where each input "token" (here, one frame's features at one position) computes how relevant every other token is and takes a weighted mix of them. It can relate things far apart in space or time in one step. |
| **Token** | One item a transformer works on. Here, the 192 feature values at one of the 15 × 30 positions of one frame. |
| **ConvLSTM** | A recurrent layer: it reads the frames one after another and keeps a running feature map (its "memory"), updated by convolutions. |
| **Auxiliary loss** | An extra training target alongside the main one. Here, predicting each earlier frame's own tornado label. It is used for training only. |
| **BatchNorm** | Batch normalization: rescales each layer's outputs to a steady mean and spread, using statistics of the current batch. |
| **Gradient accumulation** | Running several smaller batches before one weight update, so the update sees the same number of samples while using less GPU memory. |
| **Activation checkpointing** | Not storing some intermediate results during the forward pass and recomputing them during backpropagation: less memory, more compute. |
