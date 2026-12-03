# Baseline report

`baseline-report.pdf` compares deepnado's single-frame model with the TorNet paper's CNN (its
Table 2) under the paper's protocol: 5 random seeds, the full TorNet test split (2013–2022), and the
paper's three views (all nulls, random nulls, warning nulls vs. confirmed tornadoes) and four
metrics (AUC, AUC-PD, CSI, accuracy). The config is
[`config/versions/v4_dropout0.1.json`](../../config/versions/v4_dropout0.1.json), run with seeds 1–5.

The goal of this baseline is to be **comparable** to the published CNN, not to beat it. It is the
reference point for the temporal model (all 4 radar frames per sample), which is meant to improve
on it under the same seeds, data split, gap rule and test views.

The PDF is self-contained: its numbers are copied from the training runs, with no links to MLflow.
Rebuild it with `scripts/baseline_report.py` (see [Operations](../06-operations.md#repeating-a-config-with-several-seeds)).
