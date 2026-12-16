# Paper

`deepnado-temporal-paper.pdf` is the project's write-up in academic form, laid out after the TorNet
reference paper ([`docs/references/aies-AIES-D-24-0006.1.pdf`](../references/aies-AIES-D-24-0006.1.pdf)):
two columns, a title block with abstract, significance statement and keywords, numbered sections,
numbered figures and tables with captions, an appendix and author-year references. It covers:

1. The MIT Lincoln Laboratory TorNet benchmark and its single-frame CNN (the reference model),
   with its architecture and training settings from both the paper and the released code, which
   disagree in places (the paper follows the code and the released weights).
2. Our PyTorch reimplementation of that CNN (v4, seeds 1–5) and its comparison with the reference:
   against the published means (Welch's t test with Holm's correction, and an equivalence test on
   the headline AUC-PD) and against the authors' released weights scored with our pipeline
   (`scripts/score_reference.py`, paired bootstrap over storm episodes).
3. The space–time attention model (t7: blocks 1–3 per frame, a 2-layer transformer over all four
   frames' block-3 tokens with zero-initialized residual branches; seeds 6–10), its design, why the
   default initialization stalls (`scripts/init_scale.py`), and its development (t1–t7).
4. The comparison of t7 with v4 (episode bootstrap), with the published CNN, and with a control
   trained with t7's recipe and seeds: t8 (the same model on one frame). Then
   a frame ablation (earlier frames frozen, reversed or taken from another storm), detection and
   threshold-free skill by EF rating and frame-label pattern with the number of tornadoes and
   episodes behind each, false alarms by null category, and calibration with a recalibration
   fitted on the validation episodes.

Subject-matter expert: Akele Knecht Reed (acknowledged in the paper).

## Rebuilding

The PDF is built from saved outputs in `logs/` (gitignored), so it can be rebuilt only on the
machine that holds them: the compare files `logs/compare/{v4_seeds,t6_seeds,t7_seeds,t8_seeds}.*`, the validation scores `logs/compare/{v4_val,t7_val}.*`, the released reference's
scores `logs/compare/reference.*`, the frame ablation `logs/compare/t7_frame_ablation.*`,
`logs/seed_curves/{t6,t7}.csv`, t5's test score by epoch `logs/epoch_curve/t5.csv`
(`scripts/epoch_curve.py`), and `logs/paper/init_scale.json`.

```bash
pip install -e .[report,reference]
D="-d /opt/tornet_data --cache-dir /opt/tornet_cache"
python scripts/compare_tornet.py $D --out logs/compare/t8_seeds \
    t8='logs/t8_attention_1f_10ep_identity_init_seed*/*/checkpoints/best-*.ckpt
python scripts/compare_tornet.py $D --split train --subset holdout --holdout-fraction 0.1 \
    --out logs/compare/v4_val v4='logs/v4_dropout0.1_seed*/*/checkpoints/best-*.ckpt'  # likewise t7
python scripts/frame_ablation.py $D --out logs/compare/t7_frame_ablation \
    t7='logs/t7_attention_4f_10ep_identity_init_seed*/*/checkpoints/best-*.ckpt'   # ~1.5 h, 6 GPUs
python scripts/score_reference.py $D --keras logs/reference/tornado_detector_baseline.keras \
    --out logs/compare/reference                                                   # ~3.5 h, CPU
python scripts/init_scale.py $D --out logs/paper/init_scale.json                  # minutes, CPU
python scripts/seed_curves.py --runs 'logs/t7_attention_4f_10ep_identity_init_seed*/*/' \
    --out logs/seed_curves/t7                                    # likewise t6
python scripts/paper_figures.py -d /opt/tornet_data -o logs/paper     # ~1 h (episode bootstrap)
python scripts/temporal_paper.py --figures logs/paper -o docs/paper/deepnado-temporal-paper.pdf
```

`temporal_paper.py` prints a warning and writes "n/a" where an optional input (the t8 control, the
recalibration, the full frame ablation) is missing, so a draft can be built before every run ends.
The text lives in `scripts/temporal_paper.py`; the numbers in it come from `logs/paper/stats.json`,
the configs and the seed-curve CSVs, except the reference paper's Table 2 (`PAPER_CNN` in
`scripts/compare_tornet.py`) and the results of purged runs recorded in `config/temporal/README.md`
(`T1_SEEDS`, `SINGLE_RUNS`, `T5_GAP` in the script), the run times per model (`HOURS`, from the
`config/` READMEs), and the repeated-scan count from `scripts/verify_cache.py`
(`REPEATED_SCANS`). The paper covers the attention model only: the (2+1)D convolution (t2) and
early fusion (t9) are not mentioned, by the user's choice.
