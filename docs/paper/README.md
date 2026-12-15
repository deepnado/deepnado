# Paper

`deepnado-temporal-paper.pdf` is the project's write-up in academic form, laid out after the TorNet
reference paper ([`docs/references/aies-AIES-D-24-0006.1.pdf`](../references/aies-AIES-D-24-0006.1.pdf)):
two columns, a title block with abstract, significance statement and keywords, numbered sections,
numbered figures and tables with captions, an appendix and author-year references. It covers:

1. The MIT Lincoln Laboratory TorNet benchmark and its single-frame CNN (the reference model).
2. Our PyTorch reimplementation of that CNN (v4, seeds 1–5) and its comparison with the paper's
   Table 2 under the paper's protocol (5 seeds, 3 views, 4 metrics, Welch's t-test): comparable.
3. The space–time attention model (t7: blocks 1–3 per frame, a 2-layer transformer over all four
   frames' block-3 tokens, identity initialization; seeds 6–10), its design and its development
   (t1–t7).
4. The comparison of t7 with the paper and with v4, where it matches and beats the paper, and why:
   detection by EF rating and by frame-label pattern, false alarms by null category, a frame
   ablation (earlier frames replaced by the latest one at inference), and calibration.

Subject-matter expert: Akele Knecht Reed (acknowledged in the paper).

## Rebuilding

The PDF is built from saved outputs in `logs/` (gitignored), so it can be rebuilt only on the
machine that holds them: the compare files `logs/compare/{v4_seeds,t6_seeds,t7_seeds}.*` and
`logs/seed_curves/{t6,t7}.csv`, plus the t7 checkpoints for the frame ablation.

```bash
pip install -e .[report]
python scripts/frame_ablation.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
    --out logs/compare/t7_frame_ablation \
    t7='logs/t7_attention_4f_10ep_identity_init_seed*/*/checkpoints/best-*.ckpt'   # ~30 min, 6 GPUs
python scripts/paper_figures.py -d /opt/tornet_data -o logs/paper                  # ~1 min, no GPU
python scripts/temporal_paper.py --figures logs/paper -o docs/paper/deepnado-temporal-paper.pdf
```

The text lives in `scripts/temporal_paper.py`; the numbers in it come from `logs/paper/stats.json`
and the configs, except the reference paper's Table 2 (`PAPER_CNN` in `scripts/compare_tornet.py`).
