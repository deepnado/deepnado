"""
Build the temporal model's paper: an academic-style PDF laid out after the TorNet reference paper
(docs/references/aies-AIES-D-24-0006.1.pdf: two columns, small-caps running heads, a shaded
significance statement, "FIG." and "TABLE" captions, author-year references).

It covers the MIT-LL TorNet CNN, our single-frame reimplementation (v4) and its comparison with the
published numbers, the CNN + space-time transformer (t7) and its comparison with both.

    python scripts/frame_ablation.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \\
        --out logs/compare/t7_frame_ablation \\
        t7='logs/t7_attention_4f_10ep_identity_init_seed*/*/checkpoints/best-*.ckpt'
    python scripts/paper_figures.py -d /opt/tornet_data -o logs/paper
    python scripts/temporal_paper.py --figures logs/paper -o docs/paper/deepnado-temporal-paper.pdf

Needs the `report` extra (reportlab, scipy) and the Liberation Serif fonts (Times metrics).
"""

import argparse
import json
import os
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    BaseDocTemplate,
    Flowable,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ----------------------------------------------------------------------------- page geometry
PAGE_W, PAGE_H = letter
MARGIN_X = 54
TOP = PAGE_H - 60  # body top
BOTTOM = 54
GUTTER = 18
COL_W = (PAGE_W - 2 * MARGIN_X - GUTTER) / 2
FULL_W = PAGE_W - 2 * MARGIN_X
BODY_H = TOP - BOTTOM
FLOAT_GAP = 14
LINK = "#1a5fb4"

TITLE = (
    "Watching the Storm Evolve: Space–Time Attention over Multi-Frame Radar Improves Tornado "
    "Detection on the TorNet Benchmark"
)
SHORT_TITLE = "SPACE–TIME ATTENTION FOR TORNADO DETECTION"
AUTHOR = "Joshua Reed"
AFFILIATION = "Independent Researcher"
DATE = "December 2026"

# ----------------------------------------------------------------------------- fonts and styles
FONT_DIR = "/usr/share/fonts/truetype/liberation"
for name, file in [
    ("Serif", "LiberationSerif-Regular.ttf"),
    ("Serif-Bold", "LiberationSerif-Bold.ttf"),
    ("Serif-Italic", "LiberationSerif-Italic.ttf"),
    ("Serif-BoldItalic", "LiberationSerif-BoldItalic.ttf"),
]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONT_DIR, file)))
pdfmetrics.registerFontFamily(
    "Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic", boldItalic="Serif-BoldItalic"
)

BODY = ParagraphStyle(
    "body",
    fontName="Serif",
    fontSize=9.6,
    leading=11.4,
    alignment=TA_JUSTIFY,
    firstLineIndent=10,
    spaceAfter=0,
)
BODY0 = ParagraphStyle("body0", parent=BODY, firstLineIndent=0)
SEC = ParagraphStyle(
    "sec",
    parent=BODY,
    fontName="Serif-Bold",
    fontSize=10,
    firstLineIndent=0,
    spaceBefore=10,
    spaceAfter=5,
    alignment=TA_LEFT,
)
SUB = ParagraphStyle(
    "sub",
    parent=BODY,
    fontName="Serif-Italic",
    firstLineIndent=0,
    spaceBefore=7,
    spaceAfter=4,
    alignment=TA_LEFT,
)
SUBSUB = ParagraphStyle("subsub", parent=SUB, fontName="Serif", spaceBefore=6)
CAPTION = ParagraphStyle(
    "caption", parent=BODY, fontSize=8.6, leading=10.2, firstLineIndent=0, alignment=TA_JUSTIFY
)
CELL = ParagraphStyle("cell", fontName="Serif", fontSize=7.6, leading=8.9, alignment=TA_LEFT)
CELLC = ParagraphStyle("cellc", parent=CELL, alignment=TA_CENTER)
ABSTRACT = ParagraphStyle(
    "abstract",
    parent=BODY,
    fontSize=9.0,
    leading=10.8,
    firstLineIndent=0,
    leftIndent=18,
    rightIndent=18,
)
REF = ParagraphStyle(
    "ref",
    parent=BODY,
    fontSize=8.4,
    leading=9.9,
    firstLineIndent=-10,
    leftIndent=10,
    alignment=TA_LEFT,
    spaceAfter=2,
)
LIST = ParagraphStyle("list", parent=BODY, firstLineIndent=0, leftIndent=14, bulletIndent=2)


def sc(text, size=9.6):
    """Small caps: capitals at size, other letters as capitals at 80% of size."""
    out, small = [], round(size * 0.8, 1)
    for ch in text:
        if ch.isalpha() and ch.islower():
            out.append(f'<font size="{small}">{ch.upper()}</font>')
        else:
            out.append(ch)
    return "".join(out)


def cite(text):
    return f'<font color="{LINK}">{text}</font>'


# A hyphen that starts a number ("-0.005", "[-0.032") is a minus sign in print. One after a letter,
# digit or period ("seed-1234", DOIs such as 1520-0434) is left alone.
_MINUS = re.compile(r"(?<![\w.\-])-(?=\.?\d)")


def minus(text):
    return _MINUS.sub("−", text)


def P(text, style=BODY):
    return Paragraph(minus(text), style)


def pm(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def sci(x):
    """The reference paper's std format: 8.8 × 10<super>−3</super>."""
    if x == 0:
        return "0"
    e = 0
    while abs(x) < 1:
        x *= 10
        e -= 1
    return f"{x:.1f} × 10<super>{str(e).replace('-', '−')}</super>"


def pval(p):
    if p < 0.001:
        return "&lt; 0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def peq(p):
    """'p = 0.004' or 'p &lt; 0.001'."""
    return f"p {pval(p)}" if p < 0.001 else f"p = {pval(p)}"


# ----------------------------------------------------------------------------- floats
class WideFloat(Flowable):
    """Marks a full-width figure or table. Takes no room where it stands; the document places it
    at the top of the next page, above both columns, as the reference journal does."""

    def __init__(self, items):
        super().__init__()
        self.items = items

    def wrap(self, aw, ah):
        return 0, 0

    def draw(self):
        doc = self.canv._doctemplate
        if not getattr(self, "_queued", False):
            doc.float_queue.append(self.items)
            self._queued = True


class ClearFloats(Flowable):
    """Like LaTeX's \\clearpage: if full-width floats are still waiting, use up the rest of this
    column, so they are placed on the following pages (packed as full float pages) before the text
    goes on. Put several in a row: each uses up one column, and is empty once the queue is."""

    def wrap(self, aw, ah):
        doc = PaperDoc.current
        if doc is not None and doc.float_queue:
            doc.flushing = True
            return aw, ah - 1e-6
        return 0, 0

    def draw(self):
        pass


def float_height(items):
    return sum(f.wrap(FULL_W, PAGE_H)[1] for f in items)


class PaperDoc(BaseDocTemplate):
    current = None  # the document being built, for ClearFloats

    def __init__(self, path, title_block, **kw):
        super().__init__(
            path,
            pagesize=letter,
            leftMargin=MARGIN_X,
            rightMargin=MARGIN_X,
            topMargin=PAGE_H - TOP,
            bottomMargin=BOTTOM,
            **kw,
        )
        self.float_queue = []
        self.page_floats = []
        self.flushing = False
        PaperDoc.current = self
        th = float_height(title_block) + 8
        self.title_h = th
        foot = 26
        first = [
            Frame(
                MARGIN_X,
                TOP - th,
                FULL_W,
                th,
                id="title",
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            ),
            Frame(
                MARGIN_X,
                BOTTOM + foot,
                COL_W,
                TOP - th - BOTTOM - foot,
                id="c1",
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            ),
            Frame(
                MARGIN_X + COL_W + GUTTER,
                BOTTOM,
                COL_W,
                TOP - th - BOTTOM,
                id="c2",
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            ),
        ]
        self.addPageTemplates(
            [
                PageTemplate(id="first", frames=first, onPage=self.on_first),
                PageTemplate(id="body", frames=self.columns(BODY_H), onPage=self.on_page),
            ]
        )

    @staticmethod
    def columns(h):
        return [
            Frame(x, BOTTOM, COL_W, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            for x in (MARGIN_X, MARGIN_X + COL_W + GUTTER)
        ]

    def handle_pageBegin(self):
        self.page_floats = []
        if self.pageTemplate.id == "body":
            used = 0
            limit = 0.98 if self.flushing else 0.72
            while self.float_queue:
                h = float_height(self.float_queue[0]) + FLOAT_GAP
                if self.page_floats and used + h > limit * BODY_H:
                    break
                self.page_floats.append((self.float_queue.pop(0), h))
                used += h
            if not self.float_queue:
                self.flushing = False
            self.pageTemplate.frames = self.columns(max(BODY_H - used, 24))
        super().handle_pageBegin()

    # running heads
    def head(self, canv, left, center, right):
        canv.saveState()
        canv.setFillColor(colors.black)
        y = PAGE_H - 38
        for text, x, align in (
            (left, MARGIN_X, "l"),
            (center, PAGE_W / 2, "c"),
            (right, PAGE_W - MARGIN_X, "r"),
        ):
            t = canv.beginText()
            t.setFont("Serif", 9.5)
            t.setCharSpace(1.1 if align == "c" else 0.3)
            width = pdfmetrics.stringWidth(text, "Serif", 9.5) + (
                1.1 if align == "c" else 0.3
            ) * len(text)
            xx = x if align == "l" else (x - width / 2 if align == "c" else x - width)
            t.setTextOrigin(xx, y)
            t.textOut(text)
            canv.drawText(t)
        canv.restoreState()

    def on_first(self, canv, doc):
        self.head(canv, DATE.upper(), AUTHOR.split()[-1].upper(), str(doc.page))
        canv.saveState()
        canv.setLineWidth(0.6)
        canv.line(MARGIN_X, BOTTOM + 20, MARGIN_X + 60, BOTTOM + 20)
        canv.setFont("Serif-Italic", 8.2)
        canv.drawString(MARGIN_X + 10, BOTTOM + 10, "Corresponding author")
        canv.setFont("Serif", 8.2)
        canv.drawString(
            MARGIN_X + 10 + pdfmetrics.stringWidth("Corresponding author", "Serif-Italic", 8.2),
            BOTTOM + 10,
            f": {AUTHOR}",
        )
        canv.setFont("Serif", 7.5)
        canv.drawString(
            MARGIN_X,
            BOTTOM - 14,
            "Preprint. Code: https://github.com/deepnado/deepnado "
            "(AGPL-3.0). TorNet data: https://github.com/mit-ll/tornet.",
        )
        canv.restoreState()

    def on_page(self, canv, doc):
        if doc.page % 2 == 0:
            self.head(canv, str(doc.page), SHORT_TITLE, "PREPRINT")
        else:
            self.head(canv, DATE.upper(), AUTHOR.split()[-1].upper(), str(doc.page))
        y = TOP
        for items, h in self.page_floats:
            for f in items:
                w, fh = f.wrap(FULL_W, PAGE_H)
                f.drawOn(canv, MARGIN_X + (FULL_W - w) / 2, y - fh)
                y -= fh
            y -= FLOAT_GAP


# ----------------------------------------------------------------------------- building blocks
def image(path, width):
    w, h = ImageReader(path).getSize()
    return Image(path, width=width, height=width * h / w)


def fig_caption(n, text, center=False):
    st = ParagraphStyle("fc", parent=CAPTION, alignment=TA_CENTER if center else TA_JUSTIFY)
    return P(f"F{sc('ig', 8.6)}. {n}. {text}", st)


def wide_figure(path, n, caption, width=FULL_W):
    return WideFloat([image(path, width), Spacer(1, 4), fig_caption(n, caption), Spacer(1, 2)])


def tab_caption(n, text):
    return P(f"T{sc('able', 8.6)} {n}. {text}", CAPTION)


def table(rows, widths, header_rows=1, span_rows=(), bold_cells=(), align_center_from=1, font=CELL):
    data = []
    for i, row in enumerate(rows):
        cells = []
        for j, c in enumerate(row):
            st = CELLC if (j >= align_center_from or i in span_rows) else font
            txt = f"<b>{c}</b>" if (i, j) in bold_cells else c
            cells.append(Paragraph(minus(txt), st) if isinstance(c, str) else c)
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=header_rows)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ("LINEABOVE", (0, 0), (-1, 0), 1.4, colors.black),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black),
    ]
    for r in span_rows:
        style.append(("SPAN", (0, r), (-1, r)))
    t.setStyle(TableStyle(style))
    return t


def col_table(n, caption, rows, widths, **kw):
    return KeepTogether(
        [
            Spacer(1, 4),
            tab_caption(n, caption),
            Spacer(1, 3),
            table(rows, widths, **kw),
            Spacer(1, 8),
        ]
    )


def bullets(items):
    return [P(t, LIST) for t in items]


class NeedSpace(CondPageBreak):
    """Moves to the next column (a frame break) unless h points are left, so a heading never ends
    a column. Despite its reportlab name, CondPageBreak breaks the frame, not the page."""

    def __init__(self, h, tries=4):
        super().__init__(h)
        self.tries = tries

    def wrap(self, aw, ah):
        # Checks again in the next column (up to `tries` times): below full-width floats both
        # columns of a page can be short.
        if ah < self.height and self.tries > 0:
            f = self._doctemplateAttr("frame")
            if f:
                f.add_generated_content(FrameBreak, NeedSpace(self.height, self.tries - 1))
        return 0, 0


def section(n, title):
    return [NeedSpace(95), P(f"{n}. {title}", SEC)]


def sub(letter_, title):
    return [NeedSpace(55), P(f"{letter_}. {title}", SUB)]


def subsub(n, title):
    return [NeedSpace(50), P(f"{n}) {sc(title)}", SUBSUB)]


# ----------------------------------------------------------------------------- recorded runs
# Results of runs whose checkpoints and MLflow runs no longer exist, as recorded in
# config/temporal/README.md (all-nulls test AUC-PD, i.e. the logged test_AUCPR). t1's five seeds
# (default initialization, early stop on) were purged on 2026-12-06; only these numbers remain.
T1_SEEDS = {1: 0.559, 2: 0.554, 3: 0.549, 4: 0.545, 5: 0.533}
# Logged test_AUCPR at training time; for t1, t3 and t4, rescored with compare_tornet.py, they agree
# to the third decimal (logs/compare/t1.json etc.).
SINGLE_RUNS = {  # seed 1234
    "t1": 0.555,
    "t3": 0.548,
    "t4": 0.568,
    "t5": 0.582,
}
T5_GAP = (0.036, 0.092)  # t5: gap at its chosen epoch 10, and at epoch 15
# Wall-clock hours per model on the six GPUs (config/baseline/README.md, config/temporal/README.md).
HOURS = {"v4": 1.4, "t7": 5.3, "t8": 1.5}
# Samples with two consecutive frames from the same volume scan (identical DBZ and VEL), counted by
# scripts/verify_cache.py over all 203 133 samples on 2026-12-03 (docs/03-data-pipeline.md).
REPEATED_SCANS = (1577, 203133)
# The released TorNet training code (github.com/mit-ll/tornet, scripts/tornado_detection), read
# 2026-12-15: train_tornado_keras.py's defaults and config/params.json.
REF_CODE = {
    "optimizer": "Adam, 1 × 10<super>−4</super>, ×0.958 every 1386 steps; L2 1 × 10<super>−5</super>",
    "batch": 128,
    "epochs_code": "10 (default), 15 (params.json)",
    "label_smooth_code": 0,
    "dropout": 0.1,
}


def t5_test_range(path="logs/epoch_curve/t5.csv", from_epoch=10):
    """(min, max) of t5's all-nulls test AUC-PD from its chosen epoch on (scripts/epoch_curve.py)."""
    import csv

    vals = [
        float(r["AUC_PD_ap"])
        for r in csv.DictReader(open(path))
        if r["set"] == "test"
        and r["view"] == "NC"
        and r["year"] == "all"
        and int(r["epoch"]) >= from_epoch
    ]
    return min(vals), max(vals)


def _mean_sd(xs):
    xs = list(xs)
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


# ----------------------------------------------------------------------------- content
def build(args):  # noqa: C901 (one linear story of the whole paper)
    S = json.load(open(os.path.join(args.figures, "stats.json")))
    T = S["table"]
    fig = lambda name: os.path.join(args.figures, name)  # noqa: E731
    v4 = json.load(open("config/baseline/v4_dropout0.1.json"))
    t7 = json.load(open("config/temporal/t7_attention_4f_10ep_identity_init.json"))

    def mstd(view, metric, model):
        return T[f"{view}/{metric}"][model]

    nc_pd = {k: mstd("NC", "AUC-PD", k) for k in ("paper", "baseline", "temporal")}
    rc_pd = {k: mstd("RC", "AUC-PD", k) for k in ("paper", "baseline", "temporal")}
    wc_pd = {k: mstd("WC", "AUC-PD", k) for k in ("paper", "baseline", "temporal")}
    p_tp = {v: T[f"{v}/AUC-PD"]["p_temporal_vs_paper"] for v in ("NC", "RC", "WC")}
    t6 = S["t6_nc_auc_pd"]
    t1 = _mean_sd(T1_SEEDS.values())
    stall_t6, stall_t7 = S["stalls"]["t6"], S["stalls"]["t7"]
    init = json.load(open(os.path.join(args.figures, "init_scale.json")))
    bd_b, bd_t = S["breakdown"]["baseline"], S["breakdown"]["temporal"]
    bd_p = S["breakdown_p"]
    subs = S["subsets"]
    abl = S.get("ablation")
    bss_b, bss_t = S["bss"]["baseline"], S["bss"]["temporal"]
    ex = S.get("example")
    holm = S["holm"]
    tost = S["tost_baseline_vs_paper"]
    boot = S["bootstrap"]
    nboot = S["bootstrap_n"]
    ref = S["reference_released"]
    km = S["keras_metric"]
    recal = S.get("recalibration")
    cc = S["calibration_causes"]
    bsub = S["bootstrap_subsets"]
    cnt = S["subset_counts"]
    ctrl = [k for k in ("t8",) if k in T["NC/AUC"]]
    missing = [k for k in ("t8",) if k not in ctrl] + (["recalibration"] if not recal else [])
    if abl is None or not {"static", "reversed", "other", "other_same"} <= set(abl["modes"]):
        missing.append("frame ablation (all modes)")
    if missing:  # a draft build: the text still renders, with "n/a" for what is missing
        print("WARNING: draft paper, missing " + ", ".join(missing))

    def nc(model, view="NC", metric="AUC-PD"):
        """(mean, sd) of a model's score, or None if it hasn't been scored."""
        return T[f"{view}/{metric}"].get(model)

    def pm_or(x, d=3):
        return pm(*x, d) if x else "n/a"

    def abl_mode(mode, view="NC"):
        d = abl.get(f"{view}/AUC-PD", {}) if abl else {}
        return d.get(mode), d.get(f"drop_{mode}")

    VIEWS3 = ("NC", "RC", "WC")
    MET4 = ("ACC", "AUC", "AUC-PD", "CSI")

    def bt(pair, key):
        """'+0.028 [0.015, 0.041], p = 0.002' for a bootstrap difference."""
        if pair not in boot:
            return "n/a"
        d = boot[pair][key]
        return f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}], " + (
            f"p &lt; {1 / nboot:.3f}" if d["p"] <= 1 / nboot else f"{peq(d['p'])}"
        )

    def n_sig(fam, model_a, model_b, adjusted=False, higher=True):
        """How many of the 12 view-metric pairs differ at p < 0.05 in the given direction."""
        n = 0
        for k, v in T.items():
            p = holm[fam][k] if adjusted else v[fam]
            if p < 0.05 and ((v[model_a][0] > v[model_b][0]) == higher):
                n += 1
        return n

    def n_boot_sig(pair, higher=True):
        return sum(1 for d in boot[pair].values() if d["p"] < 0.05 and ((d["diff"] > 0) == higher))

    def gap_stats(group):
        gaps = []
        for path in group:
            gaps.append(float(path.split("gap")[-1].replace(".ckpt", "")))
        return gaps

    comp_b = json.load(open("logs/compare/v4_seeds.json"))
    comp_t = json.load(open("logs/compare/t7_seeds.json"))
    gaps_b = gap_stats(comp_b["paths"].values())
    gaps_t = gap_stats(comp_t["paths"].values())

    def mean(xs):
        return sum(xs) / len(xs)

    # ------------------------------------------------------------------ title block
    title_block = [
        P(
            TITLE,
            ParagraphStyle(
                "t", fontName="Serif-Bold", fontSize=14, leading=17, alignment=TA_CENTER
            ),
        ),
        Spacer(1, 9),
        P(
            f"{sc(AUTHOR, 10.5)}<super>a</super>",
            ParagraphStyle("a", fontName="Serif", fontSize=10.5, leading=13, alignment=TA_CENTER),
        ),
        Spacer(1, 2),
        P(
            f"<super>a</super> <i>{AFFILIATION}</i>",
            ParagraphStyle("af", fontName="Serif", fontSize=9, leading=11, alignment=TA_CENTER),
        ),
        Spacer(1, 7),
        P(
            f"(Manuscript prepared {DATE})",
            ParagraphStyle("d", fontName="Serif", fontSize=9, leading=11, alignment=TA_CENTER),
        ),
        Spacer(1, 9),
    ]
    tost_nc = tost["NC/AUC-PD"]
    km_sd = max(km[k]["d_auc_pd"][1] for k in ("baseline", "temporal"))
    n_ref_sig = n_boot_sig("baseline-reference") + n_boot_sig("baseline-reference", higher=False)
    abl_txt = ""
    if abl and {"reversed", "other"} <= set(abl["modes"]):
        abl_txt = (
            "At inference, replacing the earlier volumes with those of a randomly chosen other "
            f"storm lowers all-nulls AUC-PD by {abl_mode('other')[1][0]:.3f}, to below the "
            "baseline, while reversing the order of the three earlier volumes changes it by "
            + (
                "less than 0.001"
                if abs(abl_mode("reversed")[1][0]) < 0.0005
                else f"{-abl_mode('reversed')[1][0]:+.3f}"
            )
            + ": the model reads what the earlier volumes "
            "contain and shows no sign of using their order. "
        )
    abstract = (
        f"{sc('ABSTRACT:', 9)} The TorNet benchmark released 203&nbsp;133 full-resolution, "
        "polarimetric WSR-88D radar samples together with a convolutional neural network (CNN) that "
        "detects tornadoes from a single radar volume. Every TorNet sample, however, holds four "
        "volumes spanning 15 min, and the way a storm evolves across them is information the "
        "published model discards. We first reimplement the TorNet CNN in PyTorch. Scored with "
        "our pipeline, the authors' released weights match their published scores, and our five "
        "retrained seeds differ significantly from the released model on "
        + (f"{n_ref_sig} of the 12" if n_ref_sig else "none of the 12")
        + " view–metric pairs (paired bootstrap over storm episodes); on the headline all-nulls area "
        f"under the performance diagram (AUC-PD) our {pm(*nc_pd['baseline'])} is equivalent to "
        f"the published {pm(*nc_pd['paper'])} within ±{tost_nc['margin']:.3f} "
        f"({peq(tost_nc['p'])}). We then extend the CNN with a space–time transformer that "
        "lets mid-level features of the latest volume attend to all four volumes. Against our "
        f"baseline, all-nulls AUC-PD rises by {bt('temporal-baseline', 'NC/AUC-PD')} (95% "
        "interval over storm episodes and seeds), and AUC-PD rises on all three test views; "
        "ROC AUC changes little. "
        + (
            "A control with the same transformer and training recipe on the latest volume alone "
            f"scores {pm(*nc('t8'))}, no better than the baseline, so the gain needs the earlier "
            "volumes. "
            if nc("t8")
            else ""
        )
        + abl_txt
        + "The gain is concentrated in the ranking of strong tornadoes (EF2+ AUC-PD skill "
        f"{bsub['sub:EF2+/AUC-PD skill']['diff']:+.3f} "
        f"[{bsub['sub:EF2+/AUC-PD skill']['lo']:+.3f}, {bsub['sub:EF2+/AUC-PD skill']['hi']:+.3f}], "
        f"from only {cnt['EF2+']['tornadoes']} tornadoes) and of tornadoes on the ground "
        "throughout the window. At thresholds chosen on validation data the temporal model does "
        "not detect more tornadoes overall, and weak tornadoes gain a little in AUC-PD but are "
        "not detected more often. Starting the transformer as the identity removed the stalled "
        f"starts that {stall_t6[0]} of the {stall_t6[1]} default-initialized runs whose "
        "training curves we kept showed."
    )
    significance = (
        f"{sc('SIGNIFICANCE STATEMENT:', 9)} Forecasters do not judge a storm from one radar "
        "scan: they loop several scans of the storm. Machine-learning tornado detectors "
        "trained on the public TorNet dataset have so far looked at one scan only. We show that "
        "a model that sees the last 15 min of radar data, four scans, ranks tornadic storms "
        "more reliably than the same model given one scan, especially strong tornadoes and "
        "tornadoes already on the ground. It uses what the earlier scans contain; reversing their "
        "order leaves its output unchanged, so we find no evidence that it judges whether a "
        "rotation is tightening or weakening, and it does not detect newly forming tornadoes "
        "more often. Before making these claims we "
        "check that our single-scan version matches the published model's headline score, and "
        "that the same model trained on one scan does not improve, so the improvement can be "
        "attributed to the use of the earlier scans rather than to a different network or "
        "recipe."
    )
    sig_box = Table(
        [[P(significance, ParagraphStyle("s", parent=ABSTRACT, leftIndent=0, rightIndent=0))]],
        colWidths=[FULL_W - 36],
    )
    sig_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#e9e9e9")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    class Rule(Flowable):
        def wrap(self, aw, ah):
            self.aw = aw
            return aw, 10

        def draw(self):
            self.canv.setLineWidth(1.4)
            self.canv.line(self.aw / 2 - 75, 4, self.aw / 2 + 75, 4)

    title_block += [
        P(abstract, ABSTRACT),
        Spacer(1, 8),
        sig_box,
        Spacer(1, 8),
        P(
            f"{sc('KEYWORDS:', 9)} Tornadoes; Radars/Radar observations; Deep learning; "
            "Machine learning; Neural networks; Nowcasting",
            ABSTRACT,
        ),
        Spacer(1, 6),
        Rule(),
    ]

    s = []
    s += title_block
    s.append(NextPageTemplate("body"))
    s.append(FrameBreak())

    # ------------------------------------------------------------------ 1. Introduction
    s += section(1, "Introduction")
    s.append(
        P(
            "Weather radar is the forecaster's primary tool for detecting tornadoes and warning the "
            "public in near real time. Rule-based algorithms that search Doppler velocity for "
            "tornadic vortex signatures have run operationally for decades "
            f"({cite('Mitchell et al. 1998')}), and statistical and machine-learning (ML) systems that "
            "fuse radar with other data now supplement them "
            f"({cite('Cintineo et al. 2020')}; {cite('Lagerquist et al. 2020')}). Progress in ML "
            "depends on shared benchmark datasets, which let different groups compare methods on "
            f"equal terms ({cite('Dueben et al. 2022')})."
        )
    )
    s.append(
        P(
            f"TorNet ({cite('Veillette et al. 2025')}) is such a benchmark for tornado detection. It "
            "contains 203&nbsp;133 samples of full-resolution, polarimetric level-II WSR-88D data from "
            "2013–2022, each a 60° × 60-km chip around a confirmed tornado, a tornado warning that "
            "did not verify, or a randomly chosen storm cell. Its authors at MIT Lincoln Laboratory "
            "also released a CNN baseline, with code and trained weights "
            f"({cite('https://github.com/mit-ll/tornet')}), that outperforms the operational "
            "tornado vortex signature (TVS) algorithm, logistic regression and random forests on every "
            "metric they report. That CNN is the reference model of this paper."
        )
    )
    s.append(
        P(
            "The reference CNN reads one radar volume: the last of the four time frames each TorNet "
            "sample stores, 5 min apart. A human forecaster, by contrast, rarely judges a storm from "
            "one scan; whether a velocity couplet persists, tightens and stays collocated with a hook "
            "echo over several scans is central to the warning decision. The TorNet authors name more "
            "time frames as a direction for future work. We are not aware of a published detector "
            "that uses all four TorNet frames, and this paper builds one."
        )
    )
    s.append(
        P(
            "A claim that a new model beats a published one is only as good as the comparison "
            "behind it. Differences in framework, data handling, training recipe and evaluation can "
            "each move scores by as much as the effect being claimed. We therefore proceed in two "
            "stages. Our contributions are:"
        )
    )
    s += bullets(
        [
            "1) A reimplementation of the TorNet CNN in PyTorch Lightning, trained under an explicit "
            "overfitting control and evaluated with the benchmark's protocol, and checked against "
            "both the published scores and the authors' released weights (section 3).",
            "2) A temporal model that runs the CNN's first three blocks on each of the four frames "
            "and combines them with a small space–time transformer, together with an identity "
            "initialization that we found necessary for it to train reliably (section 4).",
            "3) A five-seed comparison with our own baseline and the published CNN, with a control "
            "trained under the same recipe (the transformer on one frame), an inference-time "
            "ablation of the earlier frames, and a "
            "breakdown by tornado strength and null category (sections 5 and 6).",
        ]
    )
    s.append(
        P(
            "Section 2 describes TorNet and the reference CNN. Section 3 presents the "
            "reimplementation and its comparison with the published results, section 4 the temporal "
            "model, section 5 the results, and section 6 discusses them and their limitations. "
            "Section 7 concludes."
        )
    )

    # ------------------------------------------------------------------ 2. TorNet and the reference CNN
    s += section(2, "The TorNet benchmark and the reference CNN")
    s += sub("a", "Dataset")
    s.append(
        P(
            "Each TorNet sample holds six radar variables: reflectivity factor (DBZ), radial velocity "
            "(VEL), specific differential phase (KDP), correlation coefficient (RHOHV), differential "
            "reflectivity (ZDR) and spectrum width (WIDTH), at the two lowest elevation angles (0.5° "
            "and 0.9°), on the radar's native polar grid of 120 azimuths by 240 range gates, plus a "
            "range-folding mask. Each sample has four frames whose time stamps are 300 s apart, so it "
            "nominally spans 15 min (the stamps are requested times; the volume scans actually used "
            f"can be up to several minutes earlier, and {REPEATED_SCANS[0] / REPEATED_SCANS[1]:.1%} of "
            "samples repeat a scan), and every "
            "frame carries its own tornado label; the sample's label is that of the last frame. "
            "Samples fall into three categories (Table 1): confirmed tornadoes "
            f"from the NCEI Storm Events Database ({cite('NCEI 2024')}), tornado warnings that were "
            "not confirmed, and "
            "random storm cells. Only confirmed tornadoes are labeled positive. We use the benchmark's "
            "own train and test partitions without change."
        )
    )
    s.append(
        col_table(
            1,
            "TorNet samples by category and partition (2013–2022). The test partition is used only "
            "for the final scores reported here.",
            [
                ["Category", "Train", "Test", "Label"],
                ["Confirmed tornado", "11&nbsp;866", "1991", "1"],
                ["Tornado warning (unconfirmed)", "53&nbsp;807", "10&nbsp;703", "0"],
                ["Random storm cell", "105&nbsp;993", "18&nbsp;773", "0"],
                ["Total", "171&nbsp;666", "31&nbsp;467", ""],
                ["Tornadic fraction", "6.9%", "6.3%", ""],
            ],
            [100, 52, 52, 39],
        )
    )
    pats = S["frame_patterns"]
    s.append(
        P(
            "The frame labels show how much of the tornado's life a sample sees. Of the 1991 "
            f"tornadic test samples, {pats.get('0001', 0)} become tornadic only in the last frame, "
            f"{pats.get('0011', 0) + pats.get('0111', 0)} in the second or third, and "
            f"{pats.get('1111', 0)} are tornadic in all four. The earlier frames therefore mostly "
            "show a storm in the minutes before its tornado. Figure 1 shows one sample."
        )
    )
    if ex:
        s.append(
            wide_figure(
                fig("fig_radar.png"),
                1,
                "The four frames of one tornadic test sample (reflectivity and radial velocity at "
                "0.5°; the polar wedge is the sample's 60° × 60-km chip). Frame labels turn tornadic "
                f"at frame 2; the tornado was rated EF{ex['ef']}. The probabilities are the five-seed "
                "means of the two models in section 5. The sample was selected for illustration as "
                "the strongest tornado that begins inside the window, that every temporal seed "
                "detects at its own threshold (chosen on validation data, section 5d) and that no "
                "baseline seed does; it is not "
                "typical. Over the whole test set, "
                f"{S['tornado_hits_only_temporal']} tornadic samples are detected by every temporal "
                f"seed and no baseline seed, and {S['tornado_hits_only_baseline']} the other way "
                f"round ({S['onset_hits_only_temporal']} and {S['onset_hits_only_baseline']} among "
                "tornadoes that begin inside the window).",
            )
        )
    s += sub("b", "The reference CNN")
    s.append(
        P(
            "The reference model ([Fig. 2a]) normalizes each variable, stacks the two tilts of the six "
            "variables and the mask into a 14-channel image, and passes it through four VGG-style "
            f"blocks ({cite('Simonyan and Zisserman 2014')}) of 2, 2, 3 and 3 convolutional layers, "
            "each block ending in 2 × 2 max pooling and dropout "
            f"({cite('Srivastava et al. 2014')}). The first block has 48 filters and each later block "
            "doubles them. Every convolution is a CoordConv layer "
            f"({cite('Liu et al. 2018')}): it also receives the range r and 1/r of each grid cell, "
            "because on a polar grid the size of a cell, and the appearance of a feature, depend on "
            "the distance from the radar. A 1 × 1 convolutional head maps the 384 × 8 × 15 output of "
            "block 4 to a single-channel likelihood map, and a global maximum turns the map into one "
            "tornado probability, so that the model may find a tornado anywhere in the chip. We "
            "describe the model as it is in the released code and weights. The reference paper's "
            "text gives 2, 3, 3 and 3 convolutions per block, a head of two 1 × 1 layers with "
            "linear activation, and inputs scaled to [0, 1]; the released code has 2, 2, 3 and 3 "
            "convolutions, a head of three 1 × 1 layers (384 → 512 → 256 → 1 channels, with ReLU "
            "after the first two) and scales each variable to about [−1, 1], and the released "
            "weights load into that structure layer for layer (section 3d).".replace(
                "[Fig. 2a]", cite("Fig. 2a")
            )
        )
    )
    s.append(
        P(
            "The reference paper describes training in Keras with binary cross-entropy, label "
            f"smoothing of 10%–20% ({cite('Szegedy et al. 2016')}), and per-sample weights of 2.0 "
            "for tornadoes rated EF2 or stronger and 0.5 for warning cases. Fivefold "
            "cross-validation on the training partition set the number of epochs to 9, and the "
            "final model was retrained on all training data. Five such models, differing only in "
            "their random seed, were trained on two V100 GPUs at about 2 h each, and the paper "
            "reports their mean and standard deviation. For the other hyperparameters it refers "
            "to the released code. That code (the training script's defaults and its parameter "
            f"file) uses Adam with a learning rate of 10<super>−4</super> decayed by "
            f"×0.958 every 1386 steps, L2 regularization of 10<super>−5</super>, batches of "
            f"{REF_CODE['batch']}, dropout {REF_CODE['dropout']:g}, the same sample weights, and "
            "trains on 2013–2020 with 2021–2022 as validation, for 15 epochs in its parameter file "
            "(10 by default) and with label smoothing of 0, which differs from the paper's text. "
            "We could not determine which settings produced the published scores and the released "
            "weights; Table 2 gives both."
        )
    )
    s.append(
        wide_figure(
            fig("fig_architecture.png"),
            2,
            "Model architectures. (a) The single-frame CNN of the TorNet reference, as reimplemented "
            "here (about 4.67 million parameters at 48 filters). Shapes are channels × azimuth × "
            "range. (b) The temporal model of this work: blocks 1–3 run on each of the four frames "
            "with shared weights; every frame's 15 × 30 block-3 map becomes 450 tokens, a learned "
            "time embedding marks the frame, and a two-layer transformer lets every token attend "
            "to every other token in every frame. Only the latest frame's tokens continue through "
            "block 4 and the head. The transformer's residual branches start at zero (section 4c), so "
            "at initialization (b) computes (a) on the latest frame plus the time embedding. Both "
            "models start from random weights; the temporal model's CNN is not taken from a "
            "trained baseline.",
        )
    )
    s += sub("c", "Evaluation protocol")
    s.append(
        P(
            "Every model outputs a likelihood 0 ≤ p ≤ 1; a threshold turns it into a yes/no "
            "decision, and counting hits H, misses M, false alarms F and correct rejections C over the "
            "test set gives the probability of detection POD = H/(H + M), the success ratio "
            "SR = H/(H + F), the critical success index CSI = H/(H + M + F) and the accuracy "
            "ACC = (H + C)/(H + M + F + C). Following the benchmark, we report four "
            "threshold-free scores: the area under the ROC curve (AUC); the area under the "
            f"performance diagram ({cite('Roebber 2009')}), AUC-PD, which integrates SR over POD "
            "and, unlike AUC, is not inflated by the many easy negatives; and the maximum CSI and ACC "
            "over all thresholds. The maxima take the best threshold on the test set itself, as "
            "in the reference, so they are optimistic. We compute AUC-PD as the step-wise sum also "
            "known as average precision. The reference's own scoring code uses Keras's "
            "2000-threshold interpolated estimates instead; on our models' outputs the two differ "
            f"in AUC-PD by {abs(km['baseline']['d_auc_pd'][0]) * 1e4:.1f} × 10<super>−4</super> "
            f"(baseline) and {abs(km['temporal']['d_auc_pd'][0]) * 1e4:.1f} × 10<super>−4</super> "
            f"(temporal model) on average, with seed standard deviations of at most {km_sd * 1e4:.1f}"
            " × 10<super>−4</super>,"
            + (
                f" and on the released reference model by {abs(km['reference']['d_auc_pd']) * 1e4:.1f}"
                " × 10<super>−4</super>"
                if "reference" in km
                else ""
            )
            + ", far below any difference discussed here."
        )
    )
    s.append(
        P(
            "Scores are reported on three views of the test partition: all nulls versus confirmed "
            "(NC, 31&nbsp;467 samples), random cells versus confirmed (RC, which drops the warnings) "
            "and warnings versus confirmed (WC, the hardest, which drops the random cells). As in the "
            "reference, each number is the mean over five models trained with different random "
            "seeds, with the sample standard deviation."
        )
    )

    s.append(
        P(
            "We test differences in three ways. Against the reference we have only its published "
            f"means and deviations, so we use Welch's unequal-variance t test ({cite('Welch 1947')}) "
            "over seeds. Each comparison of two models covers 12 view–metric pairs, so we also give "
            f"Holm's correction for the family of 12 ({cite('Holm 1979')}). A non-significant "
            "difference is not evidence of equality; where we claim equivalence we use two "
            f"one-sided tests ({cite('Schuirmann 1987')}) with a margin of two of the reference's "
            "seed standard deviations. Welch's test over five seeds treats the test set as fixed. "
            "To compare our own models, whose per-sample outputs we have, we therefore use a paired "
            f"bootstrap ({cite('Efron and Tibshirani 1993')}) that resamples the test set's "
            f"{S['subset_counts']['test']['episodes']} storm episodes (samples from one storm are "
            f"minutes apart and far from independent) and, within each of {nboot} replicates, the "
            "seeds of each model; we report the difference of seed means with its 95% percentile "
            "interval and a two-sided p value."
        )
    )
    s.append(
        P(
            "The test partition was not used for training or checkpoint selection, but it was not "
            "untouched: during development we looked at test scores of single runs (Tables 3 and "
            "4, Fig. 3) and chose configurations partly on them. The five-seed results use seeds "
            "that played no part in that choice, which removes the selection of a lucky seed but "
            "not the selection of a configuration; section 6b returns to this."
        )
    )

    # ------------------------------------------------------------------ 3. Reimplementation
    s += section(3, "A single-frame reimplementation")
    s += sub("a", "Implementation")
    s.append(
        P(
            "We reimplemented the reference CNN in PyTorch 2.7 and PyTorch Lightning "
            f"({cite('Paszke et al. 2019')}; {cite('Falcon et al. 2019')}). The network matches the "
            "reference layer for layer: the same CoordConv blocks and 1 × 1 head (384 → 512 → 256 → "
            "1 channels) and the same global-maximum output; at 48 filters it has "
            "4&nbsp;665&nbsp;409 trainable parameters. It uses the reference's per-variable range "
            "constants but maps them to [0, 1], as the reference paper describes, instead of the "
            "released code's [−1, 1], so the "
            "background flag of −3 that replaces missing data lies 3 rather than 2 below the valid "
            "range. We read the netCDF files with "
            "the netCDF4 library and, because decompressing them, not the GPUs, limited training "
            "speed, we first convert the benchmark into an uncompressed float16 memory-mapped cache. "
            "Models are trained with distributed data parallelism on one workstation with six NVIDIA "
            "Pascal GPUs (four GTX 1080 and two GTX 1070, 8 GB each); one single-frame model takes "
            f"about {HOURS['v4']:g} h. Table 2 lists the remaining differences from the reference."
        )
    )
    s.append(
        col_table(
            2,
            "Differences between the reference CNN and our reimplementation. Reference entries "
            "marked (paper) are from Veillette et al. (2025), (code) from its released training "
            "script and parameter file; where they disagree both are given.",
            [
                ["Aspect", "Reference CNN", "This work"],
                ["Framework", "Keras", "PyTorch Lightning"],
                [
                    "Architecture",
                    "Blocks of 2, 3, 3, 3 convolutions, two linear 1 × 1 layers (paper); 2, 2, 3, 3, "
                    "1 × 1 head 512 → 256 → 1 (code)",
                    "As the code",
                ],
                [
                    "Training data",
                    "All of train (paper); 2013–2020, validation 2021–2022 (code)",
                    "Train minus 10% of storm episodes, held out for validation",
                ],
                [
                    "Epochs",
                    "9, by fivefold CV (paper); 15, or 10 by default (code)",
                    "12, under the gap rule",
                ],
                ["Checkpoint", "Last epoch", "Best validation AUC-PD within the gap rule"],
                [
                    "Optimizer",
                    REF_CODE["optimizer"] + " (code)",
                    "AdamW, 3 × 10<super>−4</super>, " "weight decay 0.05, warmup + cosine decay",
                ],
                ["Batch", f"{REF_CODE['batch']} (code)", "32 × 6 GPUs = 192"],
                ["Dropout", f"{REF_CODE['dropout']:g} (code)", "0.1"],
                [
                    "Label smoothing",
                    f"10%–20% (paper); {REF_CODE['label_smooth_code']} (code)",
                    "10%",
                ],
                ["Sample weights", "EF2+ 2.0, warnings 0.5", "Same"],
                [
                    "Input scaling",
                    "Range constants to [0, 1] (paper); to about [−1, 1] (code)",
                    "Same constants to [0, 1]",
                ],
                ["Output", "One logit, sigmoid", "Logits [−z, z], softmax (= sigmoid of 2z)"],
                ["Augmentation", "None described", "Random rotation about the radar, ±12°"],
                ["Hardware", "2 × V100, ≈2 h", f"6 × Pascal, ≈{HOURS['v4']:g} h"],
            ],
            [52, 95, 96],
            align_center_from=9,
        )
    )
    s += sub("b", "Training protocol and overfitting control")
    t5_lo, t5_hi = t5_test_range()
    s.append(
        P(
            f"We train on the training partition of all ten years with {v4['val_fraction']:.0%} of "
            "storm episodes held out for validation. Whole episodes are held out, assigned by a hash "
            "of the episode identifier, because samples from one storm are minutes apart and nearly "
            "identical, and splitting them would leak training data into validation. The optimizer "
            f"is AdamW ({cite('Loshchilov and Hutter 2019')}) with a peak learning rate of "
            f"{v4['learning_rate']:g}, weight decay {v4['weight_decay']:g}, a one-epoch linear warmup "
            f"and cosine decay to zero ({cite('Loshchilov and Hutter 2017')}), at {v4['batch_size']} "
            "samples per GPU (192 per update). Regularization comes from dropout "
            f"({v4['dropout']:g}), label smoothing ({v4['label_smooth']:g}) and a random rotation of "
            f"each training sample about the radar by up to ±{v4['augment_az_shift']} azimuth bins "
            "(±12°), which moves a storm within the chip. The strip rotated in from outside the chip "
            "is unobserved and is filled as missing data, up to 24 of the 120 azimuths (20%), a "
            "pattern the model never sees at test time. The sample weights are those of the "
            "reference."
        )
    )
    s.append(
        P(
            "Because we select checkpoints on a validation set rather than by cross-validation, we "
            "guard explicitly against overfitting. After each epoch we compute the gap between "
            "training AUC-PD, accumulated over that epoch's training batches with dropout and "
            "augmentation active, and validation AUC-PD; the chosen checkpoint is the epoch with the best "
            f"validation AUC-PD among those whose gap is at most {v4['max_train_val_gap']:g}, and "
            f"training stops after {v4['stop_after_gap_epochs']} consecutive epochs over that limit. "
            "We call this the gap rule. With augmentation and dropout active, training scores sit "
            "below validation scores early in a run, so the gap starts negative. The rule is a "
            f"safeguard, not a tuned optimum. The limit of {v4['max_train_val_gap']:g} is our own "
            "choice, set before the baseline runs and never tuned; we know of no standard value. "
            "Because the training score is measured with dropout and augmentation on and while "
            "the weights change within the epoch, the gap is a heuristic signal of memorization, "
            "not a measured generalization error, and a different limit could choose different "
            "epochs. A 15-epoch temporal run without the early stop (t5, "
            f"Table 4) shows what it trades: from epoch 10 its gap rose from {T5_GAP[0]:.3f} to "
            f"{T5_GAP[1]:.3f} while its test AUC-PD stayed between {t5_lo:.3f} and {t5_hi:.3f}, "
            "and the "
            "epoch the rule chose was also its best test epoch, so in that run overfitting by this "
            "measure did not lower test skill."
        )
    )
    s += sub("c", "Choosing the configuration")
    s.append(
        P(
            "We settled the configuration by changing one setting at a time (Table 3). On the advice "
            "of our subject-matter expert, A. Knecht Reed, we reduced both the learning rate and the "
            "parameter count rather than enlarge the model, and returned to the reference's width of "
            "48 filters. An earlier, wider series at a learning rate of "
            "5 × 10<super>−4</super> had stalled at the base rate for several epochs in some runs, "
            "and identical configurations differed by 0.04 in test AUC-PD; at "
            "3 × 10<super>−4</super> and 48 filters the model learned from the first epoch. Lowering "
            "dropout from 0.3 to 0.1 then raised the score while keeping the chosen epoch within "
            "the gap rule. Version v4 is our baseline. Because it was picked as the best of four "
            "single runs on the test set, its seed-1234 score is optimistic: over five fresh seeds "
            f"v4 averages {nc_pd['baseline'][0]:.3f}, not 0.538."
        )
    )
    s.append(
        col_table(
            3,
            "Development of the single-frame baseline (seed 1234, all-nulls test view). Each version "
            "changes one setting from the version named; all train 12 epochs with batch 32 per "
            "GPU. Versions were compared on these test scores.",
            [
                ["Version", "Change", "Chosen epoch, gap", "AUC-PD"],
                [
                    "v1",
                    "48 filters, LR 3 × 10<super>−4</super>, dropout 0.3, rotation ±12°, label "
                    "smoothing 0.1, weight decay 0.05",
                    "12, 0.030",
                    "0.521",
                ],
                ["v2", "LR 4 × 10<super>−4</super>", "12, 0.022", "0.518"],
                ["v3", "v1 with dropout 0.2 (v2's rate dropped)", "12, 0.040", "0.525"],
                ["v4", "v3 with dropout 0.1 (baseline)", "11, 0.048", "0.538"],
            ],
            [34, 127, 46, 36],
            align_center_from=2,
        )
    )
    s += sub("d", "Comparison with the published CNN")
    b_vs_p = {k: v["p_baseline_vs_paper"] for k, v in T.items()}
    n_same = sum(1 for p in b_vs_p.values() if p >= 0.05)
    n_hi = sum(1 for k, p in b_vs_p.items() if p < 0.05 and T[k]["baseline"][0] > T[k]["paper"][0])
    n_lo = 12 - n_same - n_hi
    holm_b = holm["p_baseline_vs_paper"]
    holm_sig = [k for k, p in holm_b.items() if p < 0.05]
    tost_eq = [k for k, d in tost.items() if d["p"] < 0.05]
    s.append(
        P(
            "We retrained v4 with seeds 1–5 and scored each run's chosen checkpoint on the full test "
            f"partition (Table 5). Against the published means, {n_same} of the 12 view–metric "
            f"pairs do not differ at p &lt; 0.05, {n_hi} are higher and {n_lo} lower; after "
            "Holm's correction "
            + (
                "only "
                + ", ".join(k.replace("/", " ") for k in holm_sig)
                + " remains"
                + (
                    " (higher)"
                    if all(T[k]["baseline"][0] > T[k]["paper"][0] for k in holm_sig)
                    else ""
                )
                if holm_sig
                else "none remains"
            )
            + ". On the headline score, all-nulls AUC-PD, the reimplementation reaches "
            f"{pm(*nc_pd['baseline'])} against the reference's {pm(*nc_pd['paper'])}, and the "
            f"two are equivalent within ±{tost['NC/AUC-PD']['margin']:.3f} (two one-sided tests, "
            f"{peq(tost['NC/AUC-PD']['p'])}). Equivalence at that margin is shown for "
            + (
                "no other pair"
                if tost_eq == ["NC/AUC-PD"]
                else ", ".join(k.replace("/", " ") for k in tost_eq if k != "NC/AUC-PD")
                + " as well, not for the rest"
            )
            + ": with five seeds per side, the published summaries cannot pin the other "
            "differences down. The margin is wide: it would also admit a baseline "
            f"{tost['NC/AUC-PD']['margin']:.3f} below the published mean, close to the temporal "
            f"model's whole advantage over that mean "
            f"({nc_pd['temporal'][0] - nc_pd['paper'][0]:+.3f}, section 5b), which is why we "
            "measure the temporal model against our own baseline."
            " The reimplementation separates random cells from tornadoes "
            f"better (RC AUC-PD {rc_pd['baseline'][0]:.3f} vs {rc_pd['paper'][0]:.3f}) and "
            f"warnings slightly worse (WC AUC-PD {wc_pd['baseline'][0]:.3f} vs "
            f"{wc_pd['paper'][0]:.3f}). Its chosen checkpoints all met the gap rule (gap "
            f"{mean(gaps_b):.3f} on average, at most {max(gaps_b):.3f})."
        )
    )
    if ref:
        rb = boot.get("baseline-reference", {})
        s.append(
            P(
                "Published summaries mix model differences with differences in evaluation. We "
                "therefore also scored the authors' released weights "
                f"({cite('Hugging Face: tornet-ml/tornado_detector_baseline_v1')}) with our own "
                "pipeline, after converting them to our implementation with the reference's own "
                "input scaling and output. The released model reaches all-nulls AUC-PD "
                f"{ref['NC/AUC-PD']:.3f} and AUC {ref['NC/AUC']:.3f} (published means "
                f"{nc_pd['paper'][0]:.3f} and {T['NC/AUC']['paper'][0]:.3f}), and warnings "
                f"AUC-PD {ref['WC/AUC-PD']:.3f} ({wc_pd['paper'][0]:.3f}), so our scoring "
                "reproduces the published numbers. Its random-cell AUC-PD, "
                f"{ref['RC/AUC-PD']:.3f}, is above the published {pm(*rc_pd['paper'])}; part of "
                "our baseline's random-cell advantage over the published means is therefore "
                "shared by the released model and is not a property of our reimplementation. "
                "Against the released model, our five seeds differ significantly on "
                + (f"{n_ref_sig} of the 12 pairs" if n_ref_sig else "none of the 12 pairs")
                + " in the episode bootstrap (all-nulls AUC-PD "
                f"{bt('baseline-reference', 'NC/AUC-PD')}). The bootstrap holds the released "
                "model fixed, a single seed, so it understates the reference's run-to-run "
                "variation. Its Brier skill score in our pipeline is "
                f"{ref['bss']:.3f}, below the 0.314 the reference paper reports (section 5e). "
                "We conclude that the reimplementation is comparable to the reference on the "
                "headline score and close to it elsewhere, not that it reproduces every published "
                "number. It is the baseline against which we measure the effect of time."
                if rb
                else ""
            )
        )

    # ------------------------------------------------------------------ 4. Temporal model
    s += section(4, "A space–time attention model")
    s += sub("a", "Where to combine the frames")
    s.append(
        P(
            "Storms move: one moving at 10–15 m s<super>−1</super> covers 9–14 km in the 15 min a "
            "sample spans. Along the beam, with 250-m range gates, that is 36–56 grid cells between "
            "frames 1 and 4; across the beam, with 0.5° azimuths, it is about 10–32 cells at "
            "50–100 km from the radar. The same pixel in two frames is therefore usually a "
            "different part of the storm, and a model that combines the frames has to relate "
            "features at different positions. Attention does this by matching content rather than "
            "position: a feature in the latest frame can find the same rotation in an earlier "
            "frame wherever the storm has moved."
        )
    )
    s.append(
        P(
            "We apply it after block 3. The receptive field of the CNN grows to about 16 input "
            "cells after block 2, 44 after block 3 and 100 after block 4; after block 3 the cells "
            "lie 8 input cells apart and see about 44 × 44 cells each,"
            " and the 15 × 30 grid gives 450 tokens per frame, "
            "few enough for full attention across all four frames on 8-GB GPUs. We did not compare "
            "other ways of combining the frames, so this paper shows that attention over the four "
            "frames helps, not that it is the best way to combine them."
        )
    )
    s += sub("b", "Architecture")
    s.append(
        P(
            f"Let <i>x</i><sub>1</sub>, …, <i>x</i><sub>4</sub> be the frames, oldest first "
            f"({cite('Fig. 2b')}). Blocks 1–3 of the CNN, with one set of weights shared across "
            "frames, map each frame to a feature map <i>F<sub>t</sub></i> with 192 channels on the "
            "15 × 30 grid. Each of its 450 cells becomes a token, to which a learned time "
            "embedding <i>τ<sub>t</sub></i> is added, as in video transformers "
            f"({cite('Bertasius et al. 2021')}; {cite('Arnab et al. 2021')}), giving "
            "1800 tokens of width 192. A transformer encoder "
            f"({cite('Vaswani et al. 2017')}) of {t7['temporal']['attention_layers']} layers with "
            f"{t7['temporal']['attention_heads']} heads, a 768-wide GELU feed-forward network "
            f"({cite('Hendrycks and Gimpel 2016')}) and dropout "
            f"{t7['temporal']['attention_dropout']:g} applies full space–time self-attention, in "
            f"which every token attends to every token of every frame ({cite('Bertasius et al. 2021')}; "
            f"{cite('Arnab et al. 2021')}). Its layers are pre-norm "
            f"({cite('Xiong et al. 2020')}): each sublayer adds its output to a residual stream, "
            "<i>z</i> ← <i>z</i> + <i>f</i>(LN(<i>z</i>)). The 450 output tokens of the latest frame "
            "are folded back into a 192 × 15 × 30 map and go through block 4, the head and the global "
            "maximum as in the baseline, so the output is still a likelihood map for the latest "
            "frame. The transformer and the time embedding add 890&nbsp;496 parameters (+19%), to "
            "5&nbsp;555&nbsp;905. The CNN part is trained from random weights together with the "
            "transformer; it is not taken from the trained baseline."
        )
    )
    s += sub("c", "Initializing the transformer")
    dflt, idn = init["default"], init["identity"]
    s.append(
        P(
            "Our first temporal runs used PyTorch's default initialization and a final layer "
            "normalization after the encoder, as is standard. Seeds 1–5 with the early stop on (t1) "
            f"reached an all-nulls test AUC-PD of {pm(*t1)}. We later ran the same seeds 1–5 again "
            "with the early stop off and every epoch kept (t6). The two series share their "
            "configuration until the early stop applies, but training on GPUs is not "
            "deterministic, so the reruns took different paths: they reached "
            f"{pm(*t6)}, and {stall_t6[0]} of these {stall_t6[1]} stalled near the base rate for "
            "several epochs before learning (test AUC-PD below 0.3 after epoch 3; Fig. 3, blue). "
            "t1's checkpoints and training curves no longer exist, so we cannot tell whether any "
            f"of its runs stalled; its scores ({min(T1_SEEDS.values()):.3f}–"
            f"{max(T1_SEEDS.values()):.3f}) are the test AUC-PD logged during training, which for "
            "the single runs we could score both ways agrees with our scoring script to the third "
            "decimal."
        )
    )
    s.append(
        P(
            "To see why some runs stall, we measured what the untrained transformer does to the "
            "latest frame's block-3 features on test samples, for seeds 1–5. With the default "
            "initialization the encoder layers add an update "
            f"{min(r['update_ratio_before_norm'] for r in dflt['per_seed']):.0f}–"
            f"{max(r['update_ratio_before_norm'] for r in dflt['per_seed']):.0f} times the size of "
            "the features themselves (median over tokens of the norm ratio), and after the final "
            f"normalization the output is {dflt['update_ratio'][0]:.0f}–{dflt['update_ratio'][1]:.0f} "
            "times their size with a cosine similarity of "
            f"{dflt['cosine'][0]:.2f} to {dflt['cosine'][1]:.2f} to them: block 4, which "
            "needs the CNN's features to learn from, receives almost none of them, and only "
            "training can restore the path. We therefore start the transformer as the identity. "
            "The output projection of each attention sublayer and the second linear layer of each "
            "feed-forward sublayer, the last operation on each residual branch, are initialized to "
            "zero, and the final normalization is removed. Every sublayer then adds zero, and the "
            "latest frame's block-3 features reach block 4 with only the time embedding added "
            "(initialized with standard deviation 0.02). At initialization, when the CNN's own "
            "features are still small, that embedding is not negligible: the update is "
            f"{idn['update_ratio'][0]:.2f}–{idn['update_ratio'][1]:.2f} times the features, with "
            f"cosine {idn['cosine'][0]:.2f}–{idn['cosine'][1]:.2f}. The model thus starts close to, "
            "not exactly as, an untrained single-frame CNN. The zeroed weights still receive "
            "gradients, so the transformer learns from the first step how much to draw from the "
            "earlier frames. The idea is the one behind zero-initialized residual branches in deep "
            f"networks ({cite('Goyal et al. 2017')}; {cite('Zhang et al. 2019')}; "
            f"{cite('Bachlechner et al. 2021')})."
        )
    )
    s.append(
        P(
            "With identity initialization (t7: five models, numbered 1–5 from here on and "
            "trained with random seeds 6–10 in that order) no model stalled "
            f"({stall_t7[0]} of {stall_t7[1]}), and the five reached {pm(*nc_pd['temporal'])}. "
            f"That spread is the same as t1's (±{t1[1]:.3f}), so identity initialization did not "
            "narrow the spread relative to the default runs that kept the early stop; what it "
            "removed were the stalls, and the mean rose. t7 also differs from t1 in its seeds and "
            "its early stop, and t1's checkpoints no longer exist, so we cannot attribute the "
            "higher mean to the initialization alone. Identity initialization did not remove the "
            "late overfitting either: by epoch 10 the gaps of two t7 models were over the limit "
            "(0.0505 and 0.057), and the gap rule chose earlier epochs for both."
        )
    )
    s.append(
        wide_figure(
            fig("fig_seed_curves.png"),
            3,
            "Training of the temporal model by epoch, one line per seed, with the transformer's "
            "default initialization (blue; t6, seeds 1–5) and the identity initialization (orange; "
            "t7, models 1–5). The two groups differ in their seeds as well as their initialization; all "
            "other settings are equal. (left) Test AUC-PD on the all-nulls "
            "view, with the reference CNN's mean ± standard deviation shaded. (center) AUC-PD on "
            "the held-out validation episodes. (right) The train − validation gap and the 0.05 "
            "limit of the gap rule. Test scores were computed afterwards from the saved "
            "checkpoints and played no part in training or checkpoint selection, but this figure "
            "was among the test results we saw during development.",
        )
    )
    s += sub("d", "Training")
    s.append(
        P(
            "The temporal model keeps the baseline's recipe, with three differences. Four frames do "
            "not fit at 32 samples per GPU in 8 GB, so we use 16 samples with gradients accumulated "
            "over two steps, keeping 192 samples per update. We train for "
            f"{t7['epochs']} epochs instead of 12. The early stop is disabled and every epoch's "
            "checkpoint is kept, but the chosen checkpoint is still the best within the gap rule. "
            "All frames of a sample receive the same random rotation. One model takes about "
            f"{HOURS['t7']:g} h on the six GPUs, {HOURS['t7'] / HOURS['v4']:.1f} times the baseline. "
            "The final configuration is t7's models 1–5; every chosen checkpoint met the gap "
            f"rule (gap {mean(gaps_t):.3f} on average, at most {max(gaps_t):.3f}). The control of "
            "section 5c, t8, uses t7's recipe exactly, with the same five seeds, so each of its "
            "models 1–5 is paired with the t7 model of the same number: it is the "
            "attention model given only the latest frame (the transformer attends over that "
            f"frame's 450 tokens; about {HOURS['t8']:g} h per model)."
        )
    )
    s += sub("e", "Development history")
    s.append(
        P(
            "Table 4 lists every full run of the attention model in the order it was made. The "
            "learning rate did not fix the default model's late overfitting: lowering it worsened "
            "the overfitting, because AdamW's effective weight decay scales with the learning "
            "rate, and raising it gave the best 10-epoch single run but left the late gap "
            "unchanged. Single runs were compared on "
            "their test scores, as for the baseline; the five-seed groups are the results we report."
        )
    )

    def grp(model):
        x = nc(model)
        return pm(*x) if x else "n/a"

    s.append(
        col_table(
            4,
            "Full runs of the attention model (all-nulls test AUC-PD). Single runs used seed 1234; "
            "the others are five-seed groups. t5 trained for 15 epochs without the early stop, to "
            "study overfitting; its score is that of the epoch the gap rule chose. Run names are those "
            "of the configuration files in the code release.",
            [
                ["Run", "Change", "AUC-PD"],
                [
                    "t1",
                    "Attention, 4 frames, LR 3 × 10<super>−4</super>, 10 epochs",
                    f"{SINGLE_RUNS['t1']:.3f}",
                ],
                ["t3", "t1 with LR 2 × 10<super>−4</super>", f"{SINGLE_RUNS['t3']:.3f}"],
                ["t4", "t1 with LR 4 × 10<super>−4</super>", f"{SINGLE_RUNS['t4']:.3f}"],
                ["t1", "Seeds 1–5", pm(*t1)],
                ["t5", "t1 with 15 epochs, no early stop", f"{SINGLE_RUNS['t5']:.3f}"],
                ["t6", "t1, early stop off, seeds 1–5", pm(*t6)],
                ["t7", "t6 with identity initialization, five models", pm(*nc_pd["temporal"])],
                ["t8", "t7 on the latest frame only (control)", grp("t8")],
            ],
            [22, 155, 66],
            align_center_from=2,
        )
    )

    # ------------------------------------------------------------------ 5. Results
    s += section(5, "Results")
    s += sub("a", "Comparison with the single-frame baseline")

    # The main table, laid out as the reference's Table 2, with the released reference model
    # (one model, our pipeline) and the control.
    rows = [["Model", "ACC", "AUC", "AUC-PD", "CSI"]]
    span, bold = [], []
    names = [
        ("paper", "TorNet CNN, published"),
        ("released", "TorNet CNN, released weights*"),
        ("baseline", "Baseline, v4"),
        ("t8", "Attention, 1 frame, t8"),
        ("temporal", "Temporal, t7"),
    ]
    names = [
        (k, lab)
        for k, lab in names
        if k in ("paper", "baseline", "temporal") or (k == "released" and ref) or k in ctrl
    ]
    view_names = {
        "NC": "(NC) All nulls versus confirmed",
        "RC": "(RC) Random versus confirmed",
        "WC": "(WC) Warnings versus confirmed",
    }
    for view in VIEWS3:
        span.append(len(rows))
        rows.append([view_names[view], "", "", "", ""])
        for key, label in names:
            r = [label]
            for j, metric in enumerate(MET4):
                if key == "released":
                    r.append(f"{ref[f'{view}/{metric}']:.4f}")
                    continue
                m, sd = T[f"{view}/{metric}"][key]
                r.append(f"{m:.4f} ({sci(sd)})")
                best = max(T[f"{view}/{metric}"][k][0] for k, _ in names if k != "released")
                if m == best:
                    bold.append((len(rows), j + 1))
            rows.append(r)
    main_table = table(rows, [118, 96, 96, 96, 96], span_rows=span, bold_cells=bold)
    s.append(
        WideFloat(
            [
                tab_caption(
                    5,
                    "Performance on the three views of the TorNet test set. Values are the "
                    "mean over five models trained with different random seeds, with the "
                    "standard deviation in parentheses. The published row is copied from Table 2 "
                    "of Veillette et al. (2025). *The authors' released model, a single set of "
                    "weights, scored with our pipeline (section 3d). t8 is the control of section "
                    "5c, trained with t7's recipe and seeds. Bold marks the best mean "
                    "of the five-seed rows for each metric and view; Table 6 gives the tests.",
                ),
                Spacer(1, 4),
                main_table,
                Spacer(1, 2),
            ]
        )
    )
    tbb = boot["temporal-baseline"]
    n_tb_boot = n_boot_sig("temporal-baseline")
    n_tb_holm = n_sig("p_temporal_vs_baseline", "temporal", "baseline", adjusted=True)
    auc_ns = all(tbb[f"{v}/AUC"]["p"] >= 0.05 for v in VIEWS3)
    s.append(
        P(
            "Against our own baseline, which shares its code, data pipeline, recipe and evaluation, "
            "the temporal model raises AUC-PD on all three views (Tables 5 and 6): by "
            f"{bt('temporal-baseline', 'NC/AUC-PD')} on all nulls, "
            f"{bt('temporal-baseline', 'RC/AUC-PD')} on random cells and "
            f"{bt('temporal-baseline', 'WC/AUC-PD')} on warnings (difference of seed means, 95% "
            "interval over storm episodes and seeds). Over all 12 view–metric pairs it is higher "
            f"in {n_tb_boot} in the episode bootstrap and in {n_tb_holm} by Welch's test over seeds "
            "after Holm's correction. "
            + (
                "ROC AUC rises by only "
                f"{min(tbb[f'{v}/AUC']['diff'] for v in VIEWS3):.3f}–"
                f"{max(tbb[f'{v}/AUC']['diff'] for v in VIEWS3):.3f}, not significant on any view: "
                if auc_ns
                else "ROC AUC changes much less than AUC-PD: "
            )
            + "the two models separate tornadoes from nulls about equally well overall, and differ "
            "in how many false alarms come with their most confident detections (section 5d)."
        )
    )

    def pcell(p, ph, a, b):
        arrow = "+" if a > b else "−"
        txt = f"{pval(p)} ({pval(ph)}) {arrow}"
        return f"<b>{txt}</b>" if ph < 0.05 else txt

    def bcell(pair, key):
        if pair not in boot:
            return "n/a"
        d = boot[pair][key]
        txt = f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
        return f"<b>{txt}</b>" if d["p"] < 0.05 else txt

    prow = [
        [
            "View, metric",
            "Temporal − baseline",
            "Temporal − t8",
            "Temporal vs published",
            "Baseline vs published",
        ]
    ]
    for view in VIEWS3:
        for metric in MET4:
            k = f"{view}/{metric}"
            v = T[k]
            prow.append(
                [
                    f"{view} {metric}",
                    bcell("temporal-baseline", k),
                    bcell("temporal-t8", k),
                    pcell(
                        v["p_temporal_vs_paper"],
                        holm["p_temporal_vs_paper"][k],
                        v["temporal"][0],
                        v["paper"][0],
                    ),
                    pcell(
                        v["p_baseline_vs_paper"],
                        holm["p_baseline_vs_paper"][k],
                        v["baseline"][0],
                        v["paper"][0],
                    ),
                ]
            )
    s.append(
        WideFloat(
            [
                tab_caption(
                    6,
                    "Tests of each difference. Columns 2–3: difference of five-seed means with its "
                    f"95% interval from the paired bootstrap over storm episodes and seeds ({nboot} "
                    "replicates); bold: p &lt; 0.05. Columns 4–5: against the published means, "
                    "Welch's t test p value over seeds, with the Holm-adjusted value for the "
                    "family of 12 in parentheses and the sign of the difference; bold: adjusted "
                    "p &lt; 0.05.",
                ),
                Spacer(1, 4),
                table(prow, [60, 112, 112, 110, 110], align_center_from=1),
                Spacer(1, 2),
            ]
        )
    )

    s += sub("b", "Comparison with the published CNN")
    tp_h = holm["p_temporal_vs_paper"]
    gain_nc = nc_pd["temporal"][0] - nc_pd["paper"][0]
    impl_nc = nc_pd["baseline"][0] - nc_pd["paper"][0]
    gain_rc = rc_pd["temporal"][0] - rc_pd["paper"][0]
    impl_rc = rc_pd["baseline"][0] - rc_pd["paper"][0]
    s.append(
        P(
            "Against the published means, the temporal model's AUC-PD is higher on all nulls, "
            f"{pm(*nc_pd['temporal'])} against {pm(*nc_pd['paper'])} ({peq(p_tp['NC'])}, "
            f"Holm {pval(tp_h['NC/AUC-PD'])}), and on random cells, {pm(*rc_pd['temporal'])} "
            f"against {pm(*rc_pd['paper'])} (Holm {pval(tp_h['RC/AUC-PD'])}). On warnings it is "
            f"{pm(*wc_pd['temporal'])} against {pm(*wc_pd['paper'])}, {peq(p_tp['WC'])}, "
            + (
                "which does not survive Holm's correction " f"({pval(tp_h['WC/AUC-PD'])}). "
                if tp_h["WC/AUC-PD"] >= 0.05
                else f"Holm {pval(tp_h['WC/AUC-PD'])}. "
            )
            + "Its ROC AUC is higher on all three views (Holm p ≤ "
            f"{max(tp_h[f'{v}/AUC'] for v in VIEWS3):.3f}). Maximum CSI and accuracy are higher on "
            "random cells; on the other two views they are not significantly different from the "
            "reference's. Accuracy is a weak measure here: a model that never predicts a tornado "
            "already scores 0.937 on all nulls."
        )
    )
    s.append(
        P(
            "How much of the advantage over the reference comes from the earlier frames, and how "
            "much from our reimplementation and recipe? On all-nulls AUC-PD the temporal model is "
            f"{gain_nc:+.3f} above the published mean and the baseline {impl_nc:+.3f}, so the "
            "advantage does not come from the reimplementation. The part due to the earlier "
            "frames is measured by the control of section 5c, as the difference between the "
            "temporal model and t8, the same transformer and recipe on the latest frame alone: "
            f"{boot['temporal-t8']['NC/AUC-PD']['diff']:+.3f} on all nulls. On random cells the "
            f"temporal model is {gain_rc:+.3f} above the published mean, but the baseline is "
            f"already {impl_rc:+.3f} above, and the released reference scored with our pipeline "
            "is above the published mean there too (section 3d); the part due to the earlier "
            f"frames is {boot['temporal-t8']['RC/AUC-PD']['diff']:+.3f}, with t8 itself "
            f"{T['RC/AUC-PD']['t8'][0] - rc_pd['baseline'][0]:+.3f} against the baseline. The "
            "comparison with our baseline (section 5a) is the cleaner "
            "estimate; the comparison with the published means is the one a reader can repeat "
            "without our models."
        )
    )
    s += sub("c", "Does the model use time?")
    p8 = boot.get("t8-baseline")
    s.append(
        P(
            "Better scores alone do not show that the model uses the history: t7 differs from the "
            "baseline also in its transformer, its 10 epochs and its accumulated batches. A "
            "control trained with t7's exact recipe and seeds separates these (Tables 5 and 7). "
            + (
                "This control, t8, is the attention model given only the latest frame. It scores "
                f"{pm(*nc('t8'))} on all nulls, {bt('t8-baseline', 'NC/AUC-PD')} against the "
                f"baseline, while t7 exceeds it by {bt('temporal-t8', 'NC/AUC-PD')}: "
                + (
                    "the transformer and the recipe without the history give no measurable gain, "
                    "and t7's improvement needs the earlier frames. "
                    if p8 and p8["NC/AUC-PD"]["p"] >= 0.05
                    else "part of t7's improvement comes from the transformer and recipe alone, "
                    "and the rest needs the earlier frames. "
                )
                + "t8 also overfits late as t7 does (its training gap passes the limit by epoch "
                "10 in some seeds), so that behavior comes with the recipe, not the history."
                if nc("t8")
                else ""
            )
        )
    )
    if abl and {"reversed", "other"} <= set(abl["modes"]):
        sp = abl["subsets"]
        s.append(
            P(
                "We also scored each trained t7 model with its earlier frames replaced at inference, "
                "keeping the latest frame (Table 7). With the earlier frames of another test "
                "sample, drawn at random from a different storm episode (realistic history of an "
                "unrelated storm), all-nulls AUC-PD falls by "
                f"{pm(*abl_mode('other')[1])}, to {pm(*abl_mode('other')[0])}, far below the "
                f"single-frame baseline's {nc_pd['baseline'][0]:.3f}: the model relies on the "
                "history of the storm in front of it, and a wrong history misleads it more than "
                "no history would. With copies of the latest frame (a storm that neither moves "
                "nor changes, an input never seen in training) it falls by "
                f"{pm(*abl_mode('static')[1])}. With the three earlier frames in reverse order "
                "(frames 3, 2, 1, then the latest, so only the oldest and the third frame trade "
                "places) it changes "
                + (
                    "by less than 0.001"
                    if abs(abl_mode("reversed")[1][0]) < 0.0005
                    else f"by {-abl_mode('reversed')[1][0]:+.3f}"
                )
                + f" (seed spread ±{abl_mode('reversed')[1][1]:.3f}): swapping the earlier "
                "frames in time does not matter to the model. This is a weak test of order: the "
                "second frame and the latest stay in place, and the learned time embedding that "
                "marks each frame starts near zero (section 4c), so the model may never have "
                "learned to tell the frames apart by time. Whether it can use the direction in "
                "which a storm evolves remains open. The full-input scores reproduce those of "
                "section 5a to within "
                f"{sci(abl['max_abs_diff_vs_compare'])} in every sample's probability."
            )
        )
        if "other_same" in abl["modes"]:
            s.append(
                P(
                    "A variant shows what the model reads there. If the other storm is drawn "
                    "from the same category, so that a tornadic sample receives the earlier "
                    "frames of another tornado and a null those of another null, all-nulls "
                    f"AUC-PD rises to {pm(*abl_mode('other_same')[0])}, above the real "
                    "history's. This is not an ablation, since the donor's frames then carry the "
                    "label, but it shows that the model treats tornadic earlier frames as strong "
                    "evidence, whatever storm they come from. Freezing the storm hurts most for "
                    "tornadoes on the ground in all four frames (AUC-PD skill "
                    f"{subs['ongoing']['temporal']['AUC_PD_skill'][0]:.3f} → "
                    f"{sp['static']['ongoing']['AUC_PD_skill'][0]:.3f}, against "
                    f"{subs['onset']['temporal']['AUC_PD_skill'][0]:.3f} → "
                    f"{sp['static']['onset']['AUC_PD_skill'][0]:.3f} for tornadoes that begin "
                    "inside the window), although a frozen tornadic frame shows the most "
                    "persistent circulation possible; we read the static drop as largely an "
                    "effect of an input unlike any in training, and the random-storm drop as the "
                    "cleaner measure of how much the model depends on the history."
                )
            )
    arows = [["Model or input", "NC", "RC", "WC"]]
    arows.append(["Baseline, v4 (1 frame)"] + [pm(*T[f"{v}/AUC-PD"]["baseline"]) for v in VIEWS3])
    for k, lab in (("t8", "t8: attention, 1 frame"),):
        if k in ctrl:
            arows.append([lab] + [pm(*T[f"{v}/AUC-PD"][k]) for v in VIEWS3])
    arows.append(["t7: real history"] + [pm(*T[f"{v}/AUC-PD"]["temporal"]) for v in VIEWS3])
    if abl:
        for mode, lab in (
            ("static", "t7: latest frame repeated"),
            ("reversed", "t7: earlier frames reversed"),
            ("other", "t7: a random other storm's frames"),
            ("other_same", "t7: same-category storm's frames*"),
        ):
            if mode in abl["modes"]:
                arows.append([lab] + [pm(*abl[f"{v}/AUC-PD"][mode]) for v in VIEWS3])
    s.append(
        WideFloat(
            [
                tab_caption(
                    7,
                    "AUC-PD of the 1-frame control (trained with t7's recipe and seeds) and of t7 with its "
                    "three earlier frames replaced at inference only; five seeds each. *Not an "
                    "ablation: the donor's frames carry the sample's label.",
                ),
                Spacer(1, 4),
                table(arows, [170, 110, 110, 110], align_center_from=1),
                Spacer(1, 2),
            ]
        )
    )

    s += sub("d", "Where the gain comes from")
    cnt = S["subset_counts"]
    s.append(
        P(
            f"The ROC curves of the two models nearly coincide ({cite('Fig. 4')}); the difference is "
            "in the performance diagram, where the temporal model's curve lies above the baseline's "
            "for POD below about 0.6. At a given detection rate it raises fewer false alarms, so its "
            "most confident detections are more often real. To compare detections, each seed "
            "needs a threshold. The maximum CSI of Table 5 uses the best threshold on the test set "
            "itself, as in the reference; here we instead take each seed's CSI-optimal threshold "
            "on its own validation episodes and apply it unchanged to the test set "
            f"({pm(*S['val_thresholds']['baseline'], 2)} for the baseline, "
            f"{pm(*S['val_thresholds']['temporal'], 2)} for the temporal model). At those "
            "thresholds the temporal model reaches a test CSI of "
            f"{pm(*S['csi_at_val_threshold']['temporal'][:2])} against "
            f"{pm(*S['csi_at_val_threshold']['baseline'][:2])} "
            f"for the baseline ({peq(S['csi_at_val_threshold']['p'])}), while the share of "
            "tornadoes detected does not differ significantly: "
            f"{bd_t['POD all tornadoes'][0]:.3f} for the temporal model against "
            f"{bd_b['POD all tornadoes'][0]:.3f} for the baseline "
            f"({peq(bd_p['POD all tornadoes'])}; {cite('Fig. 5')}). The higher CSI comes from "
            "fewer false alarms, not from more detections. The temporal model detects more strong "
            f"tornadoes: POD for EF2+ is {pm(*bd_t['POD EF2+'][:2], 2)} against the baseline's "
            f"{pm(*bd_b['POD EF2+'][:2], 2)} ({peq(bd_p['POD EF2+'])} over seeds), and every "
            f"temporal seed detects all {bd_b['POD EF4'][2]} EF4 samples (baseline "
            f"{bd_b['POD EF4'][0]:.2f}). "
            f"These subsets are smaller than they look: the {cnt['EF4']['samples']} EF4 samples "
            f"come from {cnt['EF4']['tornadoes']} tornadoes in {cnt['EF4']['episodes']} storm "
            f"episodes, and the {cnt['EF2+']['samples']} EF2+ samples from "
            f"{cnt['EF2+']['tornadoes']} tornadoes in {cnt['EF2+']['episodes']} episodes, so p "
            "values over seeds, which treat the samples as fixed, overstate how general the result "
            "is. For weak tornadoes, tornadoes that begin inside the window and those on the "
            "ground in all four frames, the differences are within the seed spread (temporal "
            f"against baseline: EF0–EF1 POD {bd_t['POD EF0-1'][0]:.3f} against "
            f"{bd_b['POD EF0-1'][0]:.3f}, p = {pval(bd_p['POD EF0-1'])}; onset in the window "
            f"{bd_t['POD onset in window'][0]:.3f} against {bd_b['POD onset in window'][0]:.3f}, "
            f"p = {pval(bd_p['POD onset in window'])}; on the ground "
            f"{bd_t['POD ongoing (1111)'][0]:.3f} against {bd_b['POD ongoing (1111)'][0]:.3f}, "
            f"p = {pval(bd_p['POD ongoing (1111)'])})"
            + (
                ", and for weak tornadoes and onsets the temporal model's detection rate is the "
                "lower of the two"
                if bd_t["POD EF0-1"][0] < bd_b["POD EF0-1"][0]
                and bd_t["POD onset in window"][0] < bd_b["POD onset in window"][0]
                else ""
            )
            + "; it ranks the tornadoes on the ground much better, though (Table 8). It flags "
            f"{bd_t['FAR warnings'][0]:.3f} of warning nulls against the baseline's "
            f"{bd_b['FAR warnings'][0]:.3f}, but this difference is within the seed spread "
            f"({peq(bd_p['FAR warnings'])}), as is the one for random cells "
            f"({bd_t['FAR random'][0]:.4f} against {bd_b['FAR random'][0]:.4f}, "
            f"{peq(bd_p['FAR random'])})."
        )
    )
    s.append(
        wide_figure(
            fig("fig_roc_pd.png"),
            4,
            "(left) ROC curves and (right) performance diagram on the all-nulls view, one curve per "
            "seed for the baseline (blue) and the temporal model (orange). Dots mark each seed's "
            "maximum CSI on the test set; shading in the performance diagram shows CSI, and the dashed "
            "line the tornado rate of the test set. The inset enlarges the ROC curves at low false "
            "positive rates.",
        )
    )
    s.append(
        wide_figure(
            fig("fig_breakdown.png"),
            5,
            "(left) Probability of detection by EF rating and by how many frames are tornadic "
            '("onset in window": the tornado begins during the 15 min; "on ground": all four '
            "frames are tornadic), and (right) the fraction of null samples flagged tornadic, both "
            "at each seed's CSI-optimal threshold on its own validation episodes (all nulls), "
            "applied unchanged to the test set. Bars are means over five seeds, whiskers one "
            "standard deviation; n is the number of test samples, which come from far fewer "
            "tornadoes (section 5d).",
        )
    )

    def bsub_txt(name, metric="AUC-PD skill"):
        d = bsub[f"sub:{name}/{metric}"]
        return f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"

    def bsub_sig(name, metric="AUC-PD skill"):
        d = bsub[f"sub:{name}/{metric}"]
        return d["lo"] > 0 or d["hi"] < 0

    bp = {k: bsub[f"sub:{k}/AUC-PD skill"]["p"] for k in ("onset", "EF0-1")}
    s.append(
        P(
            "Table 8 repeats the comparison without thresholds, with one subset of the tornadoes "
            "as positives against all nulls. Because the subsets' base rates differ, we give ROC "
            "AUC, which does not depend on the base rate, and the AUC-PD skill "
            "(AUC-PD − <i>r</i>)/(1 − <i>r</i>) over the subset's base rate <i>r</i>, which is 0 "
            "for no skill; both can be compared across subsets. The largest gains in skill are for "
            f"tornadoes on the ground throughout the window ({bsub_txt('ongoing')}) and for EF2+ "
            f"tornadoes ({bsub_txt('EF2+')}), with intervals from the episode bootstrap. For "
            f"tornadoes that begin inside the window the gain is {bsub_txt('onset')} "
            f"({peq(bp['onset'])}), and for EF0–EF1 {bsub_txt('EF0-1')} ({peq(bp['EF0-1'])}): "
            "smaller, and at or near the edge of what the test set can distinguish from zero. "
            "Weak tornadoes and tornadoes that begin in the window may gain a little in ranking, "
            "without being detected more often at the chosen threshold."
        )
    )
    srows = [
        [
            "Tornadoes",
            "Samples / tornadoes / episodes",
            "AUC, baseline",
            "AUC, temporal",
            "Skill, baseline",
            "Skill, temporal",
            "Skill, T − B",
        ]
    ]
    for key, label in [
        ("onset", "Onset in window"),
        ("ongoing", "On ground, all 4 frames"),
        ("EF0-1", "EF0–EF1"),
        ("EF2+", "EF2 and stronger"),
    ]:
        d, c = subs[key], cnt[key]
        srows.append(
            [
                label,
                f"{c['samples']} / {c['tornadoes']} / {c['episodes']}",
                pm(*d["baseline"]["AUC"]),
                pm(*d["temporal"]["AUC"]),
                pm(*d["baseline"]["AUC_PD_skill"]),
                pm(*d["temporal"]["AUC_PD_skill"]),
                ("<b>" + bsub_txt(key) + "</b>") if bsub_sig(key) else bsub_txt(key),
            ]
        )
    s.append(
        WideFloat(
            [
                tab_caption(
                    8,
                    "Scores with one subset of the tornadoes as positives and all "
                    "29&nbsp;476 nulls as negatives, mean ± standard deviation over five seeds. "
                    "Skill is the AUC-PD skill over the subset's base rate. The last column is the "
                    "temporal − baseline difference in skill with its 95% episode-bootstrap "
                    "interval; bold: the interval excludes zero. The subsets overlap: one tornado "
                    "can appear in both onset and on-ground samples.",
                ),
                Spacer(1, 4),
                table(srows, [74, 76, 58, 58, 58, 58, 122], align_center_from=1),
                Spacer(1, 2),
            ]
        )
    )

    s += sub("e", "Calibration")
    s.append(
        P(
            f"Attribute diagrams ({cite('Hsu and Murphy 1986')}; {cite('Fig. 6')}) show that "
            "both of our models are overconfident: from likelihoods of about 0.3 to 0.9, fewer "
            f"tornadoes occur than predicted. Their Brier skill scores ({cite('Brier 1950')}), "
            "against the training "
            f"partition's tornado rate as in the reference, are {pm(*bss_b)} for the baseline and "
            f"{pm(*bss_t)} for the temporal model"
            + (
                f", against {ref['bss']:.3f} for the released reference model in our pipeline and "
                if ref
                else ", against "
            )
            + "the 0.314 the reference paper reports. The temporal model's gains are in ranking, "
            "not calibration. Nothing in our checkpoint selection rewards calibration, since "
            "AUC-PD depends only on the ranking of the likelihoods. The likelihoods are too high "
            "overall, and the training recipe predicts by how much. Warning nulls count half and "
            "EF2+ tornadoes double in the loss, which raises the tornado rate the model is "
            f"trained toward from {cc['train_rate']:.3f} to {cc['weighted_rate']:.3f}; label "
            f"smoothing of {cc['label_smooth']:g} then maps that rate to "
            f"{cc['label_smooth'] / 2:.2f} + {1 - cc['label_smooth']:.1f} × "
            f"{cc['weighted_rate']:.3f} = {cc['predicted_mean']:.3f}. Our mean likelihoods on the "
            f"test set are {pm(*cc['baseline']['mean_prob'])} (baseline) and "
            f"{pm(*cc['temporal']['mean_prob'])} (temporal). Undoing both effects analytically, "
            "with nothing fitted to data (inverting the smoothing, then rescaling the odds by "
            "the ratio of the unweighted to the weighted tornado odds), raises the Brier skill "
            f"to {pm(*cc['baseline']['bss_undo_both'])} and "
            f"{pm(*cc['temporal']['bss_undo_both'])}, level with the released model. Most of "
            "this comes from the weights: undoing them alone gives "
            f"{pm(*cc['baseline']['bss_undo_weights'])} for the baseline, undoing the smoothing "
            f"alone {pm(*cc['baseline']['bss_undo_smoothing'])}. One question stays open. The "
            "reference's code sets the same sample weights (and no label smoothing), yet the "
            "released model's mean likelihood"
            + (f", {cc['reference_mean_prob']:.3f}," if "reference_mean_prob" in cc else "")
            + f" is close to the unweighted training rate of {cc['train_rate']:.3f}, as if it had "
            "been trained without them; we have not found why."
            + (
                " A logistic recalibration "
                f"({cite('Platt 1999')}), fitted for each seed on that seed's own validation "
                "episodes and applied unchanged to the test set, raises the Brier skill to "
                f"{pm(*recal['baseline']['bss_calibrated'])} and "
                f"{pm(*recal['temporal']['bss_calibrated'])} (Fig. 6, dashed). It is monotone, so "
                "rankings and every score in Table 5 are unchanged."
                if recal
                else ""
            )
        )
    )
    s.append(
        wide_figure(
            fig("fig_reliability.png"),
            6,
            "Attribute diagrams on the test set, one line per seed: observed tornado frequency "
            "against the model's likelihood in ten bins (bins with fewer than 20 samples omitted). "
            "The diagonal is perfect reliability, dotted lines the test set's tornado rate, and "
            "gray shading the region where a bin contributes positive skill"
            + (
                "; dashed lines are the same models after a logistic recalibration fitted on each "
                "seed's validation episodes"
                if recal
                else ""
            )
            + ". Insets: histogram of the likelihoods over all seeds (log scale). BSS is the Brier "
            "skill score against the training partition's tornado rate, mean ± standard "
            "deviation over seeds.",
        )
    )

    # ------------------------------------------------------------------ 6. Discussion
    s += section(6, "Discussion")
    s += sub("a", "What the history adds")
    s.append(
        P(
            "Against our baseline the temporal model is better in AUC-PD on every view, and the "
            "ablations locate the gain: the same transformer and recipe without the earlier "
            "frames do not improve on the baseline, and replacing the earlier frames with another "
            "storm's lowers the score. Against the published CNN, its AUC-PD is higher on all "
            "nulls and random cells and its ROC AUC on all three views; on warnings, the hardest "
            "view, the advantage is not significant after correcting for 12 tests. The gain shows "
            "up in AUC-PD and CSI much more than in ROC AUC: the temporal model ranks its most "
            "confident cases better, rather than separating tornadoes from nulls better overall."
        )
    )
    s.append(
        P(
            "The breakdown in section 5d points to strong tornadoes and tornadoes already on the "
            "ground throughout the window. Both are cases in which the earlier frames contain the "
            "circulation, and stronger tornadoes tend to leave longer and wider damage paths "
            f"({cite('Brooks 2004')}). Forecasters read persistence of a circulation across scans "
            "as evidence, and the ablations are consistent with the model doing something "
            "similar: it reads what the earlier frames contain and treats tornadic earlier frames "
            "as strong evidence. Swapping its earlier frames in time does not change its output, "
            "so we find no evidence that it uses the direction in which the storm evolves, though "
            "that test is weak (section 5c). Which features it reads "
            "remains open; attribution methods applied to the attention would be the next step. "
            "We had expected fewer false alarms on warned storms "
            "that never produce a tornado; the temporal model's false-alarm rate on them is lower, "
            "but not significantly so."
        )
    )
    s.append(
        P(
            "Weak tornadoes, EF0–EF1, make up 81% of the tornadic test samples, and they are not "
            "detected more often, although their ranking may improve slightly. As the TorNet "
            "authors note, many tornadoes are very short-lived: 44% of tornadic samples come from "
            "tornadoes lasting 5 min or less, which the radar's scan rate may not capture "
            f"({cite('Veillette et al. 2025')})."
            " When the signature is present in one scan at most, the earlier frames have "
            "little to add. Detecting these tornadoes better probably needs other inputs, for "
            "instance higher tilts or finer time resolution, rather than more history."
        )
    )
    s += sub("b", "Limitations")
    s += bullets(
        [
            "1) The test partition guided development. Configurations (Tables 3 and 4) were "
            "compared on single-run test scores, and the training curves of Fig. 3 include test "
            "scores. The five-seed groups use fresh seeds, but configuration choice can still "
            "favor our models slightly on this test set; the reference's cross-validation "
            "avoided this.",
            "2) The baseline's evidence of comparability rests on published summaries and on one "
            "released set of weights. With five seeds, equivalence with the published means is "
            "shown only for the headline AUC-PD, and the bootstrap against the released model "
            "ignores the reference's own seed-to-seed variation.",
            "3) We compared no other way of combining the frames under this protocol. Our results "
            "show that the attention model uses the history, not that it uses it better than "
            "another design would.",
            "4) The subset results rest on few storms: the EF2+ results on "
            f"{cnt['EF2+']['tornadoes']} tornadoes in {cnt['EF2+']['episodes']} episodes and the "
            f"EF4 result on {cnt['EF4']['tornadoes']} tornadoes. The maximum CSI and accuracy of "
            "Table 5 use the best threshold on the test set, as in the reference, and are "
            "optimistic; the detection breakdowns use thresholds chosen on validation data.",
            "5) Our raw likelihoods run high because of the sample weights and label smoothing "
            "of the training recipe (section 5e). The recalibration there fixes most of this, but "
            "it has to be fitted anew for every trained model before its likelihoods are read as "
            "probabilities; training without the weights and smoothing would avoid it, at a cost "
            "to ranking we have not measured.",
            f"6) The temporal model costs about {HOURS['t7'] / HOURS['v4']:.1f} times the baseline "
            "to train. At inference, blocks 1–3 run once per frame. If successive samples were "
            "cut at the same place, their output for each scan could be kept and reused for the "
            "next three samples, making the added cost per new scan close to one baseline pass "
            "plus the transformer; a real-time system that re-centers its chips on a moving storm "
            "would have to recompute them for every sample.",
            "7) The model depends on its earlier frames being those of the same storm: with "
            "another storm's history it scores far below the single-frame baseline (section 5c). "
            "In real-time use, a missing, delayed or misaligned earlier scan would need a "
            "fallback, such as the single-frame model.",
            "8) Labels come from storm reports and are imperfect: an unconfirmed warning may have "
            "had a tornado. The frames' stamps are requested times, and the actual scans can be "
            "several minutes earlier.",
        ]
    )
    s += sub("c", "Future work")
    s.append(
        P(
            "The most direct next steps are a series over the number of frames, a stronger test of "
            "whether the model uses the order of the frames (shuffling all of them, or removing the "
            "time embedding), and attribution of what the attention reads in "
            "the earlier frames. Beyond them, our subject-matter expert has suggested starting "
            "from a vision encoder pretrained on large image collections rather than from random "
            "weights; whether such pretraining transfers to polar radar fields is an open question "
            "we intend to test under the same protocol. Since the earlier frames show storms in the "
            "minutes before tornadogenesis, the same architecture could also be trained to predict "
            "a tornado in the next frame, which is the prediction task TorNet was also built for."
        )
    )

    # ------------------------------------------------------------------ 7. Conclusions
    s += section(7, "Conclusions")
    s.append(
        P(
            "We reimplemented the TorNet CNN and showed that it matches the published model's "
            f"headline score, within an equivalence margin of ±{tost_nc['margin']:.3f} (two of the "
            "reference's seed standard deviations),"
            " and scores close to the authors' released weights under our own "
            "pipeline. We then gave it the other three radar volumes that every TorNet sample "
            "contains, through a space–time transformer inserted after its third block, with its "
            "residual branches initialized to zero so that training does not start from features "
            "swamped by random layers. Against our baseline, the resulting model raises AUC-PD on "
            "every view of the test set, and a control with the same transformer and recipe on "
            "one frame does not. Its gains are concentrated in strong tornadoes and in tornadoes "
            "on the ground throughout the window, and they shrink when the storm's history is "
            "frozen or taken from another storm. Fifteen minutes of radar history, "
            "already in the benchmark, is a useful input for tornado detection."
        )
    )

    # ------------------------------------------------------------------ back matter
    s += [ClearFloats() for _ in range(8)]  # no figure of the results after the back matter
    s.append(Spacer(1, 8))
    s.append(
        P(
            "<i>Acknowledgments.</i> The author thanks Akele Knecht Reed, who served as "
            "subject-matter expert throughout this work and guided its direction: her advice to "
            "reduce the learning rate and the model size, rather than grow the model, shaped the "
            "baseline; she supported the decision to pursue a single, better deep model rather "
            "than classical ML or ensembles of models; and she proposed the pretrained-encoder "
            "direction named in section 6c. The author also thanks the TorNet team at MIT Lincoln "
            "Laboratory for releasing the dataset, the reference model, its weights and its code, "
            "without which this comparison would not be possible. Any errors are the author's own.",
            BODY0,
        )
    )
    s.append(Spacer(1, 6))
    s.append(
        P(
            "<i>Data availability statement.</i> TorNet and the reference CNN are available from "
            f"{cite('https://github.com/mit-ll/tornet')}. The code for this work, including the "
            "configuration of every run in Tables 3 and 4, the scoring scripts and the scripts "
            "that produce this paper's figures and statistics, is released under the AGPL-3.0 "
            f"license at {cite('https://github.com/deepnado/deepnado')}. The weights of the five "
            "temporal models (t7, models 1–5, with model 2, the best on validation data, as the "
            "default) are released under the same license at "
            f"{cite('https://huggingface.co/jreed1701/deepnado')}. The weights of the baseline and "
            "control models, the per-sample test probabilities and the training logs from which "
            "the tables are computed are not released; without them, the figures and statistics "
            "cannot be rebuilt without retraining those models.",
            ParagraphStyle("da", parent=BODY0, alignment=TA_LEFT),
        )
    )

    s.append(NeedSpace(260))  # the appendix heading stays with its first table
    s.append(
        P(
            "APPENDIX",
            ParagraphStyle("ap", parent=SEC, alignment=TA_CENTER, fontName="Serif", spaceBefore=14),
        )
    )
    s.append(
        P(
            "<b>Configuration and per-seed results</b>",
            ParagraphStyle("apt", parent=SEC, alignment=TA_CENTER, spaceBefore=0),
        )
    )
    hrows = [
        ["Setting", "Baseline (v4)", "Temporal (t7)", "Control (t8)"],
        ["Frames", "1 (latest)", "4", "1 (latest)"],
        ["Frame combination", "–", "Attention after block 3", "Attention, one frame"],
        [
            "Parameters",
            "4&nbsp;665&nbsp;409",
            "5&nbsp;555&nbsp;905",
            "5&nbsp;555&nbsp;329",
        ],
        [
            "Transformer",
            "–",
            "2 layers, 4 heads, width 192, FFN 768, dropout 0.1, zero-initialized branches",
            "As t7",
        ],
        ["Epochs", str(v4["epochs"]), str(t7["epochs"]), "As t7"],
        ["Samples per update", "32 × 6 GPUs", "16 × 2 steps × 6 GPUs", "As t7"],
        ["Optimizer", "AdamW, 3 × 10<super>−4</super>, w.d. 0.05", "Same", "Same"],
        ["Schedule", "1-epoch warmup, cosine to 0", "Same", "Same"],
        ["Dropout; label smoothing", "0.1; 0.1", "Same", "Same"],
        ["Rotation augmentation", "±24 azimuth bins", "Same, one per sample", "As t7"],
        ["Sample weights", "EF2+ 2.0, warnings 0.5, else 1", "Same", "Same"],
        ["Validation", "10% of episodes", "Same", "Same"],
        ["Gap rule", "0.05; stop after 2", "0.05; no early stop", "As t7"],
        ["Seeds", "1–5", "6–10", "6–10"],
        ["Time per model", "≈1.4 h", "≈5.3 h", "≈1.5 h"],
    ]
    s.append(
        col_table(
            "A1",
            "Training configuration of the models.",
            hrows,
            [52, 60, 66, 65],
            align_center_from=9,
        )
    )
    rows = [["Model, number", "Chosen gap", "AUC", "AUC-PD", "CSI"]]
    groups = [
        ("v4", S["seeds"]["baseline"], S["per_seed"]["baseline"], gaps_b),
        ("t7", S["seeds"]["temporal"], S["per_seed"]["temporal"], gaps_t),
    ]
    for k in ctrl:
        comp = json.load(open(f"logs/compare/{k}_seeds.json"))
        groups.append((k, S["seeds"][k], S["per_seed"][k], gap_stats(comp["paths"].values())))
    for label, seeds, runs, gaps in groups:
        order = sorted(seeds)  # v4 is numbered by its seeds 1-5; t7 and t8 by run, 1-5
        for seed, r, g in sorted(zip(seeds, runs, gaps), key=lambda x: x[0]):
            ncs = r["NC"]
            rows.append(
                [
                    f"{label}, {order.index(seed) + 1}",
                    f"{g:.3f}",
                    f"{ncs['AUC']:.4f}",
                    f"{ncs['AUC_PD_ap']:.4f}",
                    f"{ncs['CSI_max']:.4f}",
                ]
            )
    s.append(
        col_table(
            "A2",
            "Results of each model on the all-nulls test view, with the train − validation gap "
            "of each chosen checkpoint. v4's models are numbered by their seeds (1–5); t7's and "
            "t8's models 1–5 were trained with seeds 6–10, in that order.",
            rows,
            [52, 46, 48, 48, 49],
            align_center_from=1,
        )
    )

    # ------------------------------------------------------------------ references
    s.append(
        P(
            "REFERENCES",
            ParagraphStyle("rh", parent=SEC, alignment=TA_CENTER, fontName="Serif", spaceBefore=12),
        )
    )
    for r in REFERENCES:
        s.append(P(r, REF))

    doc = PaperDoc(
        args.output,
        title_block,
        title=TITLE,
        author=AUTHOR,
        subject="Tornado detection with multi-frame radar on TorNet",
    )
    doc.build(s)
    if doc.float_queue:
        raise SystemExit(f"{len(doc.float_queue)} floats were never placed")
    print(f"wrote {args.output} ({doc.page} pages)")


REFERENCES = [
    "Arnab, A., M. Dehghani, G. Heigold, C. Sun, M. Lučić, and C. Schmid, 2021: ViViT: A video "
    "vision transformer. <i>Proc. IEEE/CVF Int. Conf. on Computer Vision</i>, 6836–6846.",
    "Bachlechner, T., B. P. Majumder, H. Mao, G. Cottrell, and J. McAuley, 2021: ReZero is all "
    "you need: Fast convergence at large depth. <i>Proc. 37th Conf. on Uncertainty in "
    "Artificial Intelligence</i>, PMLR, 161, 1352–1361.",
    "Bertasius, G., H. Wang, and L. Torresani, 2021: Is space-time attention all you need for "
    "video understanding? <i>Proc. 38th Int. Conf. on Machine Learning</i>, PMLR, 139, 813–824.",
    "Brier, G. W., 1950: Verification of forecasts expressed in terms of probability. <i>Mon. "
    "Wea. Rev.</i>, <b>78</b>, 1–3, "
    "https://doi.org/10.1175/1520-0493(1950)078&lt;0001:VOFEIT&gt;2.0.CO;2.",
    "Brooks, H. E., 2004: On the relationship of tornado path length and width to intensity. "
    "<i>Wea. Forecasting</i>, <b>19</b>, 310–319, "
    "https://doi.org/10.1175/1520-0434(2004)019&lt;0310:OTROTP&gt;2.0.CO;2.",
    "Cintineo, J. L., M. J. Pavolonis, J. M. Sieglaff, L. Cronce, and J. Brunner, 2020: NOAA "
    "ProbSevere v2.0—ProbHail, ProbWind, and ProbTor. <i>Wea. Forecasting</i>, <b>35</b>, "
    "1523–1543, https://doi.org/10.1175/WAF-D-19-0242.1.",
    "Dueben, P. D., M. G. Schultz, M. Chantry, D. J. Gagne II, D. M. Hall, and A. McGovern, "
    "2022: Challenges and benchmark datasets for machine learning in the atmospheric sciences: "
    "Definition, status, and outlook. <i>Artif. Intell. Earth Syst.</i>, <b>1</b>, e210002, "
    "https://doi.org/10.1175/AIES-D-21-0002.1.",
    "Efron, B., and R. J. Tibshirani, 1993: <i>An Introduction to the Bootstrap</i>. Chapman and "
    "Hall, 436 pp.",
    "Falcon, W., and The PyTorch Lightning team, 2019: PyTorch Lightning. GitHub, "
    "https://github.com/Lightning-AI/pytorch-lightning.",
    "Goyal, P., and Coauthors, 2017: Accurate, large minibatch SGD: Training ImageNet in 1 hour. "
    "arXiv, 1706.02677.",
    "Hendrycks, D., and K. Gimpel, 2016: Gaussian error linear units (GELUs). arXiv, "
    "1606.08415.",
    "Holm, S., 1979: A simple sequentially rejective multiple test procedure. <i>Scand. J. "
    "Stat.</i>, <b>6</b>, 65–70.",
    "Hsu, W.-R., and A. H. Murphy, 1986: The attributes diagram: A geometrical framework for "
    "assessing the quality of probability forecasts. <i>Int. J. Forecasting</i>, <b>2</b>, "
    "285–293, https://doi.org/10.1016/0169-2070(86)90048-8.",
    "Lagerquist, R., A. McGovern, C. R. Homeyer, D. J. Gagne II, and T. Smith, 2020: Deep "
    "learning on three-dimensional multiscale data for next-hour tornado prediction. <i>Mon. "
    "Wea. Rev.</i>, <b>148</b>, 2837–2861, https://doi.org/10.1175/MWR-D-19-0372.1.",
    "Liu, R., J. Lehman, P. Molino, F. Petroski Such, E. Frank, A. Sergeev, and J. Yosinski, "
    "2018: An "
    "intriguing failing of convolutional neural networks and the CoordConv solution. "
    "<i>Advances in Neural Information Processing Systems</i>, <b>31</b>.",
    "Loshchilov, I., and F. Hutter, 2017: SGDR: Stochastic gradient descent with warm restarts. "
    "<i>Int. Conf. on Learning Representations</i>.",
    "Loshchilov, I., and F. Hutter, 2019: Decoupled weight decay regularization. <i>Int. Conf. "
    "on Learning Representations</i>.",
    "Mitchell, E. D., S. V. Vasiloff, G. J. Stumpf, A. Witt, M. D. Eilts, J. T. Johnson, and "
    "K. W. Thomas, 1998: The National Severe Storms Laboratory tornado detection algorithm. "
    "<i>Wea. Forecasting</i>, <b>13</b>, 352–366, "
    "https://doi.org/10.1175/1520-0434(1998)013&lt;0352:TNSSLT&gt;2.0.CO;2.",
    "NCEI, 2024: Storm Events Database. NOAA National Centers for Environmental Information, "
    "https://www.ncdc.noaa.gov/stormevents/.",
    "Paszke, A., and Coauthors, 2019: PyTorch: An imperative style, high-performance deep "
    "learning library. <i>Advances in Neural Information Processing Systems</i>, <b>32</b>.",
    "Platt, J., 1999: Probabilistic outputs for support vector machines and comparisons to "
    "regularized likelihood methods. <i>Advances in Large Margin Classifiers</i>, MIT Press, "
    "61–74.",
    "Roebber, P. J., 2009: Visualizing multiple measures of forecast quality. <i>Wea. "
    "Forecasting</i>, <b>24</b>, 601–608, https://doi.org/10.1175/2008WAF2222159.1.",
    "Schuirmann, D. J., 1987: A comparison of the two one-sided tests procedure and the power "
    "approach for assessing the equivalence of average bioavailability. <i>J. Pharmacokinet. "
    "Biopharm.</i>, <b>15</b>, 657–680.",
    "Simonyan, K., and A. Zisserman, 2014: Very deep convolutional networks for large-scale "
    "image recognition. arXiv, 1409.1556.",
    "Srivastava, N., G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, 2014: "
    "Dropout: A simple way to prevent neural networks from overfitting. <i>J. Mach. Learn. "
    "Res.</i>, <b>15</b>, 1929–1958.",
    "Szegedy, C., V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, 2016: Rethinking the "
    "Inception architecture for computer vision. <i>Proc. IEEE Conf. on Computer Vision and "
    "Pattern Recognition</i>, 2818–2826.",
    "Vaswani, A., N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and "
    "I. Polosukhin, 2017: Attention is all you need. <i>Advances in Neural Information "
    "Processing Systems</i>, <b>30</b>.",
    "Veillette, M. S., J. M. Kurdzo, P. M. Stepanian, J. Y. N. Cho, T. Reis, S. Samsi, J. "
    "McDonald, and N. Chisler, 2025: A benchmark dataset for tornado detection and "
    "prediction using full-resolution polarimetric weather radar data. <i>Artif. Intell. Earth "
    "Syst.</i>, <b>4</b>, e240006, https://doi.org/10.1175/AIES-D-24-0006.1.",
    "Welch, B. L., 1947: The generalization of ‘Student's’ problem when several "
    "different population variances are involved. <i>Biometrika</i>, <b>34</b>, 28–35.",
    "Xiong, R., and Coauthors, 2020: On layer normalization in the transformer architecture. "
    "<i>Proc. 37th Int. Conf. on Machine Learning</i>, PMLR, 119, 10524–10533.",
    "Zhang, H., Y. N. Dauphin, and T. Ma, 2019: Fixup initialization: Residual learning "
    "without normalization. <i>Int. Conf. on Learning Representations</i>.",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--figures", default="logs/paper", help="paper_figures.py output directory")
    ap.add_argument("-o", "--output", default="docs/paper/deepnado-temporal-paper.pdf")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    build(args)


if __name__ == "__main__":
    main()
