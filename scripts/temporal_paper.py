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

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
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


def P(text, style=BODY):
    return Paragraph(text, style)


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


def float_height(items):
    return sum(f.wrap(FULL_W, PAGE_H)[1] for f in items)


class PaperDoc(BaseDocTemplate):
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
            while self.float_queue:
                h = float_height(self.float_queue[0]) + FLOAT_GAP
                if self.page_floats and used + h > 0.72 * BODY_H:
                    break
                self.page_floats.append((self.float_queue.pop(0), h))
                used += h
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
            cells.append(Paragraph(txt, st) if isinstance(c, str) else c)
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


class NeedSpace(Flowable):
    """Moves to the next column unless h points are left, so a heading never ends a column."""

    def __init__(self, h):
        super().__init__()
        self.h = h

    def wrap(self, aw, ah):
        return (0, 0) if ah >= self.h else (0, ah + 1)

    def split(self, aw, ah):
        return []

    def draw(self):
        pass


def section(n, title):
    return [NeedSpace(95), P(f"{n}. {title}", SEC)]


def sub(letter_, title):
    return [NeedSpace(55), P(f"{letter_}. {title}", SUB)]


def subsub(n, title):
    return [NeedSpace(50), P(f"{n}) {sc(title)}", SUBSUB)]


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
    p_auc = max(T[f"{v}/AUC"]["p_temporal_vs_paper"] for v in ("NC", "RC", "WC"))
    n_t_vs_b = sum(
        1
        for k, v in T.items()
        if v["p_temporal_vs_baseline"] < 0.05 and v["temporal"][0] > v["baseline"][0]
    )
    t6 = S["t6_nc_auc_pd"]
    bd_b, bd_t = S["breakdown"]["baseline"], S["breakdown"]["temporal"]
    sub_pd = S["auc_pd_subsets"]
    abl = S.get("ablation")
    abl_nc = abl["NC/AUC-PD"] if abl else None
    bss_b, bss_t = S["bss"]["baseline"], S["bss"]["temporal"]
    ex = S.get("example")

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
    abstract = (
        f"{sc('ABSTRACT:', 9)} The TorNet benchmark released 203&nbsp;133 full-resolution, "
        "polarimetric WSR-88D radar samples together with a convolutional neural network (CNN) that "
        "detects tornadoes from a single radar volume. Every TorNet sample, however, holds four "
        "volumes spanning 15 min, and the way a storm evolves across them is information the "
        "published model discards. We make two contributions. First, we reimplement the TorNet "
        "CNN in PyTorch and show, under the benchmark's own protocol (five random seeds, three "
        "views of the test set, four metrics), that the reimplementation is statistically "
        "comparable to the published model: on the headline all-nulls view, its area under the "
        f"performance diagram (AUC-PD) is {pm(*nc_pd['baseline'])} against the published "
        f"{pm(*nc_pd['paper'])} (Welch p = {T['NC/AUC-PD']['p_baseline_vs_paper']:.2f}). "
        "Second, we extend the CNN with a space–time transformer that lets mid-level features "
        "of the latest volume attend to all four volumes, and we show that initializing the "
        "transformer as the identity, so that training starts from the single-frame model, is "
        "what makes it train reliably: it cuts the seed-to-seed spread in AUC-PD from "
        f"±{t6[1]:.3f} to ±{nc_pd['temporal'][1]:.3f}. The temporal model exceeds the "
        "published CNN in AUC-PD on all three test views "
        f"({nc_pd['temporal'][0]:.3f} vs {nc_pd['paper'][0]:.3f}, "
        f"{rc_pd['temporal'][0]:.3f} vs {rc_pd['paper'][0]:.3f} and "
        f"{wc_pd['temporal'][0]:.3f} vs {wc_pd['paper'][0]:.3f}; all p &lt; 0.05) "
        f"and in ROC AUC on all three (p ≤ {p_auc:.3f}), and it improves on our own single-frame "
        f"baseline in {n_t_vs_b} of 12 view–metric pairs. The gain is concentrated in strong "
        "tornadoes, whose probability of detection at the CSI-optimal threshold rises from "
        f"{bd_b['POD EF2+'][0]:.2f} to {bd_t['POD EF2+'][0]:.2f} for EF2 and stronger, and in "
        "fewer false alarms on storms under tornado warnings; weak EF0–EF1 tornadoes are not "
        "detected more often. "
        + (
            "Replacing the three earlier volumes with copies of the latest one at inference "
            f"lowers AUC-PD by {abl_nc['drop'][0]:.3f}, confirming that the model draws on the "
            "storm's history."
            if abl
            else ""
        )
    )
    significance = (
        f"{sc('SIGNIFICANCE STATEMENT:', 9)} Forecasters do not judge a storm from one radar "
        "scan: they loop several scans to see whether a rotation is holding together, "
        "tightening or falling apart. Machine-learning tornado detectors trained on the public "
        "TorNet dataset have so far looked at one scan only. We show that a model that sees the "
        "last 15 min of radar data, four scans, detects tornadoes more reliably than the "
        "published single-scan model, especially strong tornadoes, and raises fewer false "
        "alarms on storms that look threatening but do not produce a tornado. We also show, "
        "before making that claim, that our own single-scan version reproduces the published "
        "results, so the improvement can be attributed to the use of time."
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
            "overfitting control and evaluated with the benchmark's protocol, that is statistically "
            "comparable to the published model (section 3).",
            "2) A temporal model that runs the CNN's first three blocks on each of the four frames "
            "and combines them with a small space–time transformer, together with an identity "
            "initialization that we found necessary for it to train reliably (section 4).",
            "3) A five-seed comparison with the published CNN and with our own baseline, showing "
            "where the temporal model matches the reference, where it beats it, and, from a "
            "breakdown by tornado strength, null category and an inference-time ablation, why "
            "(sections 5 and 6).",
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
            "range-folding mask. Each sample has four frames stamped exactly 300 s apart, so it "
            "spans 15 min, and every frame carries its own tornado label; the sample's label is that "
            "of the last frame. Samples fall into three categories (Table 1): confirmed tornadoes "
            "from the NCEI Storm Events Database, tornado warnings that were not confirmed, and "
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
                "detects at its own CSI-optimal threshold and that no baseline seed does; it is not "
                "typical.",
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
            "tornado probability, so that the model may find a tornado anywhere in the chip.".replace(
                "[Fig. 2a]", cite("Fig. 2a")
            )
        )
    )
    s.append(
        P(
            "The published model was trained in Keras with binary cross-entropy, label smoothing "
            f"({cite('Szegedy et al. 2016')}), and per-sample weights of 2.0 for tornadoes rated EF2 "
            "or stronger and 0.5 for warning cases. Fivefold cross-validation on the training "
            "partition set the number of epochs to 9, and the final model was retrained on all "
            "training data. Five such models, differing only in their random seed, were trained on "
            "two V100 GPUs at about 2 h each, and the paper reports their mean and standard "
            "deviation."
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
            "block 4 and the head. The transformer starts as the identity (section 4c), so at "
            "initialization (b) computes exactly (a) on the latest frame.",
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
            "over all thresholds. We compute AUC-PD as the step-wise sum also known as average "
            "precision; the trapezoidal rule changes it by less than 2 × 10<super>−4</super>."
        )
    )
    s.append(
        P(
            "Scores are reported on three views of the test partition: all nulls versus confirmed "
            "(NC, 31&nbsp;467 samples), random cells versus confirmed (RC, which drops the warnings) "
            "and warnings versus confirmed (WC, the hardest, which drops the random cells). As in the "
            "reference, each number is the mean over five models trained with different random "
            "seeds, with the sample standard deviation. To compare two sets of five seeds we use "
            f"Welch's unequal-variance t test ({cite('Welch 1947')}); against the reference we can "
            "use only its published means and deviations, which is exactly what this test needs. "
            'With five seeds per side only fairly large differences reach p &lt; 0.05, so "not '
            "significant\" means the two models are within each other's run-to-run variation."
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
            "1 channels), the same normalization constants and the same global-maximum output; at 48 "
            "filters it has 4&nbsp;665&nbsp;409 trainable parameters. We read the netCDF files with "
            "the netCDF4 library and, because decompressing them, not the GPUs, limited training "
            "speed, we first convert the benchmark into an uncompressed float16 memory-mapped cache. "
            "Models are trained with distributed data parallelism on one workstation with six NVIDIA "
            "Pascal GPUs (four GTX 1080 and two GTX 1070, 8 GB each); one single-frame model takes "
            "about 1.4 h. Table 2 lists the remaining differences from the reference."
        )
    )
    s.append(
        col_table(
            2,
            "Differences between the reference CNN and our reimplementation. The reference's "
            "optimizer, learning rate and dropout rate are not stated in its text.",
            [
                ["Aspect", "Reference CNN", "This work"],
                ["Framework", "Keras", "PyTorch Lightning"],
                [
                    "Training data",
                    "All of train",
                    "Train minus 10% of storm episodes, held out for " "validation",
                ],
                ["Epochs", "9 (fivefold CV)", "12, under the gap rule"],
                ["Checkpoint", "Last epoch", "Best validation AUC-PD within the gap rule"],
                [
                    "Optimizer",
                    "Not stated",
                    "AdamW, 3 × 10<super>−4</super>, weight decay 0.05, " "warmup + cosine decay",
                ],
                ["Label smoothing", "10%–20%", "10%"],
                ["Sample weights", "EF2+ 2.0, warnings 0.5", "Same"],
                ["Augmentation", "None described", "Random rotation about the radar, ±12°"],
                ["Hardware", "2 × V100, ≈2 h", "6 × Pascal, ≈1.4 h"],
            ],
            [56, 66, 121],
            align_center_from=9,
        )
    )
    s += sub("b", "Training protocol and overfitting control")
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
            "(±12°), which moves a storm within the chip without changing its physics. The sample "
            "weights are those of the reference."
        )
    )
    s.append(
        P(
            "Because we select checkpoints on a validation set rather than by cross-validation, we "
            "guard explicitly against overfitting. After each epoch we compute the gap between "
            "training and validation AUC-PD; the chosen checkpoint is the epoch with the best "
            f"validation AUC-PD among those whose gap is at most {v4['max_train_val_gap']:g}, and "
            f"training stops after {v4['stop_after_gap_epochs']} consecutive epochs over that limit. "
            "We call this the gap rule. With augmentation and dropout active, training scores sit "
            "below validation scores early in a run, so the gap starts negative."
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
            "the gap rule. Version v4 is our baseline."
        )
    )
    s.append(
        col_table(
            3,
            "Development of the single-frame baseline (seed 1234, all-nulls test view). Each version "
            "changes one setting from the one before; all train 12 epochs with batch 32 per GPU.",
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
                ["v3", "v1 with dropout 0.2", "12, 0.040", "0.525"],
                ["v4", "Dropout 0.1 (baseline)", "11, 0.048", "0.538"],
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
    s.append(
        P(
            "We retrained v4 with seeds 1–5 and scored each run's chosen checkpoint on the full test "
            f"partition (Table 5, Fig. 4). Of the 12 view–metric pairs, {n_same} are not "
            f"significantly different from the reference, {n_hi} are higher and {n_lo} lower. On the "
            f"headline score, all-nulls AUC-PD, the reimplementation reaches {pm(*nc_pd['baseline'])} "
            f"against the reference's {pm(*nc_pd['paper'])} (p = "
            f"{T['NC/AUC-PD']['p_baseline_vs_paper']:.2f}). It separates random cells from tornadoes "
            f"somewhat better (RC AUC-PD {rc_pd['baseline'][0]:.3f} vs {rc_pd['paper'][0]:.3f}) and "
            f"warnings slightly worse (WC AUC-PD {wc_pd['baseline'][0]:.3f} vs "
            f"{wc_pd['paper'][0]:.3f}, p = {T['WC/AUC-PD']['p_baseline_vs_paper']:.3f}). The largest "
            "difference in either direction is 0.03, against seed-to-seed deviations of about "
            "0.01. Its chosen checkpoints all met the gap rule (gap "
            f"{mean(gaps_b):.3f} on average, at most {max(gaps_b):.3f}). We conclude that the "
            "reimplementation is comparable to the published CNN. It is the baseline against which "
            "we measure the effect of time."
        )
    )

    # ------------------------------------------------------------------ 4. Temporal model
    s += section(4, "A space–time attention model")
    s += sub("a", "Where to combine the frames")
    s.append(
        P(
            "Storms move, typically at 10–15 m s<super>−1</super>, or 9–14 km in the 15 min a sample "
            "spans. With 250-m range gates and 0.5° azimuths, that is a shift of roughly 35–55 grid "
            "cells between frames 1 and 4. The same pixel in two frames is therefore usually a "
            "different part of the storm, and differencing or stacking frames as input channels "
            "(early fusion) mostly encodes motion, which a 3 × 3 filter cannot undo. Each block of the "
            "CNN halves the grid, and a filter's receptive field grows to about 14 cells after block "
            "2, 40 after block 3 and 90 after block 4."
        )
    )
    s.append(
        P(
            "We considered five ways to combine the frames: early fusion; late fusion after block "
            f"3; a (2+1)D convolution in blocks 1–2 ({cite('Tran et al. 2018')}); a convolutional LSTM "
            f"({cite('Shi et al. 2015')}); and attention. Attention matches content rather than "
            "position: a feature in the latest frame can find the same rotation in an earlier frame "
            "wherever the storm has moved. We apply it after block 3, where each grid cell already "
            "summarizes an 8 × 8 patch of the input and the 15 × 30 grid gives 450 tokens per frame, "
            "few enough for full attention across all four frames on 8-GB GPUs. We implemented the "
            "attention model and, as a comparison, the (2+1)D convolution (Table 4); attention was "
            "better and is the model studied here."
        )
    )
    s += sub("b", "Architecture")
    s.append(
        P(
            f"Let <i>x</i><sub>1</sub>, …, <i>x</i><sub>4</sub> be the frames, oldest first "
            f"({cite('Fig. 2b')}). Blocks 1–3 of the CNN, with one set of weights shared across "
            "frames, map each frame to a feature map <i>F<sub>t</sub></i> with 192 channels on the "
            "15 × 30 grid. Each of its 450 cells becomes a token, to which a learned time "
            f"embedding <i>τ<sub>t</sub></i> is added ({cite('Dosovitskiy et al. 2021')}), giving "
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
            "maximum exactly as in the baseline, so the output is still a likelihood map for the "
            "latest frame. The transformer and the time embedding add 890&nbsp;496 parameters "
            "(+19%), to 5&nbsp;555&nbsp;905."
        )
    )
    s += sub("c", "Starting from the single-frame model")
    s.append(
        P(
            "Our first temporal runs used PyTorch's default initialization and a final layer "
            "normalization after the encoder, as is standard. Over seeds 1–5 their all-nulls test "
            f"AUC-PD was {pm(*t6)}, about five times the spread of the baseline, and two seeds stalled "
            "near the base rate for three to four epochs before learning (Fig. 3, blue). We traced this to "
            "the start of training. A randomly initialized encoder adds updates two to five times "
            "larger than the CNN features it sits on, and the final normalization rescales every "
            "token, so block 4, which needs CNN features to learn from, starts from what is mostly "
            "noise. Whether and when a run escapes depends on the seed."
        )
    )
    s.append(
        P(
            "We therefore start the transformer as the identity. The output projection of each "
            "attention sublayer and the second linear layer of each feed-forward sublayer, the last "
            "operation on each residual branch, are initialized to zero, and the final normalization "
            "is removed. Every sublayer then adds exactly zero, the latest frame's block-3 features "
            "reach block 4 unchanged apart from a small time embedding (initialized with standard "
            "deviation 0.02), and the model starts as the single-frame CNN. The zeroed weights still "
            "receive gradients, so the transformer learns from the first step how much to draw "
            "from the earlier frames. The idea is the one behind zero-initialized residual branches "
            f"in deep networks ({cite('Goyal et al. 2017')}; {cite('Zhang et al. 2019')}; "
            f"{cite('Bachlechner et al. 2021')}). It cut the seed-to-seed spread to "
            f"±{nc_pd['temporal'][1]:.3f}, the same as the reference's ±{nc_pd['paper'][1]:.3f}, "
            "and removed the stalls (Fig. 3, orange)."
        )
    )
    s.append(
        wide_figure(
            fig("fig_seed_curves.png"),
            3,
            "Training of the temporal model by epoch, one line per seed, with the transformer's "
            "default initialization (blue; seeds 1–5) and the identity initialization (orange; "
            "seeds 6–10); all other settings are equal. (left) Test AUC-PD on the all-nulls view, "
            "with the reference CNN's mean ± standard deviation shaded. (center) AUC-PD on the "
            "held-out validation episodes. (right) The train − validation gap and the 0.05 limit "
            "of the gap rule. Test scores were computed afterwards from the saved checkpoints and "
            "played no part in training or checkpoint selection.",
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
            "All frames of a sample receive the same random rotation. One model takes about 5 h on "
            "the six GPUs, 3.5 times the baseline. The final configuration was trained with seeds "
            f"6–10; every chosen checkpoint met the gap rule (gap {mean(gaps_t):.3f} on average, "
            f"at most {max(gaps_t):.3f})."
        )
    )
    s += sub("e", "Development history")
    s.append(
        P(
            "Table 4 lists every full temporal run in the order it was made. Two lessons shaped the "
            "final model. First, the (2+1)D convolution scored below the attention model and the "
            "reference, so we stopped evaluating it. Second, the learning rate did not fix the "
            "default model's late overfitting and seed sensitivity: lowering it worsened the "
            "overfitting, because AdamW's effective weight decay scales with the learning rate, and "
            "raising it gave the best single run but left the late gap unchanged. The cause was the "
            "initialization (section 4c)."
        )
    )
    s.append(
        col_table(
            4,
            "Full runs of the temporal model (all-nulls test AUC-PD). t1–t4 used seed 1234; t6 and "
            "t7 are five-seed groups. t5, a 15-epoch study of overfitting, is not a candidate and is "
            "omitted.",
            [
                ["Run", "Change", "AUC-PD"],
                ["t1", "Attention, 4 frames, LR 3 × 10<super>−4</super>, 10 epochs", "0.555"],
                ["t2", "t1 with the (2+1)D convolution", "0.520"],
                ["t3", "t1 with LR 2 × 10<super>−4</super>", "0.548"],
                ["t4", "t1 with LR 4 × 10<super>−4</super>", "0.568"],
                ["t6", "t1, early stop off, seeds 1–5", pm(*t6)],
                ["t7", "t6 with identity initialization, seeds 6–10", pm(*nc_pd["temporal"])],
            ],
            [22, 155, 66],
            align_center_from=2,
        )
    )

    # ------------------------------------------------------------------ 5. Results
    s += section(5, "Results")
    s += sub("a", "Comparison with the published CNN")

    # The main table, laid out as the reference's Table 2.
    rows = [["Model", "ACC", "AUC", "AUC-PD", "CSI"]]
    span, bold = [], []
    names = [
        ("paper", "TorNet CNN (reference)"),
        ("baseline", "Baseline, v4 (ours)"),
        ("temporal", "Temporal, t7 (ours)"),
    ]
    view_names = {
        "NC": "(NC) All nulls versus confirmed",
        "RC": "(RC) Random versus confirmed",
        "WC": "(WC) Warnings versus confirmed",
    }
    for view in ("NC", "RC", "WC"):
        span.append(len(rows))
        rows.append([view_names[view], "", "", "", ""])
        for key, label in names:
            r = [label]
            for j, metric in enumerate(("ACC", "AUC", "AUC-PD", "CSI")):
                m, sd = T[f"{view}/{metric}"][key]
                r.append(f"{m:.4f} ({sci(sd)})")
                best = max(T[f"{view}/{metric}"][k][0] for k, _ in names)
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
                    "standard deviation in parentheses. The reference row is copied from Table 2 "
                    "of Veillette et al. (2025). Bold marks the best mean for each metric and "
                    "view; Table 6 gives the significance of each difference.",
                ),
                Spacer(1, 4),
                main_table,
                Spacer(1, 2),
            ]
        )
    )
    t_vs_p = {k: v["p_temporal_vs_paper"] for k, v in T.items()}
    s.append(
        P(
            "Table 5 and Fig. 4 compare the temporal model with the reference. Its AUC-PD is higher "
            f"on all three views: {pm(*nc_pd['temporal'])} against {pm(*nc_pd['paper'])} on all nulls "
            f"(p = {p_tp['NC']:.3f}), {pm(*rc_pd['temporal'])} against {pm(*rc_pd['paper'])} on random "
            f"cells ({peq(p_tp['RC'])}) and {pm(*wc_pd['temporal'])} against "
            f"{pm(*wc_pd['paper'])} on warnings (p = {p_tp['WC']:.3f}). Its ROC AUC is also higher "
            f"on all three (p ≤ {p_auc:.3f}). Maximum CSI is higher on random cells "
            f"({peq(t_vs_p['RC/CSI'])}); on the other two views its mean is higher but not "
            f"significantly so (p = {t_vs_p['NC/CSI']:.2f} and {t_vs_p['WC/CSI']:.2f}). Maximum "
            "accuracy equals the reference's on all nulls and warnings and is higher on random cells. "
            "Accuracy is a weak measure here: a model that never predicts a tornado already scores "
            "0.937 on all nulls."
        )
    )
    s.append(
        wide_figure(
            fig("fig_metrics.png"),
            4,
            "The scores of Table 5, as mean ± one standard deviation over five seeds, by view (rows) "
            "and metric (columns). The p value in each panel is Welch's test of the temporal model "
            "against the reference CNN.",
        )
    )
    prow = [
        ["View, metric", "Temporal vs reference", "Temporal vs baseline", "Baseline vs reference"]
    ]
    for view in ("NC", "RC", "WC"):
        for metric in ("ACC", "AUC", "AUC-PD", "CSI"):
            v = T[f"{view}/{metric}"]

            def cell(p, a, b):
                arrow = "+" if a > b else "−"
                txt = f"{pval(p)} ({arrow})"
                return f"<b>{txt}</b>" if p < 0.05 else txt

            prow.append(
                [
                    f"{view} {metric}",
                    cell(v["p_temporal_vs_paper"], v["temporal"][0], v["paper"][0]),
                    cell(v["p_temporal_vs_baseline"], v["temporal"][0], v["baseline"][0]),
                    cell(v["p_baseline_vs_paper"], v["baseline"][0], v["paper"][0]),
                ]
            )
    s.append(
        col_table(
            6,
            "Welch's t test p values for each pair of models (two-sided, five seeds each). The sign "
            "gives the direction of the difference in means (+: the first model is higher); bold "
            "marks p &lt; 0.05.",
            prow,
            [55, 64, 62, 62],
            align_center_from=1,
        )
    )
    s += sub("b", "Comparison with the single-frame baseline")
    s.append(
        P(
            "Against our own baseline, which shares its code, data pipeline, recipe and evaluation, "
            f"the temporal model is significantly better in {n_t_vs_b} of 12 view–metric pairs "
            "(Table 6); the exception is random-cell AUC, where both are near 0.94. All-nulls "
            f"AUC-PD rises by {nc_pd['temporal'][0] - nc_pd['baseline'][0]:.3f}, warnings AUC-PD by "
            f"{wc_pd['temporal'][0] - wc_pd['baseline'][0]:.3f}. Because the baseline is itself "
            "comparable to the reference, this is the cleaner estimate of what the earlier frames "
            "add."
        )
    )
    s += sub("c", "Where the gain comes from")
    s.append(
        P(
            f"The ROC curves of the two models nearly coincide ({cite('Fig. 5')}); the difference is "
            "in the performance diagram, where the temporal model's curve lies above the baseline's "
            "for POD below about 0.6. At a given detection rate it raises fewer false alarms, so its "
            "most confident detections are more often real. At each model's own CSI-optimal "
            "threshold, the two detect the same share of tornadoes "
            f"({bd_b['POD all tornadoes'][0]:.3f} and {bd_t['POD all tornadoes'][0]:.3f}), but they "
            f"detect different ones ({cite('Fig. 6')}). The temporal model detects more strong "
            f"tornadoes: POD for EF2+ rises from {pm(*bd_b['POD EF2+'][:2], 2)} to "
            f"{pm(*bd_t['POD EF2+'][:2], 2)}, and every seed detects all {bd_b['POD EF4'][2]} EF4 "
            f"tornadoes (baseline {bd_b['POD EF4'][0]:.2f}). It detects weak tornadoes no better: "
            f"EF0–EF1 POD is {bd_b['POD EF0-1'][0]:.2f} for the baseline and "
            f"{bd_t['POD EF0-1'][0]:.2f} for the temporal model, within the seed spread. And it "
            "flags fewer warned storms that produced no tornado: "
            f"{bd_t['FAR warnings'][0]:.3f} of warning nulls against {bd_b['FAR warnings'][0]:.3f}."
        )
    )
    s.append(
        wide_figure(
            fig("fig_roc_pd.png"),
            5,
            "(left) ROC curves and (right) performance diagram on the all-nulls view, one curve per "
            "seed for the baseline (blue) and the temporal model (orange). Dots mark each seed's "
            "CSI-optimal threshold; shading in the performance diagram shows CSI, and the dashed "
            "line the tornado rate of the test set. The inset enlarges the ROC curves at low false "
            "positive rates.",
        )
    )
    s.append(
        wide_figure(
            fig("fig_breakdown.png"),
            6,
            "(left) Probability of detection by EF rating and by how many frames are tornadic "
            '("onset in window": the tornado begins during the 15 min; "on ground": all four '
            "frames are tornadic), and (right) the fraction of null samples flagged tornadic, each "
            "at the model's own CSI-optimal threshold on the all-nulls view. Bars are means over "
            "five seeds, whiskers one standard deviation; n is the number of test samples.",
        )
    )
    s.append(
        P(
            "Table 7 repeats the comparison with a threshold-free score. For each subset of "
            "tornadoes we compute AUC-PD against all nulls. The largest gains are for tornadoes "
            "already on the ground in all four frames "
            f"(+{sub_pd['ongoing']['temporal'][0] - sub_pd['ongoing']['baseline'][0]:.3f}) and for "
            f"EF2+ tornadoes (+{sub_pd['EF2+']['temporal'][0] - sub_pd['EF2+']['baseline'][0]:.3f}), "
            "both cases in which the earlier frames show the same circulation. For tornadoes "
            "that begin inside the window, the gain is "
            f"{sub_pd['onset']['temporal'][0] - sub_pd['onset']['baseline'][0]:.3f}; for EF0–EF1, "
            f"{sub_pd['EF0-1']['temporal'][0] - sub_pd['EF0-1']['baseline'][0]:.3f}."
        )
    )
    srows = [["Tornadoes", "n", "Baseline", "Temporal", "p"]]
    for key, label, n in [
        ("onset", "Onset in window", bd_b["POD onset in window"][2]),
        ("ongoing", "On ground, all 4 frames", bd_b["POD ongoing (1111)"][2]),
        ("EF0-1", "EF0–EF1", bd_b["POD EF0-1"][2]),
        ("EF2+", "EF2 and stronger", bd_b["POD EF2+"][2]),
    ]:
        d = sub_pd[key]
        srows.append([label, str(n), pm(*d["baseline"]), pm(*d["temporal"]), pval(d["p"])])
    s.append(
        col_table(
            7,
            "AUC-PD with only one subset of the tornadoes as positives (and all 29&nbsp;476 nulls "
            "as negatives), five seeds each. Values are comparable across models, not across "
            "subsets, whose base rates differ.",
            srows,
            [72, 22, 55, 55, 39],
            align_center_from=1,
        )
    )
    s += sub("d", "Does the model use time?")
    if abl:
        sp = abl["auc_pd_subsets_static"]
        s.append(
            P(
                "Better scores alone do not show that the model uses the history: the temporal model "
                "also differs from the baseline in its extra parameters and its training run. We "
                "therefore scored each temporal model a second time with its three earlier frames "
                "replaced by copies of the latest frame, which shows it a storm that neither moves "
                "nor changes, with everything else unchanged (Table 8). All-nulls AUC-PD falls from "
                f"{pm(*abl_nc['full'])} to {pm(*abl_nc['static'])}, a drop of "
                f"{pm(*abl_nc['drop'])}, which leaves it "
                + ("below" if abl_nc["static"][0] < nc_pd["baseline"][0] else "near")
                + f" the single-frame baseline ({nc_pd['baseline'][0]:.3f}). The drop is largest for "
                "tornadoes on the ground in all four frames (AUC-PD "
                f"{sub_pd['ongoing']['temporal'][0]:.3f} → {sp['ongoing'][0]:.3f}) and smaller for "
                f"those that begin in the window ({sub_pd['onset']['temporal'][0]:.3f} → "
                f"{sp['onset'][0]:.3f}). The model's advantage depends on seeing the storm's "
                "history, and the history that helps most is a circulation that has been present "
                "throughout. The full-input scores reproduce those of section 5a to within "
                f"{sci(abl['max_abs_diff_vs_compare'])} in every sample's probability."
            )
        )
        arows = [["View", "Full history", "Static history", "Drop"]]
        for view in ("NC", "RC", "WC"):
            d = abl[f"{view}/AUC-PD"]
            arows.append([view, pm(*d["full"]), pm(*d["static"]), pm(*d["drop"])])
        s.append(
            col_table(
                8,
                "AUC-PD of the temporal model with its real history and with the three earlier "
                'frames replaced by copies of the latest one ("static"), at inference only; five '
                "seeds each.",
                arows,
                [30, 71, 71, 71],
                align_center_from=1,
            )
        )
    s += sub("e", "Calibration")
    s.append(
        P(
            f"Attribute diagrams ({cite('Hsu and Murphy 1986')}; {cite('Fig. 7')}) show that "
            "both of our models are overconfident: from likelihoods of about 0.3 to 0.9, fewer "
            "tornadoes occur than predicted. Their Brier skill scores, against the training "
            f"partition's tornado rate as in the reference, are {pm(*bss_b)} for the baseline and "
            f"{pm(*bss_t)} for the temporal model, below the 0.314 reported for the reference CNN. "
            "Both of our models select checkpoints on AUC-PD, which depends only on the ranking of "
            "the likelihoods, never on their values, so nothing in our training rewards calibration. "
            "The temporal model's gains are in ranking, not calibration. A recalibration fitted on "
            "the validation episodes would be needed before either model's likelihoods are read as "
            "probabilities."
        )
    )
    s.append(
        wide_figure(
            fig("fig_reliability.png"),
            7,
            "Attribute diagrams on the test set, one line per seed: observed tornado frequency "
            "against the model's likelihood in ten bins (bins with fewer than 20 samples omitted). "
            "The diagonal is perfect reliability, dotted lines the test set's tornado rate, and "
            "gray shading the region where a bin contributes positive skill. Insets: histogram of "
            "the likelihoods over all seeds (log scale). BSS is the Brier skill score against the "
            "training partition's tornado rate, mean ± standard deviation over seeds.",
        )
    )

    # ------------------------------------------------------------------ 6. Discussion
    s += section(6, "Discussion")
    s += sub("a", "Where the temporal model matches the reference, where it beats it, and why")
    s.append(
        P(
            "The temporal model matches the reference in maximum accuracy on all nulls and warnings, "
            "and in maximum CSI on those two views, where its means are higher but within the "
            "reference's seed-to-seed spread. It beats the reference in AUC and AUC-PD on all "
            "three views, and on every metric on the random-cell view. Against our single-frame "
            "baseline, which is itself comparable to the reference, it is better on 11 of 12 pairs."
        )
    )
    s.append(
        P(
            "The breakdown in section 5c suggests three reasons. First, persistence: a tornadic "
            "circulation that is present in several consecutive scans is stronger evidence than the "
            "same signature in one, which may be a transient couplet, noise or a dealiasing error. "
            "Attention lets the latest frame's features find that circulation in earlier frames "
            "even though the storm has moved, and the gain is largest where the earlier frames "
            "contain it: tornadoes on the ground throughout the window, and strong tornadoes, which "
            "tend to be long-lived and broad. Second, rejection: storms under a tornado warning "
            "often look tornadic in one scan. The temporal model flags fewer of them, consistent "
            "with a history that shows a signature never organizing. Third, ranking: these two "
            "effects lift the model's most confident outputs, which is why AUC-PD, dominated by the "
            "upper part of the performance diagram, improves more than AUC."
        )
    )
    s.append(
        P(
            "The weak tornadoes, EF0–EF1, which make up 81% of the tornadic test samples, do not "
            "improve. As the TorNet authors note, many tornadoes are very short-lived: 44% of "
            "tornadic samples come from tornadoes lasting 5 min or less, which a radar scanning "
            "every 4–10 min may barely resolve. When the signature is present in one scan at most, "
            "the earlier frames have nothing to add. Detecting these tornadoes better probably "
            "needs other inputs, for instance higher tilts or finer time resolution, rather than "
            "more history."
        )
    )
    s += sub("b", "Limitations")
    s += bullets(
        [
            "1) The temporal model and the baseline differ in more than the frames: 10 versus 12 "
            "epochs, gradient accumulation and the transformer's parameters. The frame ablation "
            "(section 5d) shows that the trained model relies on the history, but a retrained "
            "single-frame model with the same transformer, and a 1-, 2- and 4-frame series, would "
            "separate the contributions more cleanly.",
            "2) Both configurations were chosen partly by looking at test-set scores during "
            "development (one setting at a time, seed 1234). The five-seed results use fresh seeds, "
            "but the test partition was not untouched in the way the reference's cross-validation "
            "kept it, so the comparison is somewhat optimistic for our models.",
            "3) We compare with the reference's published means and deviations, not with retrained "
            "copies of its model, and Welch's test with five seeds per side has little power for "
            "small differences.",
            "4) Our likelihoods are worse calibrated than the reference's (section 5e).",
            "5) The temporal model costs about 3.5 times the baseline to train, and several times "
            "as much to run, since blocks 1–3 run once per frame.",
            "6) Labels come from storm reports and are imperfect: an unconfirmed warning may have "
            "had a tornado. The frames' stamps are requested times, and the actual scans can be "
            "several minutes earlier; 0.8% of samples repeat a scan.",
        ]
    )
    s += sub("c", "Future work")
    s.append(
        P(
            "The most direct next steps are the controlled frame-count series of limitation 1 and a "
            "post hoc calibration. Beyond them, our subject-matter expert has suggested starting "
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
            "We reimplemented the TorNet CNN and showed, under the benchmark's five-seed, three-view "
            "protocol, that it is comparable to the published model. We then gave it the other three "
            "radar volumes that every TorNet sample contains, through a space–time transformer "
            "inserted after its third block and initialized as the identity so that training starts "
            "from the single-frame model. The resulting model exceeds the published CNN in AUC-PD "
            "and AUC on every view of the test set, with seed-to-seed variation no larger than the "
            "reference's. It does so by detecting strong and persistent tornadoes more confidently "
            "and by raising fewer alarms on warned storms that never produce a tornado, and its "
            "advantage disappears when its view of the storm's history is frozen. Fifteen minutes "
            "of radar history, already in the benchmark, is a useful input for tornado detection, "
            "and identity initialization is a simple way to add it to a working single-frame model."
        )
    )

    # ------------------------------------------------------------------ back matter
    s.append(Spacer(1, 8))
    s.append(
        P(
            f"<i>Acknowledgments.</i> The author thanks Akele Knecht Reed "
            f"({cite('https://www.linkedin.com/in/akele-reed/')}), who served as subject-matter "
            "expert throughout this work and guided its direction: her advice to reduce the "
            "learning rate and the model size, rather than grow the model, shaped the baseline; she "
            "supported the decision to pursue a single, better deep model rather than classical ML "
            "or ensembles of models; and she proposed the pretrained-encoder direction named in "
            "section 6c. The author also thanks the TorNet team at MIT Lincoln Laboratory for "
            "releasing the dataset, the reference model and its code, without which this "
            "comparison would not be possible. Any errors are the author's own.",
            BODY0,
        )
    )
    s.append(Spacer(1, 6))
    s.append(
        P(
            "<i>Data availability statement.</i> TorNet and the reference CNN are available from "
            f"{cite('https://github.com/mit-ll/tornet')}. The code for this work, including the "
            "configuration of every run in Tables 3 and 4, the scoring script that reproduces the "
            "reference's metrics, and the scripts that produce this paper's figures, is released "
            "under the AGPL-3.0 license at "
            f"{cite('https://github.com/deepnado/deepnado')}.",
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
        ["Setting", "Baseline (v4)", "Temporal (t7)"],
        ["Frames", "1 (latest)", "4"],
        ["Start filters", "48", "48"],
        ["Parameters", "4&nbsp;665&nbsp;409", "5&nbsp;555&nbsp;905"],
        [
            "Transformer",
            "–",
            "2 layers, 4 heads, width 192, FFN 768, dropout 0.1, " "identity init.",
        ],
        ["Epochs", str(v4["epochs"]), str(t7["epochs"])],
        ["Samples per update", "32 × 6 GPUs", "16 × 2 steps × 6 GPUs"],
        ["Optimizer", "AdamW, 3 × 10<super>−4</super>, w.d. 0.05", "Same"],
        ["Schedule", "1-epoch warmup, cosine to 0", "Same"],
        ["Dropout; label smoothing", "0.1; 0.1", "Same"],
        ["Rotation augmentation", "±24 azimuth bins", "Same, one per sample"],
        ["Sample weights", "EF2+ 2.0, warnings 0.5, else 1", "Same"],
        ["Validation", "10% of episodes", "Same"],
        ["Gap rule", "0.05; stop after 2", "0.05; no early stop"],
        ["Seeds", "1–5", "6–10"],
        ["Time per model", "≈1.4 h", "≈5 h"],
    ]
    s.append(
        col_table(
            "A1",
            "Training configuration of the two models.",
            hrows,
            [70, 78, 95],
            align_center_from=9,
        )
    )
    seeds_b, seeds_t = S["seeds"]["baseline"], S["seeds"]["temporal"]
    rows = [["Model, seed", "Chosen gap", "AUC", "AUC-PD", "CSI"]]
    for label, seeds, runs, gaps in [
        ("v4", seeds_b, S["per_seed"]["baseline"], gaps_b),
        ("t7", seeds_t, S["per_seed"]["temporal"], gaps_t),
    ]:
        for seed, r, g in sorted(zip(seeds, runs, gaps), key=lambda x: x[0]):
            nc = r["NC"]
            rows.append(
                [
                    f"{label}, {seed}",
                    f"{g:.3f}",
                    f"{nc['AUC']:.4f}",
                    f"{nc['AUC_PD_ap']:.4f}",
                    f"{nc['CSI_max']:.4f}",
                ]
            )
    s.append(
        col_table(
            "A2",
            "Per-seed results on the all-nulls test view, with the "
            "train − validation gap of each chosen checkpoint.",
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
    "Cintineo, J. L., and Coauthors, 2020: NOAA ProbSevere v2.0—ProbHail, ProbWind, and "
    "ProbTor. <i>Wea. Forecasting</i>, <b>35</b>, 1523–1543.",
    "Dosovitskiy, A., and Coauthors, 2021: An image is worth 16x16 words: Transformers for image "
    "recognition at scale. <i>Int. Conf. on Learning Representations</i>.",
    "Dueben, P. D., M. G. Schultz, M. Chantry, D. J. Gagne II, D. M. Hall, and A. McGovern, "
    "2022: Challenges and benchmark datasets for machine learning in the atmospheric sciences: "
    "Definition, status, and outlook. <i>Artif. Intell. Earth Syst.</i>, <b>1</b>, e210002.",
    "Falcon, W., and The PyTorch Lightning team, 2019: PyTorch Lightning. GitHub, "
    "https://github.com/Lightning-AI/pytorch-lightning.",
    "Goyal, P., and Coauthors, 2017: Accurate, large minibatch SGD: Training ImageNet in 1 hour. "
    "arXiv, 1706.02677.",
    "Hendrycks, D., and K. Gimpel, 2016: Gaussian error linear units (GELUs). arXiv, "
    "1606.08415.",
    "Hsu, W.-R., and A. H. Murphy, 1986: The attributes diagram: A geometrical framework for "
    "assessing the quality of probability forecasts. <i>Int. J. Forecasting</i>, <b>2</b>, "
    "285–293.",
    "Lagerquist, R., A. McGovern, C. R. Homeyer, D. J. Gagne II, and T. Smith, 2020: Deep "
    "learning on three-dimensional multiscale data for next-hour tornado prediction. <i>Mon. "
    "Wea. Rev.</i>, <b>148</b>, 2837–2861.",
    "Liu, R., J. Lehman, P. Molino, F. P. Such, E. Frank, A. Sergeev, and J. Yosinski, 2018: An "
    "intriguing failing of convolutional neural networks and the CoordConv solution. "
    "<i>Advances in Neural Information Processing Systems</i>, <b>31</b>.",
    "Loshchilov, I., and F. Hutter, 2017: SGDR: Stochastic gradient descent with warm restarts. "
    "<i>Int. Conf. on Learning Representations</i>.",
    "Loshchilov, I., and F. Hutter, 2019: Decoupled weight decay regularization. <i>Int. Conf. "
    "on Learning Representations</i>.",
    "Mitchell, E. D., S. V. Vasiloff, G. J. Stumpf, A. Witt, M. D. Eilts, J. T. Johnson, and "
    "K. W. Thomas, 1998: The National Severe Storms Laboratory tornado detection algorithm. "
    "<i>Wea. Forecasting</i>, <b>13</b>, 352–366.",
    "Paszke, A., and Coauthors, 2019: PyTorch: An imperative style, high-performance deep "
    "learning library. <i>Advances in Neural Information Processing Systems</i>, <b>32</b>.",
    "Roebber, P. J., 2009: Visualizing multiple measures of forecast quality. <i>Wea. "
    "Forecasting</i>, <b>24</b>, 601–608.",
    "Shi, X., Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong, and W.-C. Woo, 2015: Convolutional LSTM "
    "network: A machine learning approach for precipitation nowcasting. <i>Advances in Neural "
    "Information Processing Systems</i>, <b>28</b>.",
    "Simonyan, K., and A. Zisserman, 2014: Very deep convolutional networks for large-scale "
    "image recognition. arXiv, 1409.1556.",
    "Srivastava, N., G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, 2014: "
    "Dropout: A simple way to prevent neural networks from overfitting. <i>J. Mach. Learn. "
    "Res.</i>, <b>15</b>, 1929–1958.",
    "Szegedy, C., V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, 2016: Rethinking the "
    "Inception architecture for computer vision. <i>Proc. IEEE Conf. on Computer Vision and "
    "Pattern Recognition</i>, 2818–2826.",
    "Tran, D., H. Wang, L. Torresani, J. Ray, Y. LeCun, and M. Paluri, 2018: A closer look at "
    "spatiotemporal convolutions for action recognition. <i>Proc. IEEE Conf. on Computer Vision "
    "and Pattern Recognition</i>, 6450–6459.",
    "Vaswani, A., N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and "
    "I. Polosukhin, 2017: Attention is all you need. <i>Advances in Neural Information "
    "Processing Systems</i>, <b>30</b>.",
    "Veillette, M. S., and Coauthors, 2025: A benchmark dataset for tornado detection and "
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
