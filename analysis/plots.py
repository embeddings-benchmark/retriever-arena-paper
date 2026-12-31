"""Shared look for the paper's figures: sans-serif text, one strong colour, labels in the plot.

One colour per method in every figure: burgundy is the arena and the only strong colour, gray the labels, a dark
neutral RCP-nDCG. Where a figure shows the arena on both kinds of queries, synthetic queries (what it uses) are burgundy
and the original queries a lighter tint of it."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from common import ROOT

for _font in sorted((ROOT / "analysis" / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_font))

FIGURES = ROOT / "figures"
OURS, ORANGE, INK, GRAY, LIGHT = "#7a1f3d", "#ff5a0a", "#231f20", "#8f8a8c", "#e3e0e1"
OURS_TINT, OURS_PALE, ORANGE_PALE = "#cf9aab", "#f6ecef", "#ffe6d6"
RCP = "#3f3a3c"  # RCP-nDCG: a dark neutral, so that the arena stays the one coloured series
ORIG, ORIG_FILL, ORIG_TEXT = "#cf9aab", "#f1dde3", "#a6647a"  # the arena on original queries: line or edge, fill, text
GRID = dict(color="#dcd9da", lw=.6, ls=(0, (4, 3)), zorder=0)  # light dashed grid lines behind bars
MAIN = OURS  # the arena with generated queries
OWN = dict(color=ORANGE, marker="s", label="Original queries")
GEN = dict(color=OURS, marker="o", label="Generated queries")
FONTSIZE = 18

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": FONTSIZE,
    "axes.titlesize": FONTSIZE + 1,
    "axes.labelsize": FONTSIZE,
    "xtick.labelsize": FONTSIZE - 1,
    "ytick.labelsize": FONTSIZE - 1,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 1.2,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
    "lines.linewidth": 4,
    "lines.markersize": 13,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,
})


def paper_style():
    """Figures drawn at their printed size: the sans-serif of Figure 1 (Liberation Sans), 9pt labels (nothing printed
    below 8pt), thin axes and lines, grid-free panels. Call before creating the figure; sizes are then the paper's."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": .6,
        "xtick.major.width": .6,
        "ytick.major.width": .6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "savefig.pad_inches": .02,
    })


def icon(ax, name, x, y, width, transform=None, align=(.5, .5)):
    """Draw a mascot (analysis/mascot/NAME.png) at (x, y), width in points. The dogs are models, coloured as in Figure 1."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    image = plt.imread(Path(__file__).parent / "mascot" / f"{name}.png")
    box = OffsetImage(image, zoom=width / image.shape[1], dpi_cor=True, resample=True)
    box.image.axes = ax
    ax.add_artist(AnnotationBbox(box, (x, y), xycoords=transform or ax.transData, frameon=False, pad=0,
                                 box_alignment=align, annotation_clip=False, zorder=6))


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    print("wrote", FIGURES / f"{name}.pdf")


def tag(ax, x, y, text, color, **kw):
    """A label written in the plot, in the color of what it names."""
    ax.annotate(text, (x, y), color=color, fontsize=kw.pop("fontsize", FONTSIZE - 1), **kw)


NAMES = {
    "ArguAna": "ArguAna", "ClimateFEVERHardNegatives": "Climate-FEVER", "FiQA2018": "FiQA-2018", "SCIDOCS": "SCIDOCS",
    "TRECCOVID": "TREC-COVID", "HotpotQAHardNegatives": "HotpotQA", "Touche2020Retrieval.v3": "Touché-2020",
    "FEVERHardNegatives": "FEVER", "CQADupstackGamingRetrieval": "CQADupStack Gaming",
    "CQADupstackUnixRetrieval": "CQADupStack Unix",
    "BrightBiologyRetrieval": "Biology", "BrightEarthScienceRetrieval": "Earth Science",
    "BrightEconomicsRetrieval": "Economics", "BrightPsychologyRetrieval": "Psychology",
    "BrightRoboticsRetrieval": "Robotics", "BrightStackoverflowRetrieval": "Stack Overflow",
    "BrightSustainableLivingRetrieval": "Sustainable Living", "BrightPonyRetrieval": "Pony",
    "BrightLeetcodeRetrieval": "LeetCode", "BrightAopsRetrieval": "AoPS",
    "BrightTheoremQAQuestionsRetrieval": "TheoremQA Questions", "BrightTheoremQATheoremsRetrieval": "TheoremQA Theorems",
    "SciFact": "SciFact", "NFCorpus": "NFCorpus", "FinQARetrieval": "FinQA", "AppsRetrieval": "APPS",
    "AILACasedocs": "AILA Casedocs", "CUREv1": "CURE",
}
