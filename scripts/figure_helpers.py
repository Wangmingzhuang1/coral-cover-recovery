"""共享图表样式：全英文、Times New Roman、Science Advances 色盲友好配色与统一样式导出。"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_sources import FIGURES, TABLES, save

# Science Advances / Okabe-Ito 兼容高对比色系
PALETTE = {
    "navy": "#1f4e79",
    "blue": "#3b7ea1",
    "teal": "#2a9d8f",
    "gold": "#d99b26",
    "vermilion": "#c84b31",
    "crimson": "#9e2a2b",
    "slate": "#5c6b73",
    "gray": "#8a8f94",
    "light_gray": "#d8dce0",
}


def setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "mathtext.fontset": "stix",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
        }
    )


def panel_label(ax, letter: str, title: str | None = None, x_offset_pt: float = -22.0, y_offset_pt: float = 8.0) -> None:
    trans = ax.transAxes + mpl.transforms.ScaledTranslation(0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    l_trans = trans + mpl.transforms.ScaledTranslation(x_offset_pt / 72.0, 0, ax.figure.dpi_scale_trans)
    ax.text(0.0, 1.0, str(letter).upper(), transform=l_trans, fontsize=10, fontweight="bold", va="bottom", ha="left")
    if title:
        ax.text(0.0, 1.0, title, transform=trans, fontsize=8.5, fontweight="bold", va="bottom", ha="left")


def axes_at(ax, box: list[float]) -> None:
    """Position axes explicitly without auto-layout interference."""
    ax.set_axes_locator(None)
    ax.set_position(box)


def style_panel_axis(ax, letter: str, tick_size: float = 7.1, label_size: float = 8.0, letter_size: float = 10.4, title_size: float = 9.0):
    """Apply consistent typography to panel letter, title, ticks and axis labels."""
    pos = [t for t in ax.texts if t.get_text() in tuple("ABCDE")]
    assert len(pos) == 1, f"Expected single panel letter in axis, got {[t.get_text() for t in ax.texts]}"
    pos[0].set_text(letter)
    pos[0].set_fontsize(letter_size)
    titles = [t for t in ax.texts if t.get_position() == (0.0, 1.0) and t is not pos[0]]
    assert len(titles) == 1, f"Expected single panel title in axis, got {[(t.get_text(), t.get_position()) for t in ax.texts]}"
    titles[0].set_fontsize(title_size)
    ax.tick_params(labelsize=tick_size)
    ax.xaxis.label.set_fontsize(label_size)
    ax.yaxis.label.set_fontsize(label_size)
    return titles[0]


def restyle_legend(ax, loc: str, anchor=None, ncol: int = 1, size: float = 7.0, **kw):
    """Standardize borderless legend geometry across manuscript panels."""
    handles, labels = ax.get_legend_handles_labels()
    return ax.legend(
        handles,
        labels,
        loc=loc,
        bbox_to_anchor=anchor,
        ncol=ncol,
        fontsize=size,
        frameon=False,
        handlelength=1.45,
        columnspacing=1.05,
        labelspacing=0.39,
        borderaxespad=0.0,
        handletextpad=0.45,
        **kw,
    )


def export_figure(fig, name: str, source_df: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    fig.savefig(FIGURES / f"{name}.png", dpi=600)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.svg")
    fig.savefig(FIGURES / f"{name}.jpg", dpi=300)
    fig.savefig(FIGURES / f"preview_{name}.png", dpi=150)
    save(source_df, TABLES / f"{name}_source.csv")
    save(source_df, FIGURES / f"{name}_source.csv")
    plt.close(fig)
