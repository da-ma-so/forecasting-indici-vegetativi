"""Colori e stile comuni dei grafici (analisi dei mancanti ed esplorativa).

Colori per split: primi 4 slot della palette categoriale (validata, vedi skill dataviz),
sempre nello stesso ordine. Lo stile della linea è una seconda codifica (daltonismo, stampa).
matplotlib si importa solo dentro le funzioni: i comandi senza grafici non ne hanno bisogno.
"""

import numpy as np

SPLIT_COLOR = {"train": "#257de0", "validation": "#6c5ce7", "id": "#f47230", "ood-s": "#00b894", "ood-t": "#f2a600"}
SPLIT_STYLE = {"train": "-", "id": "--", "ood-s": "-.", "ood-t": ":"}
TEXT, TEXT2, GRID = "#1f1f1f", "#666666", "#e6e6e6"

# Scala sequenziale a una sola tinta (blu, dal chiaro allo scuro) per le heatmap.
BLUES = ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
# Scala divergente (rosso negativo, blu positivo) per le correlazioni.
DIVERGING = ["#ec4647", "#f7b5b5", "#efefef", "#9dc8f7", "#1b64be"]


def colormap(name, colors):
    """Mappa di colori matplotlib da una lista di colori."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def style_axes(ax, grid_axis="y"):
    """Assi sobri: niente bordo in alto e a destra, griglia chiara."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def add_title(fig, title, note=None):
    """Titolo sopra i pannelli e nota sotto le etichette degli assi (fuori dagli assi:
    il salvataggio con bbox_inches="tight" li include senza sovrapposizioni)."""
    fig.suptitle(title, x=0.01, y=1.04, ha="left", fontsize=11, color=TEXT)
    if note:
        fig.text(0.01, -0.06, note, fontsize=7, color=TEXT2, va="top")


def split_legend(ax, **kw):
    """Legenda senza cornice, con il colore del testo comune."""
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, **kw)


def density(ax, values_by_split, bins):
    """Istogrammi a linea (densità) sovrapposti, uno per split."""
    for split, v in values_by_split.items():
        v = v[np.isfinite(v)]
        hist, edges = np.histogram(v, bins=bins, density=True)
        ax.stairs(hist, edges, color=SPLIT_COLOR[split], ls=SPLIT_STYLE[split], lw=1.8, label=split)


def hide_spines(ax):
    """Toglie tutti i bordi (heatmap)."""
    for side in ax.spines.values():
        side.set_visible(False)


def pyplot():
    """matplotlib.pyplot senza finestre (backend Agg: i grafici si salvano solo su file)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt
