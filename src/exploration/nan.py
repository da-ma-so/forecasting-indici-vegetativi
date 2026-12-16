"""Analisi dei valori mancanti (comando `nan`, risultati in docs/analisi-dataset.md).

Si contano i NaN di storia e futuro, feature per feature, per split (e per parte
della validation dentro train). Gli indici della storia (colonne 18-20) si contano
a parte: sono NaN per costruzione fuori dai 3 giorni clear-sky. Nel futuro le
colonne 18-20 non si considerano (sono sempre NaN: è ciò che si prevede).
Le uniche feature con NaN nei file sono le 7 meteo E-OBS (EOBS, colonne 1-7).
"""

from collections import Counter

import numpy as np

from src.reporting.style import BLUES, TEXT, colormap, hide_spines
from src.data import (EOBS, FEATURE_NAMES, INDICES, N_CLEAR_SKY, N_FEATURES, N_FUT_FEATURES,
                      PARTS, SHORT_NAMES, SPLITS, list_areas, load_area)

EOBS_NAMES = SHORT_NAMES[EOBS]              # nomi brevi delle 7 feature con NaN
N_EOBS = len(EOBS_NAMES)
COL_WIDTH = max(len(n) for n in EOBS_NAMES)  # larghezza delle colonne delle tabelle


# --- Conteggio --------------------------------------------------------------------

def _runs(nan_col):
    """Lunghezze dei tratti consecutivi di True in un vettore booleano."""
    padded = np.concatenate(([False], nan_col, [False]))
    d = np.diff(padded.astype(np.int8))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _empty_stats():
    """Contatori di un gruppo di finestre (vedi nan_summary)."""
    return {"windows": 0, "hist_days": 0, "fut_days": 0,
            "hist_nan_days": np.zeros(N_FEATURES, np.int64),
            "fut_nan_days": np.zeros(N_FUT_FEATURES, np.int64),
            "win_nan": np.zeros(N_FUT_FEATURES, np.int64),
            "win_full": np.zeros(N_FUT_FEATURES, np.int64),
            "runs": Counter(), "patterns": Counter(), "areas": Counter(),
            "hist_valid_idx": Counter()}


def nan_summary(data_dir, split, labels=None):
    """Statistiche dei NaN di uno split: {gruppo: statistiche}.

    labels: per train, etichette della validation (load_validation_labels) per avere i gruppi
    train / val-zone / val-cubi; se None c'è un solo gruppo con il nome dello split.

    Per ogni gruppo:
    - windows: finestre; hist_days, fut_days: giorni totali di storia e futuro
    - hist_nan_days (21,), fut_nan_days (18,): giorni con NaN per feature
    - win_nan (18,): finestre con almeno un NaN nella feature (storia o futuro)
    - win_full (18,): finestre con la feature NaN in TUTTI i giorni (storia e futuro)
    - runs: Counter delle lunghezze dei buchi nelle finestre con la feature solo in parte NaN
    - patterns: Counter dei gruppi di feature con NaN nella stessa finestra
    - areas: Counter delle aree con almeno una finestra con NaN (fuori dagli indici)
    - hist_valid_idx: Counter dei giorni di storia con i 3 indici validi
    """
    stats = {}
    for area in list_areas(data_dir, split):
        arrays, _ = load_area(data_dir, split, area)
        for i, (h, f) in enumerate(zip(arrays["history"], arrays["future"])):
            group = labels[area][i] if labels is not None else split
            s = stats.setdefault(group, _empty_stats())
            nh, nfut = np.isnan(h), np.isnan(f[:, :N_FUT_FEATURES])
            s["windows"] += 1
            s["hist_days"] += len(h)
            s["fut_days"] += len(f)
            s["hist_nan_days"] += nh.sum(0)
            s["fut_nan_days"] += nfut.sum(0)
            s["hist_valid_idx"][int((~nh[:, INDICES]).all(1).sum())] += 1

            both = np.concatenate([nh[:, :N_FUT_FEATURES], nfut])   # giorni di storia + futuro, 18 feature
            any_nan, all_nan = both.any(0), both.all(0)
            s["win_nan"] += any_nan
            s["win_full"] += all_nan
            for k in np.flatnonzero(any_nan & ~all_nan):  # buchi parziali
                for part in (nh[:, k], nfut[:, k]):
                    s["runs"].update(_runs(part).tolist())
            if any_nan.any():
                s["patterns"][tuple(FEATURE_NAMES[k] for k in np.flatnonzero(any_nan))] += 1
                s["areas"][area] += 1
    return stats


# --- Tabelle ----------------------------------------------------------------------

def _cells(values, width=COL_WIDTH):
    """Valori percentuali in colonne di larghezza fissa."""
    return " ".join(f"{v:{width}.1f}" for v in values)


def _row(name, s, values):
    return f"  {name:14s} {s['windows']:8d} " + _cells(values)


def _windows_with_nan(s):
    """% di finestre con almeno un NaN in una delle feature meteo."""
    return 100 * sum(s["patterns"].values()) / s["windows"]


def report_nan(data_dir, part_labels=None, plot_path=None):
    """Stampa le quattro tabelle dei mancanti per i 4 split dei docenti.

    part_labels: etichette della validation; se date, la tabella 2 riporta anche le parti
    di train (train / val-zone / val-cubi). plot_path: se dato, salva la heatmap per la slide.
    """
    groups = {split: nan_summary(data_dir, split)[split] for split in SPLITS}
    head = f"  {'gruppo':14s} {'finestre':>8s} " + " ".join(f"{n:>{COL_WIDTH}s}" for n in EOBS_NAMES)

    print("1) % di GIORNI con NaN, per feature (storia | futuro)")
    print("   wind, nubi, calendario: 0 ovunque. Indici nella storia: NaN fuori dai giorni clear-sky.")
    print(head + "   | futuro: " + " ".join(f"{n:>{COL_WIDTH}s}" for n in EOBS_NAMES) + " | indici storia")
    for name, s in groups.items():
        h = 100 * s["hist_nan_days"] / s["hist_days"]
        f = 100 * s["fut_nan_days"] / s["fut_days"]
        print(_row(name, s, h[EOBS]) + "   |         " + _cells(f[EOBS]) + f" | {h[INDICES].mean():5.1f}")

    print("\n2) % di FINESTRE con almeno un NaN nella feature (storia o futuro)")
    print(head + f" {'almeno 1':>9s}")
    for name, s in groups.items():
        print(_row(name, s, 100 * s["win_nan"][EOBS] / s["windows"]) + f" {_windows_with_nan(s):9.1f}")
    if part_labels is not None:
        parts = nan_summary(data_dir, "train", part_labels)
        print("   parti di train (splits/validation.json):")
        for name in PARTS:
            s = parts[name]
            print(_row("  " + name, s, 100 * s["win_nan"][EOBS] / s["windows"]) + f" {_windows_with_nan(s):9.1f}")

    _print_gaps(groups)
    _print_patterns(groups)

    if plot_path:
        plot_nan_heatmap(groups, plot_path)


def _print_gaps(groups):
    """Tabella 3: buchi interi o parziali e loro lunghezza."""
    print("\n3) Forma dei buchi")
    print("   intera = la feature è NaN in tutti i giorni della finestra; parziale = solo in alcuni")
    print(f"  {'gruppo':14s} {'% intera':>9s} {'buchi parz.':>11s} {'1 g':>6s} {'2-3 g':>6s} "
          f"{'4-10 g':>6s} {'>10 g':>6s} {'max':>4s} {f'{N_CLEAR_SKY} giorni con indici':>20s}")
    for name, s in groups.items():
        n_nan, n_full = s["win_nan"].sum(), s["win_full"].sum()
        r = s["runs"]
        tot = max(sum(r.values()), 1)
        bins = [sum(v for k, v in r.items() if lo <= k <= hi) / tot * 100
                for lo, hi in ((1, 1), (2, 3), (4, 10), (11, 10 ** 6))]
        clear_sky = "sempre" if set(s["hist_valid_idx"]) == {N_CLEAR_SKY} else str(dict(s["hist_valid_idx"]))
        print(f"  {name:14s} {100 * n_full / max(n_nan, 1):9.1f} {sum(r.values()):11d} "
              + " ".join(f"{b:6.1f}" for b in bins) + f" {max(r, default=0):4d} {clear_sky:>20s}")
    print("   (% intera: sulle coppie finestra-feature con NaN; colonne 1 g ... >10 g: % dei buchi parziali)")


def _print_patterns(groups):
    """Tabella 4: quali feature mancano insieme nella stessa finestra."""
    print("\n4) Feature mancanti insieme nella stessa finestra (5 combinazioni più frequenti)")
    for name, s in groups.items():
        n_any = sum(s["patterns"].values())
        print(f"  {name}: {n_any} finestre con NaN, in {len(s['areas'])} aree; "
              f"aree più colpite: {', '.join(f'{a} ({n})' for a, n in s['areas'].most_common(3))}")
        for pattern, n in s["patterns"].most_common(5):
            names = f"tutte e {N_EOBS}" if len(pattern) == N_EOBS else ", ".join(
                SHORT_NAMES[FEATURE_NAMES.index(p)] for p in pattern)
            print(f"      {100 * n / n_any:5.1f}%  {names}")


# --- Grafico ----------------------------------------------------------------------

def plot_nan_heatmap(groups, path):
    """Heatmap per la slide: % di finestre con NaN, feature meteo x gruppo.

    Scala sequenziale a una sola tinta (blu, dal chiaro allo scuro), valore scritto
    in ogni cella: si legge anche stampata o senza distinguere i colori.
    """
    import matplotlib
    matplotlib.use("Agg")  # nessuna finestra: salva solo il file
    import matplotlib.pyplot as plt

    values = np.array([100 * s["win_nan"][EOBS] / s["windows"] for s in groups.values()]).T
    values = np.vstack([values, [_windows_with_nan(s) for s in groups.values()]])
    rows = FEATURE_NAMES[EOBS] + ["almeno una"]

    vmax = 50
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=200)
    ax.imshow(values, cmap=colormap("blu", BLUES), vmin=0, vmax=vmax, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 1 else f"{v:.1f}", ha="center", va="center",
                    fontsize=9, color="white" if v > 0.6 * vmax else TEXT,
                    fontweight="bold" if i == len(rows) - 1 else "normal")
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=9, colors="#3d3d3d")
    # separatori: train | valutazione, e riga "almeno una"
    ax.axvline(0.5, color="white", lw=4)
    ax.axhline(len(rows) - 1.5, color="white", lw=4)
    hide_spines(ax)
    ax.set_title("Finestre con almeno un NaN nel meteo (%)", loc="left", fontsize=11,
                 color=TEXT, pad=28)
    fig.text(0.01, 0.01, "train = tutto lo split dei docenti, validation compresa. "
             "Wind, nubi e calendario: mai NaN. Nessun target mancante.",
             fontsize=7, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
