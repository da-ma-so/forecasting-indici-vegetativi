"""Grafici finali del modello: coverage per insieme ed esempi di previsione con la fascia dei quantili.

Si calcolano dal solo file delle previsioni salvate (`predictions/<modello>/<insieme>.npz`),
quindi si rifanno da un clone pulito senza `DATA/`:

    python -m src.main grafici ens-finale-calibrato

Scrive in results/grafici/:
- coverage-per-insieme.png e coverage-per-insieme.csv: coverage dell'intervallo q0.1-q0.9 per
  indice e insieme (barra = tutti gli step, punti = i 3 step), con l'80% atteso; il CSV ha
  anche le due code separate (quota sotto q0.1 e sopra q0.9, attese 10% ciascuna);
- esempi-previsione-<indice>.png: finestre della validation scelte a caso (seed della config,
  non a mano: niente esempi scelti perché vengono bene), con mediana, fascia q0.1-q0.9,
  target veri e persistenza.
"""

import csv

import numpy as np

from src.reporting.style import SPLIT_COLOR, TEXT, TEXT2, add_title, pyplot, style_axes
from src.models.baselines import EVAL_SETS
from src.data import INDEX_NAMES
from src.evaluation.metrics import evaluate_data, nominal_coverage, tail_rates
from src.evaluation.predictions import load_predictions

FIGURES_DIR = "grafici"      # sottocartella di results/
EXAMPLE_SET = "validation"   # gli esempi si prendono dalla validation: id, ood-s e ood-t non servono a scegliere
N_EXAMPLES = 6
EXAMPLE_COLUMNS = 3
DPI = 200
BAND_COLOR, MEDIAN_COLOR = "#cce3fd", "#1b64be"


def coverage_rows(model_name, predictions_dir):
    """Righe della tabella delle coverage: una per insieme e indice, con quella di ogni step.

    Chiavi: insieme, indice, coverage (tutti gli step), step1, step2, step3, attesa, e le due
    code separate: sotto (quota di target sotto il primo quantile, attesa 0.1) e sopra (quota
    sopra l'ultimo, attesa 0.1). Coverage dalle metriche dei docenti, code da tail_rates.
    """
    rows = []
    for split in EVAL_SETS:
        data = load_predictions(predictions_dir / model_name / f"{split}.npz")
        overall = evaluate_data(data)["COVERAGE"]
        by_step = evaluate_data(data, by_step=True)["COVERAGE"]            # (step, indice)
        below, above = tail_rates(data["pred"], data["y"], data["y_mask"], data["quantiles"])
        for k, index_name in enumerate(INDEX_NAMES):
            rows.append({"insieme": split, "indice": index_name, "coverage": float(overall[k]),
                         **{f"step{s + 1}": float(by_step[s, k]) for s in range(by_step.shape[0])},
                         "attesa": nominal_coverage(data["quantiles"]),
                         "sotto": float(below[k]), "sopra": float(above[k])})
    return rows


def write_coverage_csv(rows, path):
    """Salva le coverage in CSV (4 cifre decimali, come le altre tabelle di results/)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})


def plot_coverage(rows, path, model_name):
    """Un pannello per indice: coverage per insieme (barra) e per step (punti), con la linea dell'atteso."""
    plt = pyplot()
    splits = list(dict.fromkeys(r["insieme"] for r in rows))
    expected = rows[0]["attesa"]
    fig, axes = plt.subplots(1, len(INDEX_NAMES), figsize=(10, 3.4), sharey=True)
    for ax, index_name in zip(axes, INDEX_NAMES):
        chosen = {r["insieme"]: r for r in rows if r["indice"] == index_name}
        x = np.arange(len(splits))
        values = [chosen[s]["coverage"] for s in splits]
        ax.bar(x, values, color=[SPLIT_COLOR[s] for s in splits], width=0.6, zorder=2)
        for xi, s in zip(x, splits):
            steps = [chosen[s][k] for k in chosen[s] if k.startswith("step")]
            ax.scatter([xi] * len(steps), steps, color="white", edgecolor=TEXT, s=14, zorder=3, lw=0.8)
            ax.text(xi, max(steps + [chosen[s]["coverage"]]) + 0.012, f"{100 * chosen[s]['coverage']:.1f}%",
                    ha="center", fontsize=8, color=TEXT)   # sopra il punto più alto, senza coprirlo
        ax.axhline(expected, color=TEXT2, lw=1.2, ls="--", zorder=1)
        ax.set_title(index_name, loc="left", fontsize=10, color=TEXT)
        ax.set_xticks(x, splits)
        style_axes(ax)
    axes[0].set_ylim(0.5, 0.9)
    axes[0].set_ylabel("coverage dell'intervallo q0.1-q0.9", color=TEXT2, fontsize=9)
    axes[-1].text(len(splits) - 0.5, expected + 0.006, f"atteso {100 * expected:.0f}%", ha="right",
                  fontsize=8, color=TEXT2)
    add_title(fig, f"{model_name}: coverage per insieme",
              "Barra = tutti gli step; punti bianchi = step 1, 2 e 3. Metriche dei docenti in scala originale. "
              "La validation è l'unico insieme usato per le scelte (la calibrazione è tarata su altre aree).")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def example_windows(data, index, n_examples, seed):
    """Indici di `n_examples` finestre a caso (ordinate) con i 3 target dell'indice tutti validi.

    Si scelgono solo le finestre con target completi, per poterle confrontare con la fascia in
    tutti e 3 gli step; la scelta è casuale con il seed dato, mai guardando la previsione.
    """
    complete = np.flatnonzero(~data["y_mask"][:, :, index].any(axis=1))
    if len(complete) < n_examples:
        raise ValueError(f"solo {len(complete)} finestre con i 3 target validi, ne servono {n_examples}")
    return np.sort(np.random.default_rng(seed).choice(complete, size=n_examples, replace=False))


def plot_examples(data, index, windows, path, model_name):
    """Per ogni finestra: mediana, fascia q0.1-q0.9, target veri e persistenza, contro i giorni dall'ultimo passaggio."""
    plt = pyplot()
    n_rows = -(-len(windows) // EXAMPLE_COLUMNS)
    fig, axes = plt.subplots(n_rows, EXAMPLE_COLUMNS, figsize=(10, 2.9 * n_rows), squeeze=False)
    q_low, q_mid, q_high = 0, len(data["quantiles"]) // 2, len(data["quantiles"]) - 1
    for ax, w in zip(axes.ravel(), windows):
        days = data["days_to_target"][w].astype(float)
        pred = data["pred"][w, :, index, :]                                  # (step, quantile)
        ax.fill_between(days, pred[:, q_low], pred[:, q_high], color=BAND_COLOR, label="fascia q0.1-q0.9", zorder=1)
        ax.plot(days, pred[:, q_mid], color=MEDIAN_COLOR, marker="o", ms=4, lw=1.8, label="mediana", zorder=3)
        ax.scatter(days, data["y"][w, :, index], color="#d62728", s=26, marker="D", label="valore vero", zorder=4)
        ax.axhline(data["naive"][w, index], color=TEXT2, lw=1.2, ls="--", label="persistenza", zorder=2)
        ax.set_title(f"{data['area'][w]} · {data['target_dates'][w, 0]}", loc="left", fontsize=8, color=TEXT)
        ax.set_xticks(days)
        style_axes(ax)
    for ax in axes.ravel()[len(windows):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(INDEX_NAMES[index], color=TEXT2, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("giorni dall'ultimo passaggio osservato", color=TEXT2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, labelcolor=TEXT, ncol=4,
               bbox_to_anchor=(1.0, 1.04))
    add_title(fig, f"{model_name}: {INDEX_NAMES[index]}, {len(windows)} finestre della {EXAMPLE_SET} scelte a caso",
              "Finestre con i 3 target validi, scelte con il seed della config, non a mano. "
              "Data nel titolo = primo target.")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def run_figures(model_name, predictions_dir, results_dir, seed):
    """Scrive in results/grafici/ le coverage (png e csv) e gli esempi di previsione dei 3 indici."""
    out_dir = results_dir / FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = coverage_rows(model_name, predictions_dir)
    write_coverage_csv(rows, out_dir / "coverage-per-insieme.csv")
    plot_coverage(rows, out_dir / "coverage-per-insieme.png", model_name)
    data = load_predictions(predictions_dir / model_name / f"{EXAMPLE_SET}.npz")
    for k, index_name in enumerate(INDEX_NAMES):
        windows = example_windows(data, k, N_EXAMPLES, seed)
        plot_examples(data, k, windows, out_dir / f"esempi-previsione-{index_name}.png", model_name)
    print(f"Grafici salvati in {out_dir}/ (coverage-per-insieme.png/.csv, esempi-previsione-<indice>.png)")
