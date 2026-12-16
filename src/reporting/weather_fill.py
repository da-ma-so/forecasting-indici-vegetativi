"""Confronto media unica contro media per mese per il meteo mancante (comando `meteo-mese`).

    python -m src.main meteo-mese

Non allena niente: legge le previsioni sulla validation delle 6 run dell'esperimento, deciso
in anticipo (stessi iperparametri del modello finale, config-22, seed 42, 1, 2):

    meteo-media-seed42, meteo-media-seed1, meteo-media-seed2   (model.weather_fill = mean, il default)
    meteo-mese-seed42,  meteo-mese-seed1,  meteo-mese-seed2    (model.weather_fill = month)

e i loro ensemble ens-meteo-media ed ens-meteo-mese. Le due configurazioni si allenano sulla
stessa macchina, così la differenza viene solo dal riempimento (CPU e GPU danno pesi un po'
diversi). Scrive in results/meteo-mese/:

- medie.md: la media di train per mese delle 7 variabili E-OBS (la tabella usata dalle run);
- confronto.md: rumore tra seed, differenza appaiata mese - media (bootstrap sulle tile, 95%)
  su tutte le finestre e sulle sole finestre con meteo mancante, e metriche per step;
- seed.csv e appaiato.csv con gli stessi numeri.

Regola di adozione: la media per mese si adotta solo se il guadagno supera il rumore tra
seed. Solo validation: id, ood-s e ood-t non si guardano per scegliere.
"""

from pathlib import Path

import numpy as np

from src.reporting.ablations import ablation_members, seed_rows, seed_summary
from src.reporting.errors import MONTHS, align_to, grouped_rows, load_validation, markdown_table, paired_rows
from src.data import EOBS, EOBS_NAMES, TRAIN, load_area, monthly_weather_means, train_history_days
from src.evaluation.metrics import write_table_csv

OUT_DIR = "meteo-mese"            # sottocartella di results/
REFERENCE = "ens-meteo-media"     # riempimento di sempre: media unica di train
CANDIDATE = "ens-meteo-mese"      # riempimento con la media di train del mese
PAIRED_COLUMNS = ["finestre", "insieme", "indice", "tile", "diff MAE", "MAE da", "MAE a", "diff CRPS",
                  "CRPS da", "CRPS a"]
STEP_COLUMNS = ["insieme", "valore", "indice", "target", "MAE", "MAE rif", "diff MAE", "CRPS", "CRPS rif",
                "diff CRPS", "COVERAGE", "COVERAGE rif"]


def has_missing_weather(history, future):
    """True se nella finestra manca almeno un valore E-OBS, nella storia o nel futuro."""
    return bool(np.isnan(np.asarray(history)[:, EOBS]).any() or np.isnan(np.asarray(future)[:, EOBS]).any())


def missing_weather_selector(data, data_dir):
    """(N,) bool: le finestre del file di previsioni (area, idx) con almeno un dato meteo mancante.

    Le finestre della validation sono finestre di train: si leggono dai file di train.
    """
    areas = {}
    selected = np.zeros(len(data["area"]), dtype=bool)
    for k, (area, i) in enumerate(zip(data["area"], data["idx"].tolist())):
        if area not in areas:
            areas[area], _ = load_area(data_dir, TRAIN, area)
        arrays = areas[area]
        selected[k] = has_missing_weather(arrays["history"][i], arrays["future"][i])
    return selected


def restrict_to(data, select):
    """Copia delle previsioni in cui contano solo le finestre con select True.

    Le altre restano nel file ma con tutti i target mascherati, così metriche e bootstrap le
    ignorano e le tile restano le stesse del confronto completo.
    """
    out = dict(data)
    out["y_mask"] = data["y_mask"] | ~np.asarray(select, dtype=bool)[:, None, None]
    return out


def means_rows(means, counts):
    """Una riga per mese con la media di ogni variabile E-OBS e il numero di giorni usati."""
    return [{"mese": MONTHS[m], **{name: float(means[m, j]) for j, name in enumerate(EOBS_NAMES)},
             "giorni": int(counts[m].min())} for m in range(len(MONTHS))]


def run_weather_fill(data_dir, labels, predictions_dir, results_dir, seed):
    """Scrive in results/meteo-mese/ le medie per mese e il confronto tra i due riempimenti."""
    predictions_dir, out_dir = Path(predictions_dir), Path(results_dir) / OUT_DIR
    means, counts = monthly_weather_means(train_history_days(data_dir, labels))
    members = {name: ablation_members(name) for name in (REFERENCE, CANDIDATE)}
    seeds = seed_rows(members, predictions_dir)

    data = load_validation(predictions_dir, CANDIDATE)
    ref = align_to(data, load_validation(predictions_dir, REFERENCE))
    missing = missing_weather_selector(data, data_dir)
    paired = [{"finestre": "tutte", **row} for row in paired_rows(data, ref, seed)]
    paired += [{"finestre": "con meteo mancante", **row}
               for row in paired_rows(restrict_to(data, missing), restrict_to(ref, missing), seed)]
    steps = grouped_rows(data, ref, "step")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_table_csv(seeds, out_dir / "seed.csv")
    write_table_csv(paired, out_dir / "appaiato.csv")
    _write_means(means_rows(means, counts), out_dir / "medie.md")
    _write_report(seed_summary(seeds), paired, steps, missing, out_dir / "confronto.md")
    print((out_dir / "confronto.md").read_text(encoding="utf-8"))
    print(f"Tabelle in {out_dir}/ (medie.md, confronto.md, seed.csv, appaiato.csv)")


def _write_means(rows, path):
    """medie.md: la tabella delle medie per mese in scala originale."""
    lines = ["# Media di train per mese delle variabili E-OBS", "",
             "Scritto da `python -m src.main meteo-mese` (src/data/weather_fill.py): media sui giorni di storia "
             "delle finestre della parte train del train filtrato (validation esclusa), NaN ignorati, scala "
             "originale. \"giorni\" = valori usati per la variabile con meno valori nel mese. È la tabella con cui "
             "`model.weather_fill = month` riempie il meteo mancante.", ""]
    Path(path).write_text("\n".join(lines + markdown_table(rows, list(rows[0])) + [""]), encoding="utf-8")


def _write_report(summary, paired, steps, missing, path):
    """confronto.md: rumore tra seed, differenza appaiata e metriche per step."""
    lines = ["# Meteo mancante: media per mese contro media unica (validation)", "",
             f"Scritto da `python -m src.main meteo-mese`. Riferimento `{REFERENCE}`, candidato `{CANDIDATE}`: "
             "ensemble dei 3 seed (42, 1, 2) con gli iperparametri di config-22, allenati sulla stessa macchina, "
             "senza calibrazione degli intervalli. Metriche dei docenti in scala originale. Finestre della "
             f"validation con almeno un dato E-OBS mancante: {int(missing.sum())} su {len(missing)} "
             f"({missing.mean():.1%}).", "",
             "## Rumore tra seed", "",
             "Pinball media dei 3 indici di ogni seed; spread = seed peggiore - seed migliore. Una differenza tra "
             "i due ensemble più piccola dello spread non è un miglioramento.", ""]
    lines += markdown_table(summary, ["modello", "pinball media seed", "spread seed"]) + [""]
    lines += [f"## Differenza appaiata {CANDIDATE} - {REFERENCE} (bootstrap sulle tile, 95%)", "",
              "Negativa = la media per mese sbaglia meno. Un intervallo che contiene 0 non è una differenza.", ""]
    lines += markdown_table(paired, PAIRED_COLUMNS) + [""]
    lines += ["## Per step", "", f"\"rif\" = {REFERENCE}.", ""] + markdown_table(steps, STEP_COLUMNS) + [""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
