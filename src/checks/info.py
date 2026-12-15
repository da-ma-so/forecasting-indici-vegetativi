"""Controllo dei dati scaricati (comando `info`, risultati in docs/analisi-dataset.md).

Apre ogni split e confronta i conteggi con le slide; cerca doppioni, target
mancanti e minicubi in comune tra split.
"""

from collections import Counter

import numpy as np

from src.data import SPLITS, TRAIN_AREAS_FILE, list_areas, load_area, split_dir

# Conteggi attesi: slide del corso per id, ood-s e ood-t. Per train il riferimento è la
# lista delle aree dei docenti: le slide dicono 55.338, ma non sono aggiornate.
EXPECTED_COUNTS = {"train": 55298, "id": 3336, "ood-s": 25619, "ood-t": 6512}


def split_summary(data_dir, split):
    """Riassunto di uno split per il controllo dei dati.

    Restituisce un dizionario con:
    - n: numero di finestre; areas: numero di aree (file .npz)
    - minicubes: insieme dei minicubi (nome del CSV di origine)
    - years: Counter dell'anno di inizio della storia di ogni finestra
    - windows: insieme dei parametri (step, history_window, forecast_window) trovati
    - near_dup: finestre con stesso minicubo e stesse date di un'altra finestra
    - same_hist_target: di queste, quelle con storia e target identici bit per bit
      a quelli della prima finestra con la stessa chiave (il futuro invece differisce sempre)
    - target_nan, target_missing: target NaN e target marcati come mancanti nella maschera
    """
    s = {"n": 0, "areas": 0, "minicubes": set(), "years": Counter(), "windows": set(),
         "near_dup": 0, "same_hist_target": 0, "target_nan": 0, "target_missing": 0}

    for area in list_areas(data_dir, split):
        arrays, meta = load_area(data_dir, split, area)
        records = meta["metadata_records"]
        if len(records) != len(arrays["target"]):
            raise ValueError(f"{split}/{area}: npz e json hanno un numero di finestre diverso")

        s["areas"] += 1
        s["n"] += len(records)
        s["windows"].add((meta["step"], meta["history_window"], meta["forecast_window"]))
        s["target_nan"] += int(np.isnan(arrays["target"]).sum())
        s["target_missing"] += int(arrays["target_mask"].sum())  # True = mancante

        # Un minicubo sta in una sola area, quindi i doppioni si cercano area per area.
        first = {}  # chiave della finestra -> indice della prima finestra con quella chiave
        for i, r in enumerate(records):
            s["minicubes"].add(r["csv"])
            s["years"][r["history_start"][:4]] += 1

            key = (r["csv"], r["history_start"], r["future_end"])
            if key not in first:
                first[key] = i
                continue
            j = first[key]
            s["near_dup"] += 1
            if (np.array_equal(arrays["history"][i], arrays["history"][j], equal_nan=True)
                    and np.array_equal(arrays["target"][i], arrays["target"][j], equal_nan=True)):
                s["same_hist_target"] += 1
    return s


def report_info(data_dir):
    """Stampa conteggi, anni, doppioni e minicubi in comune per tutti gli split."""
    summaries = {split: split_summary(data_dir, split) for split in SPLITS}

    on_disk = len(list(split_dir(data_dir, "train").glob("*.npz")))
    print(f"Train filtrato con {TRAIN_AREAS_FILE.name}: {summaries['train']['areas']} aree "
          f"su {on_disk} presenti su disco\n")
    print("Conteggi (confronto con le slide)")
    print(f"  {'split':6s} {'finestre':>9s} {'slide':>7s}  {'aree':>4s} {'minicubi':>8s}  stato")
    for split, s in summaries.items():
        expected = EXPECTED_COUNTS[split]
        status = "ok" if s["n"] == expected else f"diverso ({s['n'] - expected:+d})"
        print(f"  {split:6s} {s['n']:9d} {expected:7d}  {s['areas']:4d} {len(s['minicubes']):8d}  {status}")

    print("\nFinestre (step, storia, futuro), anni di inizio della storia")
    for split, s in summaries.items():
        years = ", ".join(f"{y}: {n}" for y, n in sorted(s["years"].items()))
        print(f"  {split:6s} {sorted(s['windows'])}  {years}")

    print("\nTarget e doppioni")
    print("  (quasi doppie = stesso minicubo e stesse date di un'altra finestra)")
    print(f"  {'split':6s} {'NaN':>5s} {'mancanti':>8s} {'quasi doppie':>12s} {'storia+target uguali':>20s}")
    for split, s in summaries.items():
        print(f"  {split:6s} {s['target_nan']:5d} {s['target_missing']:8d} "
              f"{s['near_dup']:12d} {s['same_hist_target']:20d}")

    print("\nMinicubi in comune tra split (train deve essere 0 con tutti)")
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            n = len(summaries[a]["minicubes"] & summaries[b]["minicubes"])
            print(f"  {a} & {b}: {n}")
