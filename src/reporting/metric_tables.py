"""Controlli e tabelle delle metriche (comandi `metriche` e `tabella`).

Le metriche sono quelle di metrics.py dei docenti (src/evaluation/official_metrics.py), attraverso
l'adattatore src/evaluation/metrics.py.

`tabella`: scrive in results/ la tabella delle metriche delle baseline, una tabella per
insieme (results/baseline.md) e gli stessi numeri in CSV (results/baseline.csv). Prima di
scriverla controlla che la persistenza abbia MASE = 1 su ogni insieme e indice.

`metriche`: legge le previsioni salvate di un modello (predictions/<modello>/<insieme>.npz)
e stampa, per ogni insieme e indice, tutte le metriche. Per la persistenza controlla anche
la MASE = 1 e il MAE dell'NDVI per step con l'analisi esplorativa (docs/analisi-dataset.md,
sezione 4), calcolata con un codice indipendente.
"""

import numpy as np

from src.checks.baselines import EDA_DECIMALS, EDA_PERSISTENCE_MAE_NDVI
from src.models.baselines import EVAL_SETS
from src.data import INDEX_NAMES, NDVI
from src.evaluation.metrics import (ALL_METRICS, evaluate_data, metrics_table, nominal_coverage, write_table_csv,
                         write_table_markdown)
from src.evaluation.predictions import load_predictions

PERSISTENCE = "persistence"
TABLE_NAME = "baseline"  # results/baseline.md e results/baseline.csv
# La persistenza è il divisore della MASE dei docenti: la sua MASE vale 1 a meno degli
# arrotondamenti del float32 del file. Se non vale 1, la persistenza della baseline e
# quella della MASE (last_observation) non sono la stessa previsione.
MASE_ONE_TOLERANCE = 1e-5


def report_metrics(model_name, predictions_dir):
    """Metriche di un modello per insieme e indice, dalle previsioni salvate."""
    print(f"{model_name}: metriche per indice ({', '.join(INDEX_NAMES)})")
    for name in EVAL_SETS:
        data = load_predictions(predictions_dir / model_name / f"{name}.npz")
        values = evaluate_data(data)
        print(f"  {name} ({len(data['pred'])} finestre)")
        for metric in ALL_METRICS:
            print(f"    {metric:14s} " + "  ".join(f"{v:.4f}" for v in values[metric]))
        print(f"    (coverage attesa {nominal_coverage(data['quantiles']):.2f})")
        if model_name == PERSISTENCE:
            check_persistence_mase(values["MASE"], name)
            if name in EDA_PERSISTENCE_MAE_NDVI:
                _check_against_eda(name, data)


def write_tables(models, predictions_dir, results_dir, shown_dir):
    """Tabella delle metriche: results/<nome>.md e .csv, poi la stampa a schermo."""
    rows = metrics_table(predictions_dir, models, list(EVAL_SETS))
    for row in rows:
        if row["modello"] == PERSISTENCE:
            check_persistence_mase([row["MASE"]], f"{row['insieme']} {row['indice']}")
    note = ("Metriche in scala originale per indice, calcolate con `python -m src.main tabella` "
            "con metrics.py dei docenti (src/evaluation/official_metrics.py; definizioni in docs/metriche.md). "
            "MASE: divisore = MAE della persistenza sullo stesso insieme. CRPS = 2 × integrale a "
            "trapezi della pinball sui quantili. Coverage attesa 80%. Validation = val-zone + val-cubi.")
    write_table_markdown(rows, results_dir / f"{TABLE_NAME}.md", "Metriche delle baseline", note)
    write_table_csv(rows, results_dir / f"{TABLE_NAME}.csv")
    print((results_dir / f"{TABLE_NAME}.md").read_text(encoding="utf-8"))
    print(f"Tabella salvata in {shown_dir}/{TABLE_NAME}.md e {shown_dir}/{TABLE_NAME}.csv "
          f"({len(rows)} righe)")


def check_persistence_mase(mase_values, label):
    """Si ferma se la MASE della persistenza non vale 1."""
    mase_values = np.asarray(mase_values, dtype=np.float64)
    if not np.allclose(mase_values, 1.0, rtol=0, atol=MASE_ONE_TOLERANCE):
        raise AssertionError(
            f"{label}: MASE della persistenza {mase_values.round(6).tolist()}, attesa 1. La mediana della "
            "persistenza (last_clear_sky) e la persistenza 'naive' del file (last_observation dei docenti) "
            "sono diverse: rigenera le previsioni con python -m src.main baseline persistence e, se resta, "
            "confronta le due funzioni sulle finestre in cui differiscono")


def _check_against_eda(name, data):
    """MAE dell'NDVI per step della persistenza = analisi esplorativa (codice indipendente)."""
    per_step = evaluate_data(data, by_step=True)["MAE"][:, NDVI]
    expected = EDA_PERSISTENCE_MAE_NDVI[name]
    assert tuple(np.round(per_step, EDA_DECIMALS)) == expected, \
        f"{name}: MAE NDVI per step {per_step.round(EDA_DECIMALS)} diverso dall'analisi esplorativa {expected}"
    print(f"    MAE NDVI per step uguale all'analisi esplorativa {expected}: ok")
