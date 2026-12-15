"""Analisi degli errori di un modello sulla validation (comando `errori`).

Confronta le previsioni salvate di un modello (predictions/<modello>/validation.npz, formato
docs/formato-previsioni.md) con quelle di un riferimento, di default la persistenza, sulle stesse finestre:

1. metriche per step (1-3), per fascia di giorni dall'ultimo passaggio osservato al target
   (DAY_BINS di src/exploration/gap.py) e per mese del target, per indice e per insieme
   (validation intera, val-zone, val-cubi; i mesi solo sulla validation intera, perché
   divisi per parte avrebbero troppo pochi target);
2. differenza appaiata modello - riferimento su MAE e CRPS, con intervallo al 95% dal
   bootstrap sulle tile (paired_comparison di src/exploration/extra_features.py).

Le metriche sono quelle di metrics.py dei docenti (src/evaluation/metrics.py): nessuna
formula è riscritta qui.

Solo validation: l'analisi serve a scegliere il modello, quindi id, ood-s e ood-t non si
guardano (regola del progetto). Non servono DATA/ né il checkpoint: bastano i file delle
previsioni, che contengono già target, maschere, parti, date e giorni ai target.
"""

from pathlib import Path

import numpy as np

from src.evaluation.evaluate import TABLE_SETS
from src.exploration.extra_features import paired_comparison
from src.exploration.gap import DAY_BINS, in_day_bin
from src.data import INDEX_NAMES, N_STEPS, VALIDATION
from src.evaluation.metrics import TARGET_THRESHOLD, evaluate_predictions, excluded_targets, write_table_csv
from src.evaluation.predictions import load_predictions

MONTHS = ("gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic")
PER_WINDOW_KEYS = ("pred", "y", "y_mask", "naive", "area", "idx", "part", "target_dates", "days_to_target",
                   "climate")
GROUP_METRICS = ("MAE", "MASE", "CRPS", "COVERAGE")
DECIMALS = 4


# --- Previsioni allineate ---------------------------------------------------------------

def load_validation(predictions_dir, model):
    """Previsioni salvate di `model` sulla validation, con un messaggio chiaro se mancano."""
    path = Path(predictions_dir) / model / f"{VALIDATION}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: per un checkpoint lancia `python -m src.main evaluate "
                                f"--checkpoint ...`, per una baseline `python -m src.main baseline {model}`")
    return load_predictions(path)


def align_to(data, ref):
    """Riordina le previsioni `ref` sulle finestre (area, idx) di `data`, nello stesso ordine.

    Si ferma se i due file non hanno le stesse finestre, gli stessi target o gli stessi
    quantili: un confronto su finestre diverse non è appaiato e darebbe numeri sbagliati.
    """
    keys = list(zip(data["area"], data["idx"].tolist()))
    position = {key: k for k, key in enumerate(zip(ref["area"], ref["idx"].tolist()))}
    missing = [key for key in keys if key not in position]
    if missing or len(position) != len(keys):
        raise ValueError(f"i due file non hanno le stesse finestre ({len(keys)} contro {len(position)}, "
                         f"mancanti nel riferimento: {missing[:3]}...): rigenera le previsioni sulla stessa validation")
    if not np.array_equal(data["quantiles"], ref["quantiles"]):
        raise ValueError(f"quantili diversi: {data['quantiles'].tolist()} contro {ref['quantiles'].tolist()}")
    order = np.array([position[key] for key in keys])
    aligned = {k: ref[k][order] for k in PER_WINDOW_KEYS}
    aligned["quantiles"] = ref["quantiles"]
    if not np.allclose(aligned["y"], data["y"], equal_nan=True):
        raise ValueError("stesse finestre ma target diversi: i due file vengono da dati diversi")
    if not np.allclose(aligned["naive"], data["naive"], equal_nan=True):
        raise ValueError("stesse finestre ma persistenza 'naive' diversa: la MASE dei due file non sarebbe "
                         "confrontabile; rigenera le previsioni con la stessa versione di src/evaluation/predictions.py")
    return aligned


# --- Gruppi di target: maschere (N, 3) per finestra e step -------------------------------

def step_groups(data):
    """Un gruppo per step: [("1", (N, 3) bool), ("2", ...), ("3", ...)]."""
    steps = np.broadcast_to(np.arange(N_STEPS), data["days_to_target"].shape)
    return [(str(s + 1), steps == s) for s in range(N_STEPS)]


def day_groups(data):
    """Un gruppo per fascia di giorni dall'ultimo passaggio osservato al target (DAY_BINS)."""
    return [(name, in_day_bin(data["days_to_target"], low, high)) for name, low, high in DAY_BINS]


def month_groups(data):
    """Un gruppo per mese del target, solo per i mesi presenti."""
    months = data["target_dates"].astype("datetime64[M]").astype(int) % 12   # 0 = gennaio
    return [(MONTHS[m], months == m) for m in range(len(MONTHS)) if (months == m).any()]


# Nome del raggruppamento -> (funzione dei gruppi, insiemi su cui calcolarlo).
GROUPINGS = {
    "step": (step_groups, TABLE_SETS),
    "giorni": (day_groups, TABLE_SETS),
    "mese": (month_groups, (VALIDATION,)),
}


# --- Metriche per gruppo ----------------------------------------------------------------

def set_selector(data, set_name):
    """(N,) bool: finestre dell'insieme, cioè una parte (val-zone, val-cubi) o tutto il file."""
    if set_name == VALIDATION:
        return np.ones(len(data["pred"]), bool)
    if set_name not in set(data["part"]):
        raise ValueError(f"insieme '{set_name}' assente nel file: parti presenti {sorted(set(data['part']))}")
    return data["part"] == set_name


def subset_metrics(data, pred, select):
    """MAE, MASE, CRPS e coverage per indice, (3,) ciascuna, sui soli target con select True.

    Le metriche sono quelle di metrics() dei docenti (src/evaluation/metrics.py): la MASE del gruppo è
    MAE / MAE della persistenza `naive` sugli stessi item. select: (N, 3) bool per finestra e
    step; vale per tutti e 3 gli indici. Restituisce anche il numero di target usati per indice,
    (3,), contati come i docenti: presenti e con |target| <= TARGET_THRESHOLD. Un gruppo vuoto
    dà metriche NaN.
    """
    if select.shape != data["y_mask"].shape[:2]:
        raise ValueError(f"select ha forma {select.shape}, attesa {data['y_mask'].shape[:2]} (finestra, step)")
    mask = data["y_mask"] | ~select[..., None]
    values = evaluate_predictions(pred, data["y"], mask, data["naive"], data["quantiles"])
    used = ~excluded_targets(data["y"], mask)
    return {name: values[name] for name in GROUP_METRICS}, used.sum(axis=(0, 1))


def grouped_rows(data, ref, grouping):
    """Righe del raggruppamento: una per insieme, gruppo e indice, modello contro riferimento.

    "quota" è la parte dei target validi dell'insieme che cade nel gruppo; "diff" è
    modello - riferimento (negativa = il modello sbaglia meno).
    """
    groups_of, set_names = GROUPINGS[grouping]
    groups = groups_of(data)
    rows = []
    for set_name in set_names:
        in_set = set_selector(data, set_name)[:, None]
        _, total = subset_metrics(data, data["pred"], np.broadcast_to(in_set, data["y_mask"].shape[:2]))
        for label, select in groups:
            model, n_targets = subset_metrics(data, data["pred"], select & in_set)
            base, _ = subset_metrics(data, ref["pred"], select & in_set)
            for k, index in enumerate(INDEX_NAMES):
                rows.append({
                    "insieme": set_name, "gruppo": grouping, "valore": label, "indice": index,
                    "target": int(n_targets[k]), "quota": float(n_targets[k] / total[k]),
                    "MAE": float(model["MAE"][k]), "MAE rif": float(base["MAE"][k]),
                    "diff MAE": float(model["MAE"][k] - base["MAE"][k]),
                    "MASE": float(model["MASE"][k]), "MASE rif": float(base["MASE"][k]),
                    "CRPS": float(model["CRPS"][k]), "CRPS rif": float(base["CRPS"][k]),
                    "diff CRPS": float(model["CRPS"][k] - base["CRPS"][k]),
                    "COVERAGE": float(model["COVERAGE"][k]), "COVERAGE rif": float(base["COVERAGE"][k]),
                })
    return rows


def paired_rows(data, ref, seed):
    """Differenza appaiata modello - riferimento per parte della validation e indice, con
    intervallo al 95% del bootstrap sulle tile (stessa regola di docs/baseline.md)."""
    result = paired_comparison(ref["pred"], data["pred"], data["y"], data["y_mask"], data["quantiles"],
                               data["area"], data["part"], np.random.default_rng(seed))
    rows = []
    for part, res in result.items():
        for k, index in enumerate(INDEX_NAMES):
            boot_mae, boot_crps = res["boot_mae"][k], res["boot_crps"][k]
            rows.append({
                "insieme": part, "indice": index, "tile": res["n_tiles"],
                "diff MAE": boot_mae["diff"], "MAE da": boot_mae["ci_diff"][0], "MAE a": boot_mae["ci_diff"][1],
                "diff CRPS": boot_crps["diff"], "CRPS da": boot_crps["ci_diff"][0], "CRPS a": boot_crps["ci_diff"][1],
            })
    return rows


# --- Uscita ------------------------------------------------------------------------------

def _cell(column, value):
    """Cella Markdown: coverage e quota in percentuale, differenze col segno, n.d. se vuota."""
    if isinstance(value, str) or isinstance(value, (int, np.integer)):
        return str(value)
    if np.isnan(value):
        return "n.d."
    if column.startswith(("COVERAGE", "quota")):
        return f"{value:.1%}"
    sign = "+" if column.startswith("diff") or column in ("MAE da", "MAE a", "CRPS da", "CRPS a") else ""
    return f"{value:{sign}.{DECIMALS}f}"


def markdown_table(rows, columns):
    """Righe come tabella Markdown con le sole colonne date, numeri allineati a destra."""
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join("---" if isinstance(rows[0][c], str) else "---:" for c in columns) + "|"]
    lines += ["| " + " | ".join(_cell(c, row[c]) for c in columns) + " |" for row in rows]
    return lines


def write_report(model, reference, group_rows, pair_rows, results_dir):
    """Scrive results/errori/<modello>.md e i due CSV (gruppi e confronto appaiato)."""
    out_dir = Path(results_dir) / "errori"
    columns = ["valore", "indice", "target", "quota", "MAE", "MAE rif", "diff MAE", "MASE", "MASE rif",
               "CRPS", "CRPS rif", "diff CRPS", "COVERAGE", "COVERAGE rif"]
    lines = [f"# Analisi degli errori: {model} contro {reference}", "",
             f"Metriche in scala originale sulla sola validation, calcolate con `python -m src.main errori "
             f"{model}` (src/reporting/errors.py) con metrics.py dei docenti (src/evaluation/metrics.py): target validi = "
             f"presenti e con |target| <= {TARGET_THRESHOLD:g}; MASE = MAE / MAE della persistenza sugli stessi "
             f"target del gruppo; CRPS = 2 x integrale a trapezi della pinball sui quantili. \"rif\" = "
             f"{reference}; \"diff\" = {model} - {reference} (negativa = {model} sbaglia meno); \"quota\" = "
             f"parte dei target validi dell'insieme nel gruppo. Coverage attesa dell'intervallo 0.1-0.9: 80%.", "",
             f"## Differenza appaiata {model} - {reference} (bootstrap sulle tile, 95%)", ""]
    lines += markdown_table(pair_rows, ["insieme", "indice", "tile", "diff MAE", "MAE da", "MAE a",
                                        "diff CRPS", "CRPS da", "CRPS a"]) + [""]
    titles = {"step": "Per step", "giorni": "Per giorni dall'ultimo passaggio osservato al target",
              "mese": "Per mese del target"}
    for grouping, title in titles.items():
        for set_name in dict.fromkeys(r["insieme"] for r in group_rows if r["gruppo"] == grouping):
            rows = [r for r in group_rows if r["gruppo"] == grouping and r["insieme"] == set_name]
            lines += [f"## {title}: {set_name}", ""] + markdown_table(rows, columns) + [""]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{model}.md").write_text("\n".join(lines), encoding="utf-8")
    write_table_csv(group_rows, out_dir / f"{model}-gruppi.csv")
    write_table_csv(pair_rows, out_dir / f"{model}-appaiato.csv")
    return out_dir / f"{model}.md"


def run_errors(model, reference, predictions_dir, results_dir, seed):
    """Comando `errori`: tabelle per step, giorni e mese più il confronto appaiato col riferimento."""
    if model == reference:
        raise ValueError(f"modello e riferimento sono lo stesso ('{model}'): scegli un altro --riferimento")
    data = load_validation(predictions_dir, model)
    ref = align_to(data, load_validation(predictions_dir, reference))
    group_rows = [row for grouping in GROUPINGS for row in grouped_rows(data, ref, grouping)]
    path = write_report(model, reference, group_rows, paired_rows(data, ref, seed), results_dir)
    print(path.read_text(encoding="utf-8"))
    print(f"\nTabelle in {path} e nei CSV accanto")
