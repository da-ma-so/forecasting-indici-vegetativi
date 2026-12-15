"""Metriche di valutazione: adattatore di metrics.py dei docenti.

Le formule sono SOLO in src/evaluation/official_metrics.py, copiato senza modifiche dallo script che i
docenti hanno mandato il 4 dicembre "per garantire uniformità nella valutazione". Questo
modulo non ricalcola nessuna metrica: porta il file delle previsioni (docs/formato-previsioni.md)
nella forma che vuole `metrics()` dei docenti e ne raccoglie i risultati per indice (e per step).

Cosa calcola metrics() dei docenti, per uno split e un indice, su tutti gli item validi
(item = coppia finestra, step; validi = target non NaN e |target| <= 1):
- sulla mediana (q = 0.5): MAE, RMSE, WMAPE (rapporto di somme) e MASE = MAE del modello /
  MAE della persistenza SUGLI STESSI ITEM (la persistenza ha MASE = 1 per costruzione);
- sui quantili: pinball (media sui quantili), CRPS = 2 x integrale a trapezi della pinball sui
  livelli (pesi 0.4, 0.8, 0.4 con 0.1/0.5/0.9), coverage dell'intervallo [primo, ultimo
  quantile], ampiezza media dell'intervallo, quota di item con quantili incrociati.
Le scelte superate (MASE con divisore su train, CRPS = 2 x pinball media) e i motivi
sono in docs/metriche.md.

La persistenza della MASE è `naive` (N, 3) del file delle previsioni: l'ultimo valore valido
di ogni indice nella storia, calcolato con last_observation dei docenti (src/evaluation/predictions.py).

Forme: pred (N, 3, 3, Q) = [finestra, step, indice, quantile]; y e y_mask (N, 3, 3), con
y_mask True = target mancante; naive (N, 3) = [finestra, indice].
"""

import inspect
import warnings
from pathlib import Path

import numpy as np

from src.models.baselines import MEDIAN
from src.data import INDEX_NAMES, N_INDICES, N_STEPS, QUANTILE_AXIS
from src.training.losses import pinball_values
from src.evaluation.official_metrics import _trapezoid as official_trapezoid
from src.evaluation.official_metrics import metrics as official_metrics
from src.evaluation.predictions import load_predictions

# Nome nelle nostre tabelle -> chiave del dizionario restituito da metrics() dei docenti.
# Aggiungere una metrica dei docenti alle tabelle = aggiungere una riga qui.
OFFICIAL_KEYS = {
    "MAE": "mae", "RMSE": "rmse", "WMAPE": "wmape", "MASE": "mase",
    "PINBALL": "pinball_loss", "CRPS": "crps", "COVERAGE": "coverage",
    "INTERVAL_WIDTH": "interval_width", "CROSSING_RATE": "crossing_rate",
}
ALL_METRICS = tuple(OFFICIAL_KEYS)
PERCENT_METRICS = ("COVERAGE", "CROSSING_RATE")   # nelle tabelle Markdown in percentuale
TABLE_DECIMALS = 4                                # cifre decimali nei file di results/
# Soglia di metrics() dei docenti: gli item con |target| oltre la soglia non contano. Si legge dalla
# firma della loro funzione, non si ricopia, così chi conta gli item usa la stessa regola.
TARGET_THRESHOLD = inspect.signature(official_metrics).parameters["threshold"].default


# --- Dalla previsione alla mediana -----------------------------------------------------

def median_forecast(pred, quantiles):
    """Mediana dalle previsioni del file: pred (N, 3, 3, Q) -> (N, 3, 3).

    Cerca il livello 0.5 in `quantiles` invece di assumere che sia in mezzo. Serve alle
    analisi che guardano gli errori finestra per finestra (src/exploration/gap.py).
    """
    pred, quantiles = _check_forecast(pred, quantiles)
    where = np.flatnonzero(np.isclose(quantiles, MEDIAN))
    if len(where) != 1:
        raise ValueError(f"quantili {quantiles.tolist()}: serve esattamente un livello {MEDIAN}")
    return pred[..., where[0]]


def nominal_coverage(quantiles):
    """Coverage attesa dell'intervallo tra il primo e l'ultimo quantile (0.9 - 0.1 = 0.8)."""
    return float(quantiles[-1]) - float(quantiles[0])


def excluded_targets(y, y_mask):
    """(N, 3, 3) bool, True = item che metrics() dei docenti non usa: target mancante (y_mask)
    oppure con |target| > TARGET_THRESHOLD. È l'unica regola degli item validi fuori da
    metrics(): la usano i conteggi dei target e il bootstrap appaiato, così
    lavorano sugli stessi item delle metriche ufficiali.
    """
    y, y_mask = np.asarray(y), np.asarray(y_mask)
    if y.shape != y_mask.shape:
        raise ValueError(f"y {y.shape} e y_mask {y_mask.shape}: servono della stessa forma (N, 3, 3)")
    return y_mask | (np.abs(np.nan_to_num(y)) > TARGET_THRESHOLD)


# --- Adattatore di metrics() dei docenti ------------------------------------------------

def evaluate_predictions(pred, y, y_mask, naive, quantiles, by_step=False):
    """Tutte le metriche dei docenti: {metrica: valori} nell'ordine di ALL_METRICS.

    pred (N, 3, 3, Q) in scala originale, quantili crescenti (Q = 1: previsione puntuale,
    allora le metriche sui quantili sono NaN); y, y_mask (N, 3, 3); naive (N, 3), oppure
    None se la MASE non serve (allora la MASE è NaN).
    by_step=False: un valore per indice, forma (3,), su tutti gli step insieme.
    by_step=True: un valore per step e indice, forma (3, 3) = [step, indice] (serve all'analisi degli errori);
    la MASE di uno step usa la persistenza sugli item di quello step.
    y_mask si applica mettendo NaN nei target, che è come metrics() riconosce i mancanti:
    così si possono escludere anche sottoinsiemi (es. una fascia di giorni in gap.py).
    Un gruppo senza target validi dà NaN.
    """
    pred, quantiles = _check_forecast(pred, quantiles)
    targets = _targets_with_nan(pred, y, y_mask)
    naive = _check_naive(naive, len(pred))
    step_groups = [[s] for s in range(N_STEPS)] if by_step else [list(range(N_STEPS))]
    out = {name: np.full((len(step_groups), N_INDICES), np.nan) for name in ALL_METRICS}
    for row, steps in enumerate(step_groups):
        for k in range(N_INDICES):
            result = _official(pred[:, steps, k, :], targets[:, steps, k], naive[:, k], quantiles)
            for name, key in OFFICIAL_KEYS.items():
                out[name][row, k] = result.get(key, np.nan)   # Q = 1: niente metriche sui quantili
    return {name: values if by_step else values[0] for name, values in out.items()}


def tail_rates(pred, y, y_mask, quantiles):
    """Quota di target sotto il primo quantile e sopra l'ultimo, per indice: due array (3,).

    La coverage dice solo quanti target cadono DENTRO l'intervallo [q0.1, q0.9]; un'uscita
    all'80% può nascondere code sbilanciate (es. 2% sotto q0.1 e 18% sopra q0.9, cioè
    previsioni spostate verso il basso). Qui si misurano le due code separate: con quantili
    ben calibrati valgono circa 0.1 e 0.1 (= primo livello e 1 - ultimo livello).
    Stessi item validi di metrics() dei docenti (excluded_targets) e stessi estremi della
    loro coverage (dentro = y >= lo e y <= hi), quindi coverage = 1 - sotto - sopra.
    pred (N, 3, 3, Q), y e y_mask (N, 3, 3). Un indice senza target validi dà NaN.
    """
    pred, quantiles = _check_forecast(pred, quantiles)
    valid = ~excluded_targets(y, y_mask)                       # (N, 3, 3)
    y = np.asarray(y)
    below = (y < pred[..., 0]) & valid
    above = (y > pred[..., -1]) & valid
    count = valid.sum(axis=(0, 1)).astype(np.float64)          # (3,) item validi per indice
    with np.errstate(invalid="ignore", divide="ignore"):
        return below.sum(axis=(0, 1)) / count, above.sum(axis=(0, 1)) / count


def _official(pred, target, naive, quantiles):
    """metrics() dei docenti su un gruppo. Con zero item validi le loro medie su array vuoti
    danno NaN (il valore giusto) con dei RuntimeWarning: si tacciono SOLO in quel caso."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = official_metrics(pred, target, naive, quantiles.tolist())
    if result["n_items"] > 0:
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return result


def _check_forecast(pred, quantiles):
    """Controlla una previsione del file: pred (N, 3, 3, Q) con Q = len(quantiles),
    livelli strettamente crescenti e valori che non si incrociano (docs/formato-previsioni.md).
    Restituisce (pred, quantiles) come array NumPy."""
    pred = np.asarray(pred)
    quantiles = np.asarray(quantiles, dtype=np.float64)
    if pred.ndim != 4 or pred.shape[1:3] != (N_STEPS, N_INDICES) or pred.shape[3] != len(quantiles):
        raise ValueError(f"pred {pred.shape}: attesa (N, {N_STEPS}, {N_INDICES}, {len(quantiles)}) "
                         "= [finestra, step, indice, quantile]")
    if (np.diff(quantiles) <= 0).any():
        raise ValueError(f"quantili {quantiles.tolist()}: devono essere strettamente crescenti")
    if (np.diff(pred, axis=QUANTILE_AXIS) < 0).any():
        raise ValueError("previsioni con quantili incrociati (es. q0.1 sopra q0.9): il formato chiede "
                         "valori non decrescenti; ordinarli con np.sort(pred, axis=-1)")
    return pred, quantiles


def _targets_with_nan(pred, y, y_mask):
    """Target (N, 3, 3) con NaN dove y_mask è True. Si ferma se y ha NaN non segnati in y_mask:
    vorrebbe dire una maschera sbagliata, che cambierebbe le metriche senza avvisare."""
    if not isinstance(y, np.ndarray) or not isinstance(y_mask, np.ndarray):
        raise ValueError("le metriche lavorano con array NumPy: per tensori torch usa .numpy()")
    if y.shape != pred.shape[:3] or y_mask.shape != y.shape:
        raise ValueError(f"y {y.shape} e y_mask {y_mask.shape}: attese (N, {N_STEPS}, {N_INDICES}) "
                         f"con lo stesso N di pred {pred.shape}")
    if (np.isnan(y) & ~y_mask).any():
        raise ValueError("y ha NaN dove y_mask dice che il target c'è: controlla la maschera")
    return np.where(y_mask, np.nan, y)


def _check_naive(naive, n_windows):
    """Persistenza (N, 3): un valore per finestra e indice. None -> tutto NaN (niente MASE)."""
    if naive is None:
        return np.full((n_windows, N_INDICES), np.nan)
    naive = np.asarray(naive)
    if naive.shape != (n_windows, N_INDICES):
        raise ValueError(f"naive {naive.shape}: atteso (N, {N_INDICES}) con N = {n_windows}, "
                         "l'ultimo valore osservato di ogni indice (chiave 'naive' del file delle previsioni)")
    return naive


# --- CRPS di ogni item, per i confronti appaiati ------------------------------------------

def crps_weights(quantiles):
    """Pesi w (Q,) del CRPS dei docenti: CRPS di un item = somma_q w_q x pinball_q.

    Il loro CRPS è 2 x integrale a trapezi della pinball sui livelli, cioè una somma pesata
    delle pinball dei quantili. I pesi si ricavano applicando la LORO funzione del trapezio
    alla matrice identità, così non si riscrive la formula: con 0.1/0.5/0.9 valgono 0.4, 0.8, 0.4.
    """
    quantiles = np.asarray(quantiles, dtype=np.float64)
    return 2 * official_trapezoid(np.eye(len(quantiles)), quantiles, axis=1)


def crps_per_item(pred, y, quantiles):
    """CRPS dei docenti per ogni item (N, 3, 3), NaN dove y è NaN. La media sugli item validi
    è il CRPS di metrics() (verificato in tests/test_metrics.py). Serve ai confronti appaiati
    con il bootstrap sulle tile, che hanno bisogno del valore di ogni item."""
    pred, quantiles = _check_forecast(pred, quantiles)
    return pinball_values(pred, np.asarray(y), quantiles) @ crps_weights(quantiles)


# --- Dal file delle previsioni alle tabelle ------------------------

def evaluate_data(data, keep=None, by_step=False):
    """Metriche di un file delle previsioni già letto (load_predictions), sulle finestre `keep`
    (maschera booleana (N,); None = tutte)."""
    keep = np.ones(len(data["pred"]), bool) if keep is None else keep
    return evaluate_predictions(data["pred"][keep], data["y"][keep], data["y_mask"][keep],
                                data["naive"][keep], data["quantiles"], by_step)


def evaluate_file(path):
    """Metriche per indice di un file delle previsioni. Restituisce ({metrica: (3,)}, finestre)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: per una baseline lancia "
                                f"python -m src.main baseline {path.parent.name}")
    data = load_predictions(path)
    return evaluate_data(data), len(data["pred"])


def window_metric_rows(data, model_name, set_name):
    """Righe per indice di un modello su tutto un file di previsioni o su una sua parte.

    data: dizionario di load_predictions. set_name: il nome dell'insieme (righe di tutte le
    finestre se è quello del file) oppure una parte (data["part"], es. val-zone, val-cubi).
    Restituisce una riga per indice, come metrics_table, con "finestre" = finestre usate.
    """
    keep = np.ones(len(data["pred"]), bool) if set_name not in set(data["part"]) else data["part"] == set_name
    values = evaluate_data(data, keep)
    return [_row(model_name, set_name, k, int(keep.sum()), values) for k in range(N_INDICES)]


def metrics_table(predictions_dir, models, set_names):
    """Righe della tabella: una per modello, insieme e indice.

    Legge predictions_dir/<modello>/<insieme>.npz. Ogni riga è un dizionario con
    "modello", "insieme", "indice", "finestre" e le metriche di ALL_METRICS.
    """
    rows = []
    for set_name in set_names:
        for model in models:
            values, n_windows = evaluate_file(Path(predictions_dir) / model / f"{set_name}.npz")
            rows += [_row(model, set_name, k, n_windows, values) for k in range(N_INDICES)]
    return rows


MEAN_INDEX = "media"   # nome della riga con la media dei 3 indici nelle tabelle


def index_mean_rows(rows):
    """Una riga in più per ogni (modello, insieme): la media delle metriche sui 3 indici.

    rows: righe di metrics_table. Serve per i riassunti (README, slide), dove una tabella per
    indice è troppo lunga. La media è semplice: i 3 indici pesano uguale, come nelle tabelle
    della scelta del tuning. Si ferma se un gruppo non ha esattamente gli N_INDICES indici,
    perché la media di 2 indici su 3 sembrerebbe un numero confrontabile e non lo è.
    """
    groups = {}
    for row in rows:
        groups.setdefault((row["modello"], row["insieme"]), []).append(row)
    means = []
    for (model, set_name), group in groups.items():
        if sorted(r["indice"] for r in group) != sorted(INDEX_NAMES):
            raise ValueError(f"{model} su {set_name}: servono una riga per ognuno di {INDEX_NAMES} per la media, "
                             f"trovate {[r['indice'] for r in group]}")
        means.append({"modello": model, "insieme": set_name, "indice": MEAN_INDEX, "finestre": group[0]["finestre"],
                      **{name: float(np.mean([r[name] for r in group])) for name in ALL_METRICS}})
    return means


def _row(model_name, set_name, k, n_windows, values):
    """Una riga di tabella: modello, insieme, indice k, finestre e le metriche dell'indice k."""
    return {"modello": model_name, "insieme": set_name, "indice": INDEX_NAMES[k], "finestre": n_windows,
            **{name: float(values[name][k]) for name in ALL_METRICS}}


def write_table_csv(rows, path):
    """Righe della tabella in CSV (separatore virgola, punto decimale), per tabelle e grafici."""
    keys = list(rows[0])
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join(_format_cell(row[k]) for k in keys))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table_markdown(rows, path, title, note=""):
    """Una tabella per insieme (opzione A): righe = modello e indice,
    colonne = le metriche di ALL_METRICS. Coverage e crossing rate in percentuale."""
    lines = [f"# {title}", ""]
    if note:
        lines += [note, ""]
    for set_name in dict.fromkeys(row["insieme"] for row in rows):
        set_rows = [row for row in rows if row["insieme"] == set_name]
        lines += [f"## {set_name} ({set_rows[0]['finestre']} finestre)", "",
                  "| Modello | Indice | " + " | ".join(ALL_METRICS) + " |",
                  "|---|---|" + "---:|" * len(ALL_METRICS)]
        for row in set_rows:
            cells = [format_metric(name, row[name]) for name in ALL_METRICS]
            lines.append(f"| {row['modello']} | {row['indice']} | " + " | ".join(cells) + " |")
        lines.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def format_metric(name, value):
    """Valore per la tabella Markdown: PERCENT_METRICS in percentuale, il resto con TABLE_DECIMALS cifre."""
    if np.isnan(value):
        return "n.d."
    return f"{value:.1%}" if name in PERCENT_METRICS else f"{value:.{TABLE_DECIMALS}f}"


def _format_cell(value):
    """Cella del CSV: numeri con TABLE_DECIMALS cifre dopo la virgola, testo così com'è."""
    if isinstance(value, float):
        return "" if np.isnan(value) else f"{value:.{TABLE_DECIMALS}f}"
    return str(value)
