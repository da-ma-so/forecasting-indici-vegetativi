"""Formato definitivo del file delle previsioni.

Lo usano tutti i modelli (baseline in src/models/baselines.py e reti in src/training/train.py) per
salvare le previsioni in `predictions/<modello>/<insieme>.npz`, e lo leggono gli
script di metriche e analisi (src/reporting/metric_tables.py, src/exploration/gap.py).
Specifica completa in docs/formato-previsioni.md.
"""

from pathlib import Path

import numpy as np

from src.data import FEATURE_NAMES, N_INDICES, N_STEPS, QUANTILE_AXIS, days_to_targets
from src.evaluation.official_metrics import last_observation

# Schema del file nell'ordine e coi tipi di docs/formato-previsioni.md.
# "U" indica stringhe NumPy Unicode (<U...), mai array di oggetti Python (object).
PREDICTION_SCHEMA = {
    "pred": np.dtype(np.float32),
    "quantiles": np.dtype(np.float32),
    "y": np.dtype(np.float32),
    "y_mask": np.dtype(np.bool_),
    "area": "U",
    "idx": np.dtype(np.int64),
    "part": "U",
    "target_dates": np.dtype("datetime64[D]"),
    "days_to_target": np.dtype(np.int16),
    "climate": "U",
    "naive": np.dtype(np.float32),
}
PREDICTION_KEYS = tuple(PREDICTION_SCHEMA)
STRING_KIND = "U"
INT16_INFO = np.iinfo(np.int16)


def save_predictions(path, pred, samples, quantiles):
    """Costruisce il dizionario delle previsioni (build_predictions), lo valida e lo salva in
    `.npz` compresso (write_predictions).

    path: destinazione (es. `predictions/persistence/validation.npz`).
    pred, samples, quantiles: come in build_predictions.
    Restituisce il dizionario salvato.
    """
    out = build_predictions(pred, samples, quantiles, name=str(path))
    write_predictions(path, out)
    return out


def build_predictions(pred, samples, quantiles, name="previsioni"):
    """Dizionario delle previsioni nel formato di docs/formato-previsioni.md, già validato.

    pred: previsioni in scala originale, forma (N, 3, 3, Q) = [finestra, step, indice, quantile].
    samples: lista di N campioni grezzi (window_sample) nello stesso ordine di `pred`.
    quantiles: livelli dei quantili (Q,), crescenti (es. [0.1, 0.5, 0.9]).
    name: nome usato nei messaggi di errore (di solito il file di destinazione).
    """
    path = name
    if not samples:
        raise ValueError(f"{path}: nessun campione da salvare")
    if hasattr(pred, "detach"):
        pred = pred.detach().cpu().numpy()

    if any(s["normalized"] for s in samples):
        raise ValueError(f"{path}: servono i campioni grezzi (WindowDataset senza scaler), non quelli "
                         "normalizzati: y e la persistenza 'naive' vanno salvati in scala originale")
    days = np.stack([days_to_targets(s) for s in samples])
    # Il range dell'int16 si controlla prima del cast per evitare troncamenti silenziosi.
    if (days < INT16_INFO.min).any() or (days > INT16_INFO.max).any():
        raise ValueError(
            f"{path}: days_to_target fuori dal range int16 [{INT16_INFO.min}, {INT16_INFO.max}] "
            f"(min={int(days.min())}, max={int(days.max())})"
        )

    out = {
        "pred": np.asarray(pred, dtype=np.float32),
        "quantiles": np.asarray(quantiles, dtype=np.float32),
        "y": np.stack([s["y"] for s in samples]).astype(np.float32),
        "y_mask": np.stack([s["y_mask"] for s in samples]).astype(bool),
        "area": np.array([s["meta"]["area"] for s in samples]),
        "idx": np.array([s["meta"]["idx"] for s in samples], dtype=np.int64),
        "part": np.array([s["meta"]["part"] for s in samples]),
        "target_dates": np.array([s["meta"]["target_dates"] for s in samples], dtype="datetime64[D]"),
        "days_to_target": days.astype(np.int16),
        "climate": np.array([s["meta"]["climate"] for s in samples]),
        "naive": naive_forecast(samples),
    }
    check_predictions(out, name=str(path))
    return out


def write_predictions(path, data):
    """Controlla il formato di `data` e lo salva in `.npz` compresso in `path` (crea la cartella)."""
    path = Path(path)
    check_predictions(data, name=str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def naive_forecast(samples):
    """Persistenza per la MASE: ultimo valore valido di NDVI, GNDVI, EVI nella
    storia di ogni campione GREZZO, con last_observation dei docenti -> (N, 3) float32.

    Si salva nel file perché la MASE dei docenti la vuole accanto alle previsioni: così le
    metriche si calcolano dal solo file, senza rileggere i dati. NaN se un indice non ha
    nessun valore valido nella storia (la MASE dei docenti esclude quegli item dal divisore).
    """
    return last_observation([s["x_hist"] for s in samples], [s["hist_mask"] for s in samples],
                            FEATURE_NAMES).astype(np.float32)


def load_predictions(path):
    """Legge un file `.npz` di previsioni senza `allow_pickle`, lo valida e restituisce un dict."""
    path = Path(path)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    check_predictions(data, name=str(path))
    return data


def check_predictions(data, name="previsioni"):
    """Controlla chiavi, tipi, forme e invarianti del formato (docs/formato-previsioni.md).

    Usata sia al salvataggio sia alla lettura: si ferma con ValueError e un messaggio
    che indica cosa non torna e cosa si aspettava.
    """
    _check_keys(data, name)
    _check_dtypes(data, name)
    _check_shapes(data, name)
    _check_values(data, name)


def _check_keys(data, name):
    keys = set(data)
    missing = [k for k in PREDICTION_KEYS if k not in keys]
    extra = sorted(keys - set(PREDICTION_KEYS))
    if missing or extra:
        hint = (
            " Il file è probabilmente nel formato provvisorio e va rigenerato con "
            "`python -m src.main baseline <nome>` (per una rete, con il suo comando di valutazione)."
            if missing else ""
        )
        raise ValueError(
            f"{name}: chiavi del file non valide (mancanti={missing}, in più={extra}); "
            f"attese {list(PREDICTION_KEYS)}.{hint}"
        )


def _check_dtypes(data, name):
    for key, expected in PREDICTION_SCHEMA.items():
        arr = data[key]
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"{name}: '{key}' ha tipo {type(arr).__name__}, atteso np.ndarray")
        if expected == STRING_KIND:
            if arr.dtype.kind != STRING_KIND:
                raise ValueError(
                    f"{name}: '{key}' ha dtype {arr.dtype}, atteso stringa Unicode (<U, non object)"
                )
        elif arr.dtype != expected:
            raise ValueError(f"{name}: '{key}' ha dtype {arr.dtype}, atteso {expected}")


def _check_shapes(data, name):
    quantiles = data["quantiles"]
    if quantiles.ndim != 1 or len(quantiles) == 0:
        raise ValueError(f"{name}: 'quantiles' ha forma {quantiles.shape}, attesa (Q,) con Q >= 1")
    pred = data["pred"]
    q = len(quantiles)
    if pred.ndim != 4:
        raise ValueError(
            f"{name}: 'pred' ha forma {pred.shape}, attesa (N, {N_STEPS}, {N_INDICES}, {q})"
        )
    n = pred.shape[0]
    expected_shapes = {
        "pred": (n, N_STEPS, N_INDICES, q),
        "quantiles": (q,),
        "y": (n, N_STEPS, N_INDICES),
        "y_mask": (n, N_STEPS, N_INDICES),
        "area": (n,),
        "idx": (n,),
        "part": (n,),
        "target_dates": (n, N_STEPS),
        "days_to_target": (n, N_STEPS),
        "climate": (n,),
        "naive": (n, N_INDICES),
    }
    for key in PREDICTION_KEYS:
        if data[key].shape != expected_shapes[key]:
            raise ValueError(
                f"{name}: '{key}' ha forma {data[key].shape}, attesa {expected_shapes[key]}"
            )


def _check_values(data, name):
    quantiles = data["quantiles"]
    if not np.isfinite(quantiles).all() or (np.diff(quantiles) <= 0).any():
        raise ValueError(
            f"{name}: 'quantiles' {quantiles.tolist()} devono essere finiti e strettamente crescenti"
        )

    pred = data["pred"]
    if not np.isfinite(pred).all():
        raise ValueError(f"{name}: 'pred' contiene valori non finiti (NaN o Inf)")
    if (np.diff(pred, axis=QUANTILE_AXIS) < 0).any():
        raise ValueError(
            f"{name}: 'pred' ha quantili incrociati (non crescenti sull'asse dei quantili)"
        )

    if not np.array_equal(data["y_mask"], np.isnan(data["y"])):
        raise ValueError(f"{name}: 'y_mask' non coincide con np.isnan(y)")

    if np.isnat(data["target_dates"]).any():
        raise ValueError(f"{name}: 'target_dates' contiene date mancanti (NaT)")

    days = data["days_to_target"]
    if (days <= 0).any():
        raise ValueError(
            f"{name}: 'days_to_target' deve essere > 0 (minimo trovato: {int(days.min())})"
        )
