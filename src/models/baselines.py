"""Baseline di riferimento (Dario).

- persistenza: ultimo valore clear-sky valido
- climatologia per giorno dell'anno, solo su train: globale e per classe di Köppen
- quantile regression lineare, tre quantili: pinball loss su 19 feature per finestra,
  stimata in modo esatto con la programmazione lineare

Ogni baseline è una classe con due metodi, così aggiungerne una tocca solo questo file
(una classe e una riga in BASELINES):
- `fit(samples)`: stima i suoi parametri sulla lista dei campioni della parte TRAIN di train
  (mai sulla validation né sugli split di test);
- `predict(sample)`: previsione di una finestra, forma (3, 3, Q) = [step, indice, quantile].
I campioni sono quelli grezzi di WindowDataset(..., scaler=None): scala originale, NaN
dove manca. Le previsioni sono in scala originale, come le metriche.

Le previsioni si salvano per ogni insieme di valutazione (EVAL_SETS) in
predictions/<baseline>/<insieme>.npz con `save_predictions` (src/evaluation/predictions.py),
nel formato concordato in docs/formato-previsioni.md.
"""

import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from src.data import (BATCH_AXIS, EOBS, EXCLUDED_TRAIN, FEATURE_NAMES, INDEX_NAMES, INDICES, N_CLEAR_SKY,
                      N_INDICES, STEP_AXIS, TRAIN, UNKNOWN_CLIMATE, VALIDATION,
                      WindowDataset, clear_sky_rows, days_to_targets, last_clear_sky,
                      load_validation_labels, masked_mean)
from src.training.losses import pinball_loss
from src.evaluation.predictions import save_predictions

MEDIAN = 0.5

# Insiemi su cui si producono le previsioni: nome -> (split, parte di train).
# validation = val-zone + val-cubi (la parte è salvata per finestra, per separarle).
EVAL_SETS = {
    "validation": (TRAIN, VALIDATION),
    "id": ("id", None),
    "ood-s": ("ood-s", None),
    "ood-t": ("ood-t", None),
}
# Aree di train escluse dal filtro: insieme in più per le previsioni di un checkpoint, solo
# per tarare e verificare la calibrazione. Non sta in EVAL_SETS perché non è un insieme di
# valutazione: non entra nelle tabelle delle metriche né nelle baseline.
EXCLUDED_SET = "escluse"
PREDICTION_SETS = {**EVAL_SETS, EXCLUDED_SET: (EXCLUDED_TRAIN, None)}


# --- Persistenza ---------------------------------------------------------

class Persistence:
    """Persistenza probabilistica.

    - Mediana: l'ultimo valore clear-sky osservato, uguale per i 3 step (persistenza pura).
    - Altri quantili: ultimo valore + quantile q dei residui (target - ultimo) stimati
      sulla parte train, uno per step e per indice: l'incertezza cresce con l'orizzonte.
    Parametri: `offsets` (3 step, 3 indici, Q), con l'offset della mediana a 0.
    """

    def __init__(self, quantiles):
        self.quantiles = np.asarray(quantiles, dtype=np.float64)
        if MEDIAN not in self.quantiles:
            raise ValueError(f"quantili {quantiles}: serve la mediana {MEDIAN}")
        self.offsets = None

    def fit(self, samples):
        """Quantili dei residui sui campioni della parte train; i target mancanti sono ignorati."""
        last = np.stack([last_clear_sky(s["x_hist"]) for s in samples])                 # (N, 3)
        return self.fit_arrays(last, np.stack([s["y"] for s in samples]),
                               np.stack([s["y_mask"] for s in samples]))

    def fit_arrays(self, last, y, y_mask):
        """Come fit, dagli array già raccolti: last (N, 3), y (N, 3, 3), y_mask (N, 3, 3).
        Serve alle analisi che leggono i dati un'area alla volta (src/exploration/gap.py)."""
        residuals = y - last[:, None, :]                                                # (N, 3, 3)
        residuals[y_mask] = np.nan
        offsets = np.nanquantile(residuals, self.quantiles, axis=0)                     # (Q, 3, 3)
        offsets[self.quantiles == MEDIAN] = 0.0
        self.offsets = np.moveaxis(offsets, 0, -1).astype(np.float32)                   # (3, 3, Q)
        if (np.diff(self.offsets, axis=-1) < 0).any():
            raise ValueError("offset dei quantili non crescenti: i quantili previsti si incrocerebbero")
        return self

    def predict(self, sample):
        return self.predict_arrays(last_clear_sky(sample["x_hist"]))                    # (3, 3, Q)

    def predict_arrays(self, last):
        """Previsione dall'ultimo valore osservato: last (..., 3) -> (..., 3 step, 3 indici, Q)."""
        if self.offsets is None:
            raise RuntimeError("Persistence: chiamare fit prima di predict")
        return np.asarray(last, dtype=np.float32)[..., None, :, None] + self.offsets


# --- Climatologia per giorno dell'anno -----------------------------------

DAYS_IN_YEAR = 366      # 29 febbraio compreso: negli anni bisestili lo spostamento è di 1 giorno
HALF_WINDOW_DAYS = 15   # osservazioni entro ±15 giorni (circolari) dal giorno dell'anno
MIN_OBSERVATIONS = 30   # sotto questa soglia i quantili di una classe di Köppen sono troppo rumorosi
GLOBAL = "global"       # chiave della climatologia di tutta train


def day_of_year(date):
    """Giorno dell'anno (1-366) di una data 'AAAA-MM-GG'."""
    return datetime.date.fromisoformat(date).timetuple().tm_yday


def target_observations(samples):
    """Osservazioni dei target dei campioni, ognuna contata UNA volta.

    Le finestre di train si sovrappongono (stride 4): lo stesso target (minicubo, data)
    compare in più finestre e conterebbe più volte nei quantili. Qui si tiene una sola
    copia per (area, minicubo, data).
    Restituisce doy (M,) int, values (M, 3) float con NaN dove il target manca,
    climate (M,) str.
    """
    seen = {}
    for s in samples:
        meta = s["meta"]
        for step, date in enumerate(meta["target_dates"]):
            key = (meta["area"], meta["csv"], date)
            if key not in seen:
                values = np.where(s["y_mask"][step], np.nan, s["y"][step])
                seen[key] = (day_of_year(date), values, meta["climate"])
    doy, values, climate = zip(*seen.values())
    return np.array(doy), np.stack(values).astype(np.float64), np.array(climate)


def circular_day_distance(day, doy):
    """Distanza in giorni tra `day` e ogni elemento di `doy`, sull'anno circolare (31/12 vicino a 1/1)."""
    diff = np.abs(doy - day)
    return np.minimum(diff, DAYS_IN_YEAR - diff)


def doy_quantile_table(doy, values, quantiles):
    """Quantili dei valori per ogni giorno dell'anno, con finestra di ±HALF_WINDOW_DAYS.

    doy (M,), values (M, 3) con NaN -> tabella (366, 3 indici, Q); la riga d-1 è il giorno d.
    Le celle (giorno, indice) con meno di MIN_OBSERVATIONS valori restano NaN: chi usa
    la tabella decide come sostituirle.
    """
    table = np.full((DAYS_IN_YEAR, values.shape[1], len(quantiles)), np.nan)
    for day in range(1, DAYS_IN_YEAR + 1):
        near = values[circular_day_distance(day, doy) <= HALF_WINDOW_DAYS]   # (m, 3)
        for k in range(values.shape[1]):
            observed = near[~np.isnan(near[:, k]), k]
            if len(observed) >= MIN_OBSERVATIONS:
                table[day - 1, k] = np.quantile(observed, quantiles)
    return table


class Climatology:
    """Climatologia globale: i quantili dei target di train vicini (±15 giorni) al giorno
    dell'anno di ogni step. Ignora la storia della finestra: misura quanto vale la sola stagione.

    Parametri: `tables` {chiave: (366, 3, Q)}; qui solo GLOBAL. La sottoclasse per
    Köppen aggiunge una tabella per classe.
    """

    by_climate = False

    def __init__(self, quantiles):
        self.quantiles = np.asarray(quantiles, dtype=np.float64)
        self.tables = None
        self.n_observations = {}      # chiave -> osservazioni uniche usate
        self.global_share = {}        # chiave -> quota di celle (giorno, indice) prese dalla globale

    def fit(self, samples):
        doy, values, climate = target_observations(samples)
        global_table = doy_quantile_table(doy, values, self.quantiles)
        if np.isnan(global_table).any():
            raise ValueError(f"climatologia globale: giorni con meno di {MIN_OBSERVATIONS} osservazioni; "
                             "allargare HALF_WINDOW_DAYS")
        self.tables, self.n_observations = {GLOBAL: global_table}, {GLOBAL: len(doy)}
        if self.by_climate:
            for name in sorted(set(climate) - {UNKNOWN_CLIMATE}):
                self._fit_climate(name, doy[climate == name], values[climate == name], global_table)
        return self

    def _fit_climate(self, name, doy, values, global_table):
        """Tabella di una classe di Köppen; le celle con pochi dati prendono la globale.
        La sostituzione è per (giorno, indice) intero, quindi i quantili non si incrociano."""
        table = doy_quantile_table(doy, values, self.quantiles)
        missing = np.isnan(table)
        self.tables[name] = np.where(missing, global_table, table)
        self.n_observations[name] = len(doy)
        self.global_share[name] = missing[..., 0].mean()

    def table_for(self, climate):
        """Tabella da usare per una classe: la sua se stimata, altrimenti la globale
        (classe unknown, sempre in ood-s, o assente dalla parte train)."""
        if self.tables is None:
            raise RuntimeError(f"{type(self).__name__}: chiamare fit prima di predict")
        return self.tables.get(climate, self.tables[GLOBAL]) if self.by_climate else self.tables[GLOBAL]

    def predict(self, sample):
        days = np.array([day_of_year(d) for d in sample["meta"]["target_dates"]])
        return self.table_for(sample["meta"]["climate"])[days - 1].astype(np.float32)   # (3, 3, Q)


class ClimatologyByClimate(Climatology):
    """Climatologia per classe di Köppen, con ripiego sulla globale (vedi Climatology)."""

    by_climate = True


# --- Quantile regression lineare -----------------------------------------

# Feature di una finestra per ogni step (window_features), in quest'ordine.
PAST_FEATURES = [f"{name}_passaggio_{k}" for k in range(1, N_CLEAR_SKY + 1) for name in INDEX_NAMES]
STEP_FEATURES = ["giorni_dall_ultimo", "doy_sin", "doy_cos"]
WEATHER_FEATURES = [f"{FEATURE_NAMES[j]}_media_futuro" for j in range(EOBS.start, EOBS.stop)]
QR_FEATURE_NAMES = PAST_FEATURES + STEP_FEATURES + WEATHER_FEATURES   # 9 + 3 + 7 = 19



def window_features(sample):
    """Feature di lunghezza fissa di una finestra grezza, una riga per step -> (3, 19) float64.

    Storia e futuro hanno lunghezze diverse in ogni finestra: il modello lineare vede
    solo questi riassunti (nomi in QR_FEATURE_NAMES).
    - i 3 passaggi clear-sky della storia, dal più vecchio al più recente, per NDVI,
      GNDVI, EVI (9 valori, uguali nei 3 step): livello e tendenza;
    - giorni dall'ultimo passaggio osservato al target dello step: l'orizzonte;
    - sin e cos del giorno dell'anno del target: la stagione;
    - media del meteo futuro E-OBS (7 variabili) dal primo giorno di futuro al target.
      Il vento è escluso (0 = mancante nel 53% dei giorni), le nubi pure (dicono solo
      quando ci sarà un passaggio). Se una variabile manca in tutti i giorni resta NaN:
      la sostituisce QuantileRegression con la media di train.
    """
    x_hist, x_fut, target_pos = sample["x_hist"], sample["x_fut"], sample["target_pos"]
    rows = clear_sky_rows(x_hist)
    if len(rows) != N_CLEAR_SKY:
        raise ValueError(f"{len(rows)} passaggi clear-sky nella storia, attesi {N_CLEAR_SKY}")
    past = x_hist[rows][:, INDICES].ravel()                                  # (9,)
    horizon = days_to_targets(sample)                                        # (3,) giorni
    features = []
    for step, (pos, days) in enumerate(zip(target_pos, horizon)):
        angle = 2 * np.pi * day_of_year(sample["meta"]["target_dates"][step]) / DAYS_IN_YEAR
        weather = nan_column_mean(x_fut[:pos + 1, EOBS])
        features.append(np.concatenate([past, [days, np.sin(angle), np.cos(angle)], weather]))
    return np.stack(features).astype(np.float64)


def nan_column_mean(x):
    """Media per colonna ignorando i NaN; NaN (senza avvisi) se la colonna è tutta NaN."""
    observed = ~np.isnan(x)
    count = observed.sum(axis=0)
    total = np.where(observed, x, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def fit_linear_quantiles(features, y, y_mask, quantiles):
    """Coefficienti che minimizzano la pinball loss sulla parte train, in modo esatto.

    features (N, 3 step, F) già standardizzate, y (N, 3, 3) con NaN, y_mask (N, 3, 3)
    True = mancante. Un modello lineare per ogni (step, indice, quantile): 27 regressioni
    indipendenti, ognuna sui soli target validi, risolte con solve_linear_quantile.
    Restituisce weight (3, 3, F, Q), bias (3, 3, Q) e la pinball loss finale sulla parte
    train (pinball_loss di src/training/losses.py, media su target validi e quantili).
    """
    n_steps, n_features = features.shape[1:]
    if y.shape != (len(features), n_steps, N_INDICES) or y_mask.shape != y.shape:
        raise ValueError(f"forme incompatibili: features {features.shape}, y {y.shape}, "
                         f"y_mask {y_mask.shape}; attese (N, 3, F), (N, 3, {N_INDICES}), come y")
    weight = np.zeros((n_steps, N_INDICES, n_features, len(quantiles)))
    bias = np.zeros((n_steps, N_INDICES, len(quantiles)))
    for step in range(n_steps):
        for index in range(N_INDICES):
            valid = ~y_mask[:, step, index]
            for k, q in enumerate(quantiles):
                bias[step, index, k], weight[step, index, :, k] = solve_linear_quantile(
                    features[valid, step], y[valid, step, index], q)
    pred = linear_quantiles(features, weight, bias)
    loss = pinball_loss(torch.as_tensor(pred), torch.as_tensor(y), torch.as_tensor(y_mask), quantiles)
    return weight, bias, float(loss)


def solve_linear_quantile(x, y, q):
    """Quantile regression lineare esatta: (intercetta, coefficienti (F,)) che minimizzano
    sum_i pinball_q(y_i - intercetta - x_i · coefficienti), con x (N, F) e y (N,) senza NaN.

    È un problema di programmazione lineare: si risolve la sua forma duale (Koenker,
    "Quantile Regression", 2005, cap. 6)
        max  y · a   con  X1^T a = (1 - q) X1^T 1,   0 <= a_i <= 1,   X1 = [1, x],
    che ha solo F + 1 vincoli invece degli N della primale (circa 6 s invece di 4 minuti
    con N = 36.000). I coefficienti sono i moltiplicatori dei vincoli (`eqlin.marginals`,
    col segno cambiato perché linprog minimizza -y · a).
    Perché non Adam: l'ottimo esatto non dipende dall'ordine delle somme,
    quindi è uguale su macchine diverse, ed è l'ottimo vero e non un punto vicino.
    Con N <= F + 1 righe (solo nei test con pochi dati) l'ottimo non è unico: si ottiene
    uno dei possibili.
    """
    if len(y) == 0:
        raise ValueError(f"nessun target valido per la quantile regression q={q}")
    x1 = np.column_stack([np.ones(len(y)), x])
    result = linprog(-y, A_eq=x1.T, b_eq=(1 - q) * x1.sum(axis=0), bounds=(0, 1), method="highs")
    if result.status != 0:
        raise RuntimeError(f"quantile regression (q={q}) non risolta: {result.message}")
    coefficients = -result.eqlin.marginals
    return coefficients[0], coefficients[1:]


def linear_quantiles(features, weight, bias):
    """Previsione lineare: features (N, 3, F) -> (N, 3 step, 3 indici, Q)."""
    return np.einsum("nsf,skfq->nskq", features, weight) + bias


class QuantileRegression:
    """Quantile regression lineare sulle feature di window_features (più eventuali extra).

    Parametri stimati sulla parte train: medie per sostituire le feature mancanti,
    media e deviazione standard per standardizzarle, weight (3, 3, F, Q) e bias (3, 3, Q).
    `extra_features`: funzione opzionale `sample -> (3, K)` per esperimenti con feature
    aggiuntive (es. Köppen); con None (default) usa solo le 19 feature di `window_features`.
    Stimati separatamente, i quantili possono incrociarsi: in predict si ordinano
    (rearrangement), che non peggiora mai la pinball loss.
    """

    def __init__(self, quantiles, extra_features=None):
        self.quantiles = np.asarray(quantiles, dtype=np.float64)
        self.extra_features = extra_features
        self.weight = None
        self.train_loss = None
        self.train_below = None   # quota dei target di train sotto ogni quantile previsto: ~q se converge

    def _sample_features(self, sample):
        base = window_features(sample)
        if self.extra_features is None:
            return base
        extra = np.asarray(self.extra_features(sample), dtype=np.float64)
        if extra.ndim != 2 or extra.shape[0] != base.shape[0]:
            raise ValueError(f"extra_features ha forma {extra.shape}, attesa ({base.shape[0]}, K)")
        return np.concatenate([base, extra], axis=1)

    def fit(self, samples):
        raw = np.stack([self._sample_features(s) for s in samples])             # (N, 3, F)
        self.fill = np.nanmean(raw, axis=0)                                      # (3, F)
        filled = np.where(np.isnan(raw), self.fill, raw)
        self.mean, self.std = filled.mean(axis=0), filled.std(axis=0)
        self.std[self.std == 0] = 1.0                 # feature costanti: nessuna divisione per 0
        y = np.stack([s["y"] for s in samples])
        y_mask = np.stack([s["y_mask"] for s in samples])
        z = self._standardize(raw)
        self.weight, self.bias, self.train_loss = fit_linear_quantiles(z, y, y_mask, self.quantiles)
        below = (y[..., None] < linear_quantiles(z, self.weight, self.bias)).astype(np.float64)
        self.train_below = masked_mean(below, y_mask, dim=(BATCH_AXIS, STEP_AXIS))   # (3 indici, Q)
        return self

    def _standardize(self, raw):
        return (np.where(np.isnan(raw), self.fill, raw) - self.mean) / self.std

    def predict(self, sample):
        if self.weight is None:
            raise RuntimeError("QuantileRegression: chiamare fit prima di predict")
        z = self._standardize(self._sample_features(sample)[None])              # (1, 3, F)
        pred = linear_quantiles(z, self.weight, self.bias)[0]                    # (3, 3, Q)
        return np.sort(pred, axis=-1).astype(np.float32)


BASELINES = {"persistence": Persistence, "climatology": Climatology,
             "climatology-koppen": ClimatologyByClimate, "quantreg": QuantileRegression}


# --- Esecuzione: fit su train, previsioni e salvataggio ------------------------------

def run_baseline(name, data_dir, validation_file, quantiles, out_dir):
    """Stima la baseline `name` sulla parte train e salva le previsioni di ogni EVAL_SETS.

    Restituisce {insieme: dizionario salvato}, per i controlli.
    """
    if name not in BASELINES:
        raise ValueError(f"Baseline sconosciuta '{name}', scegli tra {list(BASELINES)}")
    labels = load_validation_labels(data_dir, validation_file)
    train_ds = WindowDataset(data_dir, TRAIN, None, part=TRAIN, labels=labels)
    model = BASELINES[name](quantiles).fit([train_ds[k] for k in range(len(train_ds))])
    results = {}
    for set_name, (split, part) in EVAL_SETS.items():
        ds = WindowDataset(data_dir, split, None, part=part, labels=labels if split == TRAIN else None)
        samples = [ds[k] for k in range(len(ds))]
        pred = np.stack([model.predict(s) for s in samples]).astype(np.float32)
        results[set_name] = save_predictions(Path(out_dir) / name / f"{set_name}.npz", pred, samples, quantiles)
    return model, results
