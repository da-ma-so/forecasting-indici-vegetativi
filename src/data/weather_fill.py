"""Riempimento del meteo mancante: media unica di train oppure media per mese.

Le 7 variabili meteo E-OBS (EOBS in columns.py) sono le uniche feature con NaN nei file.
Nel formato riempito un valore mancante diventa la media di train della variabile,
la stessa per tutto l'anno: dopo la normalizzazione vale 0. Per una variabile stagionale
(radiazione, temperature) quel valore è lontano da quello tipico del giorno: a gennaio
la radiazione media di train è troppo alta, a luglio troppo bassa.

Questo modulo aggiunge un'alternativa da confrontare sulla validation:

- "mean" (default, quello di sempre): media unica di train, valore 0 normalizzato;
- "month": media di train del mese del giorno mancante, per le sole 7 variabili E-OBS.
  Le altre colonne (nubi, calendario, indici della storia) si riempiono come prima.

La scelta sta nella sezione `model` della config (`--set model.weather_fill=month`), così
viaggia dentro il checkpoint e `evaluate` riempie i dati come in training. Le config e i
checkpoint senza la chiave usano "mean": il modello finale e i risultati non cambiano.

Le medie per mese si calcolano sulla sola parte di train su cui si allena (non sulla
validation, né sui test), sui giorni di storia: il meteo del futuro ha il rumore aggiunto
dai docenti. Un giorno presente in più finestre (passo 4, finestre sovrapposte) conta una
volta per finestra. Si calcolano nella scala originale e poi si normalizzano con lo Scaler
di train, come la media unica.

Media per regione e per clima di Köppen sono scartate: per le regioni nuove (ood-s,
test nascosto) non esistono, e il clima lì è sempre `unknown`.
"""

import numpy as np

from src.data.columns import EOBS, FEATURE_NAMES
from src.data.files import list_areas, load_area
from src.data.validation import TRAIN

WEATHER_FILLS = ("mean", "month")
DEFAULT_WEATHER_FILL = "mean"
N_MONTHS = 12
N_EOBS = EOBS.stop - EOBS.start                     # 7
EOBS_NAMES = FEATURE_NAMES[EOBS]
ONE_DAY = np.timedelta64(1, "D")


def weather_fill_option(model_cfg):
    """Il riempimento scelto nella sezione model della config (o del checkpoint): "mean" se manca."""
    value = model_cfg.get("weather_fill", DEFAULT_WEATHER_FILL)
    if value not in WEATHER_FILLS:
        raise ValueError(f"model.weather_fill = {value!r}: usa uno tra {list(WEATHER_FILLS)}")
    return value


def window_months(future_timestamps, hist_len):
    """Mese (0 = gennaio, ..., 11 = dicembre) di ogni giorno di storia e di futuro.

    future_timestamps: le date dei giorni del futuro (un valore per giorno, consecutive).
    La storia sono gli hist_len giorni subito prima del primo giorno del futuro.
    Restituisce (mesi della storia (hist_len,), mesi del futuro (fut_len,)), int64.
    Si ferma se le date del futuro non sono giorni consecutivi: allora la storia non si
    potrebbe ricostruire così e i mesi sarebbero sbagliati senza nessun avviso.
    """
    future = np.asarray(future_timestamps).astype("datetime64[D]")
    if len(future) == 0:
        raise ValueError("future_timestamps vuoto: servono le date del futuro per sapere il mese")
    if (np.diff(future) != ONE_DAY).any():
        raise ValueError("le date del futuro non sono giorni consecutivi: il mese della storia non si può ricavare")
    history = future[0] - np.arange(hist_len, 0, -1) * ONE_DAY
    return _month_index(history), _month_index(future)


def _month_index(days):
    """Mese 0-11 di un array di date datetime64[D]."""
    return (days.astype("datetime64[M]").astype(np.int64) % N_MONTHS).astype(np.int64)


def monthly_weather_means(days):
    """Media per mese delle 7 variabili E-OBS, ignorando i NaN.

    days: iterabile di coppie (x, mesi): x (T, 21) grezzo in scala originale (le feature dei
    file), mesi (T,) da window_months. Restituisce (medie (12, 7), conteggi (12, 7)).
    Si ferma se un mese non ha nessun valore di una variabile: la sua media non esisterebbe.
    """
    sums = np.zeros((N_MONTHS, N_EOBS))
    counts = np.zeros((N_MONTHS, N_EOBS), dtype=np.int64)
    for x, months in days:
        values = np.asarray(x, dtype=np.float64)[:, EOBS]
        observed = ~np.isnan(values)
        np.add.at(sums, months, np.where(observed, values, 0.0))
        np.add.at(counts, months, observed)
    empty = np.argwhere(counts == 0)
    if len(empty):
        month, col = empty[0]
        raise ValueError(f"nessun valore di {EOBS_NAMES[col]} nel mese {month + 1}: la media per mese non esiste")
    return sums / counts, counts


def monthly_fill_table(eobs_means, scaler):
    """Tabella di riempimento normalizzata (12, 21): una riga per mese, nell'ordine di FEATURE_NAMES.

    Colonne E-OBS = media del mese (eobs_means, (12, 7) in scala originale); tutte le altre =
    media unica di train, cioè 0 dopo la normalizzazione, come nel riempimento "mean".
    """
    eobs_means = np.asarray(eobs_means, dtype=np.float64)
    if eobs_means.shape != (N_MONTHS, N_EOBS):
        raise ValueError(f"medie per mese di forma {eobs_means.shape}, attesa {(N_MONTHS, N_EOBS)}")
    table = np.tile(np.asarray(scaler.feature_mean, dtype=np.float64), (N_MONTHS, 1))
    table[:, EOBS] = eobs_means
    return np.asarray(scaler.features(table), dtype=np.float32)


def train_history_days(data_dir, labels):
    """Coppie (storia grezza (T, 21), mesi (T,)) delle finestre della parte train di train.

    Solo le finestre con etichetta TRAIN (load_validation_labels): la validation resta fuori.
    """
    for area in list_areas(data_dir, TRAIN):
        arrays, _ = load_area(data_dir, TRAIN, area)
        for i, part in enumerate(labels[area]):
            if part != TRAIN:
                continue
            history = np.asarray(arrays["history"][i])
            months, _ = window_months(arrays["future_timestamps"][i], len(history))
            yield history, months


def fill_table_for(model_cfg, data_dir, labels, scaler):
    """Tabella da passare a WindowDataset per il riempimento della config, None per "mean".

    Con "month" le medie si calcolano dalla parte train dei dati (stesso risultato a ogni
    chiamata: training e evaluate riempiono allo stesso modo).
    """
    if weather_fill_option(model_cfg) == "mean":
        return None
    means, _ = monthly_weather_means(train_history_days(data_dir, labels))
    print("Meteo mancante riempito con la media di train del mese (model.weather_fill = month)")
    return monthly_fill_table(means, scaler)
