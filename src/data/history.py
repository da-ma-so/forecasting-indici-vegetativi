"""Cosa si sa della storia di una finestra: giorni clear-sky, ultimo valore osservato,
giorni ai target. Unica implementazione, usata da modello, baseline e metriche.

- `clear_sky_rows`, `last_clear_sky`: giorni clear-sky e ultimo indice osservato di un
  campione GREZZO, in scala originale (baseline);
- `last_observed_targets`: ultimo NDVI/GNDVI/EVI osservato nella scala dei TARGET
  normalizzati, per far prevedere al modello la variazione (residuo sulla persistenza);
- `days_to_targets`: giorni dall'ultimo passaggio osservato a ciascun target (orizzonte).

Le ultime due accettano un campione (window_sample) o un Batch, grezzo o riempito.
Perché serve last_observed_targets: nel formato normalizzato gli indici della storia
usano le statistiche delle FEATURE (mean[18:21]), i target quelle dei TARGET
(target_mean): lo stesso NDVI diventa due numeri diversi. Usare l'ultimo valore della
storia normalizzata come target normalizzato introduce un bias (NDVI +0,007 su id).
Dettagli in docs/interfaccia-dati.md, sezione "Ultimo valore osservato e giorni ai target".
"""

import numpy as np
import torch

from src.data.batch import Batch
from src.data.columns import (CLEAR_SKY_COL, HIST_INPUT_INDICES, INDICES, N_FEATURES,
                              N_HIST_INPUT)


# --- Campione grezzo (baseline) -----------------------------------------------------

def clear_sky_rows(x_hist):
    """Righe (giorni) della storia grezza (giorni, 21) in cui gli indici sono osservati.

    Gli indici della storia sono NaN fuori dai giorni clear-sky e mancano sempre
    tutti e tre insieme: si tengono le righe in cui nessuno è NaN, in ordine di tempo.
    """
    rows = np.flatnonzero(_clear_sky_days(x_hist))
    if len(rows) == 0:
        raise ValueError("storia senza nessun giorno clear-sky: ultimo valore e orizzonte non definiti")
    return rows


def last_clear_sky(x_hist):
    """Ultimo valore osservato di NDVI, GNDVI, EVI nella storia grezza (giorni, 21) -> (3,)."""
    return x_hist[clear_sky_rows(x_hist)[-1], INDICES]


# --- Campione o Batch (modello, metriche) -------------------------------------------

def days_to_targets(data):
    """Giorni dall'ultimo passaggio clear-sky osservato a ciascuno dei 3 target.

    data: campione (window_sample) -> array (3,) int64, oppure Batch -> tensore (B, 3) int64.
    Funziona nel formato grezzo e in quello riempito. x_fut[0] è il giorno dopo la fine
    della storia, quindi: giorni = (giorni di storia dopo l'ultimo passaggio) + target_pos + 1.
    Coincide con la differenza tra la data del target e quella dell'ultimo passaggio.
    """
    x_hist, target_pos, hist_len = _unpack(data)
    last = _last_clear_sky_day(x_hist)
    return (hist_len - 1 - last)[..., None] + target_pos + 1


def last_observed_targets(data, scaler):
    """Ultimo NDVI/GNDVI/EVI osservato, nella scala dei TARGET normalizzati: (3,) o (B, 3).

    data: campione o Batch, grezzo (scala originale) o normalizzato (WindowDataset con
    scaler). Il risultato è nella stessa scala di batch.y normalizzato, quindi pronto per
    il residuo sulla persistenza:
        pred = last_observed_targets(batch, scaler)[:, None, :, None] + delta   # (B, 3, 3, Q)
    Passi: ultimo giorno clear-sky; i 3 indici di quel giorno; se normalizzati, ritorno
    alla scala originale con le statistiche delle FEATURE; normalizzazione con quelle
    dei TARGET. Un formato riempito in scala originale (window_sample con fill) è
    rifiutato: non si saprebbe in che scala sono i valori.
    """
    x_hist, _, _ = _unpack(data)
    normalized = data.normalized if isinstance(data, Batch) else data["normalized"]
    filled = x_hist.shape[-1] == N_HIST_INPUT
    if filled and not normalized:
        raise ValueError("formato riempito in scala originale (window_sample con fill): usa il "
                         "formato normalizzato (WindowDataset con scaler) oppure quello grezzo")
    days = x_hist[..., HIST_INPUT_INDICES if filled else INDICES]     # (..., T, 3)
    last = _last_clear_sky_day(x_hist)
    values = _take_day(days, last)                                     # (..., 3)
    if normalized:
        values = scaler.history_indices_inverse(values)
    return scaler.targets(values)


# --- Una sola logica per campione e Batch, NumPy e torch ----------------------------

def _unpack(data):
    """(x_hist, target_pos, hist_len) di un campione o di un Batch.

    Per il campione hist_len è la lunghezza della storia (nessun padding); per il Batch
    serve per ignorare i giorni di padding, che comunque non sono mai clear-sky.
    """
    if isinstance(data, Batch):
        return data.x_hist, data.target_pos, data.hist_len
    x_hist = data["x_hist"]
    return x_hist, data["target_pos"], np.int64(len(x_hist))


def _clear_sky_days(x_hist):
    """(..., T) bool: True nei giorni clear-sky, nel formato grezzo o riempito.

    Grezzo (21 colonne): i 3 indici non sono NaN (il padding è NaN, quindi False).
    Riempito (27 colonne): colonna CLEAR_SKY_COL = 1 (il padding è 0, quindi False).
    """
    n_cols = x_hist.shape[-1]
    if n_cols == N_FEATURES:
        isnan = torch.isnan if torch.is_tensor(x_hist) else np.isnan
        return ~isnan(x_hist[..., INDICES]).any(-1)
    if n_cols == N_HIST_INPUT:
        return x_hist[..., CLEAR_SKY_COL] == 1
    raise ValueError(f"x_hist con {n_cols} colonne: attese {N_FEATURES} (grezzo) o "
                     f"{N_HIST_INPUT} (riempito)")


def _last_clear_sky_day(x_hist):
    """Indice dell'ultimo giorno clear-sky: scalare per un campione, (B,) per un Batch."""
    clear = _clear_sky_days(x_hist)
    if torch.is_tensor(clear):
        day = torch.arange(clear.shape[-1], device=clear.device)
        last = torch.where(clear, day, torch.full_like(day, -1)).max(-1).values
    else:
        last = np.where(clear, np.arange(clear.shape[-1]), -1).max(-1)
    if bool((last < 0).any()):
        raise ValueError("storia senza nessun giorno clear-sky: ultimo valore e orizzonte non definiti")
    return last


def _take_day(values, day):
    """values (..., T, C) e day (...) -> la riga del giorno indicato, (..., C)."""
    if torch.is_tensor(values):
        index = day[..., None, None].expand(*day.shape, 1, values.shape[-1])
        return torch.gather(values, -2, index).squeeze(-2)
    return np.take_along_axis(values, np.asarray(day)[..., None, None], axis=-2).squeeze(-2)
