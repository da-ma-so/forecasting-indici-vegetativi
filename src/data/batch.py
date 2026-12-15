"""Interfaccia dati: da una finestra dei file a un campione, da più campioni a un Batch.

Interfaccia, valori mancanti e normalizzazione nel campione,
spiegate in docs/interfaccia-dati.md.
Modello (Maria), metriche (Sofia) e baseline usano questa forma dei dati.

- `window_sample`: una finestra -> campione (dizionario di array NumPy), grezzo,
  riempito in scala originale (fill) oppure normalizzato e riempito (scaler, per il modello);
- `collate_windows`: più campioni -> `Batch` di tensori torch, con padding fino alla
  sequenza più lunga del batch;
- `check_batch`: controlla forme, tipi e convenzioni di un Batch.

La normalizzazione con scaler.json di train è in src/data/scaler.py; il
dataset completo per split è in src/data/dataset.py.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from src.data.columns import (ALWAYS_OBSERVED, CLEAR_SKY_COL, FEATURE_NAMES, FUT_INPUT_FEATURES,
                              FUT_MASK_COLS, HIST_INPUT_FEATURES, HIST_MASK_COLS, INDICES,
                              MISSING_COLS, N_CLEAR_SKY, N_FEATURES, N_FUT_FEATURES, N_FUT_INPUT,
                              N_HIST_INPUT, N_INDICES, N_QUANTILES, N_STEPS, TARGET_NAMES)
from src.data.validation import TRAIN
from src.data.weather_fill import window_months

# --- Valori mancanti in input e colonne del modello -----------
#
# Il modello non può ricevere NaN. Ogni valore mancante si sostituisce con la media
# di train della feature (da scaler.json: dopo la normalizzazione vale 0) e si
# aggiunge una colonna di maschera (1 = valore mancante e riempito, 0 = valore vero):
# - le 7 feature meteo E-OBS (colonne 1-7), le uniche con NaN nei file:
#   7 colonne di maschera, in storia e futuro;
# - indici della storia (colonne 18-20): NaN fuori dai 3 passaggi clear-sky; mancano
#   sempre insieme, quindi una sola colonna "giorno clear-sky" (1 = indici osservati).
# wind e day_of_year non entrano nel formato riempito (EXCLUDED_INPUTS in columns.py,
# docs/interfaccia-dati.md). Il vento a 0 è un dato mancante che nel futuro, già sommato al rumore dei
# docenti, non si può riconoscere. Nel formato grezzo restano, con i valori dei file.
# Niente interpolazione nel tempo né imputazione dalle altre feature: le feature mancano
# quasi sempre per tutta la finestra, e il modello vede già le altre feature più la maschera.
# I target non si riempiono mai (restano NaN con y_mask).
# In alternativa alla media unica, il meteo E-OBS si può riempire con la media di train
# del mese (model.weather_fill = month, src/data/weather_fill.py).
#
# Ordine dei passi (window_sample): 1. (solo con lo scaler) normalizzazione di tutte le
# colonne dei file; 2. riempimento dei NaN, scelta delle colonne del modello, maschere.


def fill_values_from_scaler(scaler):
    """Valori di riempimento nella scala originale: le medie di scaler.json di train
    (una per feature, nell'ordine di FEATURE_NAMES). Dopo la normalizzazione valgono 0."""
    return np.asarray(scaler["mean"], dtype=np.float32)


# (chiave dell'input, chiave della maschera, colonne dei file che vanno al modello)
_INPUTS = (("x_hist", "hist_mask", HIST_INPUT_FEATURES), ("x_fut", "fut_mask", FUT_INPUT_FEATURES))


def _normalize(sample, scaler):
    """Feature e target del campione normalizzati con lo Scaler di train (src/data/scaler.py).
    I NaN restano NaN, quindi maschere e y_mask non cambiano."""
    out = dict(sample)
    out["x_hist"] = scaler.features(sample["x_hist"]).astype(np.float32)
    out["x_fut"] = scaler.features(sample["x_fut"]).astype(np.float32)
    out["y"] = scaler.targets(sample["y"]).astype(np.float32)
    out["normalized"] = True
    return out


def _fill_and_mask(sample, fill_hist, fill_fut):
    """Riempie i NaN, tiene le colonne del modello e aggiunge le maschere (formato riempito).

    fill_hist, fill_fut: valori di riempimento della storia e del futuro, nella stessa scala
    del campione, nell'ordine di FEATURE_NAMES. Ognuno è (21,), uguale per tutti i giorni
    (medie di train sui dati grezzi, zeri sui dati normalizzati), oppure (giorni, 21), una
    riga per giorno (media per mese, src/data/weather_fill.py). Restituisce un nuovo campione
    con x_hist (giorni, 27) e x_fut (giorni, 23) senza NaN e senza wind e day_of_year
    (layout in columns.py); hist_mask e fut_mask restano (giorni, 21) e (giorni, 18),
    con le colonne dei file.
    """
    out = dict(sample)
    for (x_key, m_key, model_cols), fill in zip(_INPUTS, (fill_hist, fill_fut)):
        x = sample[x_key]
        fill = _check_fill(fill, len(x), x_key)
        missing = np.isnan(x)
        filled = np.where(missing, fill[..., :x.shape[1]], x)
        cols = [filled[:, model_cols], missing[:, MISSING_COLS].astype(np.float32)]
        if x_key == "x_hist":
            cols.append((~missing[:, INDICES]).all(1, keepdims=True).astype(np.float32))
        out[x_key] = np.concatenate(cols, 1).astype(np.float32)
        out[m_key] = sample[m_key] | missing
    return out


def _check_fill(fill, n_days, x_key):
    """Valori di riempimento come float32, con un errore chiaro se la forma non torna."""
    fill = np.asarray(fill, dtype=np.float32)
    if fill.shape not in ((N_FEATURES,), (n_days, N_FEATURES)):
        raise ValueError(f"fill di {x_key} di forma {fill.shape}: attesi {N_FEATURES} valori, uno per ogni "
                         f"feature dei file (fill_values_from_scaler), oppure ({n_days}, {N_FEATURES}), "
                         "una riga per giorno")
    return fill


# --- Campione e Batch -----------------------------------------------------------------

@dataclass
class Batch:
    """Un batch nel formato concordato. B = finestre, T_h / T_f = giorni (con padding).

    Convenzione maschere: True = valore MANCANTE (come nei file), sia per i NaN veri
    sia per i giorni di padding. Per distinguere i due casi ci sono le lunghezze.

    Due formati di x_hist / x_fut (le maschere hanno sempre 21 e 18 colonne):
    - grezzo: 21 e 18 colonne, NaN dove manca, padding NaN;
    - riempito (window_sample con fill o scaler): 27 e 23 colonne, nessun NaN,
      padding 0. Con scaler (WindowDataset) feature e y sono normalizzati; y_mask non cambia.
      Senza wind e day_of_year; in più 7 maschere E-OBS (1 = mancante) e, nella storia,
      "giorno clear-sky" (1 = indici osservati). È il formato da dare al modello: le sue
      colonne si leggono con le costanti di columns.py (HIST_INPUT_NAMES, input_position).
    normalized dice se feature e y sono normalizzati (solo con scaler): i due formati
    riempiti hanno la stessa forma, e chi usa i valori (es. last_observed_targets)
    deve sapere in che scala sono.
    """
    x_hist: torch.Tensor      # (B, T_h, 21 o 27) float32: storia giornaliera
    hist_mask: torch.Tensor   # (B, T_h, 21) bool:    True = mancante o padding
    hist_len: torch.Tensor    # (B,) int64:           giorni veri di storia
    x_fut: torch.Tensor       # (B, T_f, 18 o 23) float32: futuro giornaliero, meteo GIÀ con rumore
    fut_mask: torch.Tensor    # (B, T_f, 18) bool:    True = mancante o padding
    fut_len: torch.Tensor     # (B,) int64:           giorni veri di futuro
    target_pos: torch.Tensor  # (B, 3) int64:         giorno del futuro (indice in x_fut) di ogni target
    y: torch.Tensor           # (B, 3, 3) float32:    [step, indice], NaN dove manca
    y_mask: torch.Tensor      # (B, 3, 3) bool:       True = target mancante (escluso da loss e metriche)
    meta: dict = field(default_factory=dict)  # liste lunghe B: split, part, area, idx, csv, climate, target_dates
    normalized: bool = False  # True = feature e y normalizzati con lo Scaler di train (window_sample con scaler)

    def to(self, device):
        """Sposta tutti i tensori sul device (meta resta com'è)."""
        return Batch(**{k: (v.to(device) if torch.is_tensor(v) else v)
                        for k, v in self.__dict__.items()})

    @property
    def filled(self):
        """True se il batch è nel formato riempito (N_HIST_INPUT = 27 colonne nella storia)."""
        return self.x_hist.shape[2] == N_HIST_INPUT


# Array dei file .npz letti da window_sample: chi tiene le aree in memoria (WindowDataset)
# può scartare gli altri (es. future_noise, history_timestamps).
# - REQUIRED_SAMPLE_KEYS: sempre necessari (incluso su un test nascosto senza target);
# - OPTIONAL_SAMPLE_KEYS: possono mancare con allow_missing_targets=True.
REQUIRED_SAMPLE_KEYS = ("history", "history_mask", "future", "future_mask",
                        "future_target_positions", "future_timestamps")
OPTIONAL_SAMPLE_KEYS = ("target", "target_mask", "target_timestamps")
SAMPLE_KEYS = REQUIRED_SAMPLE_KEYS + OPTIONAL_SAMPLE_KEYS


def _validate_sample_keys(arrays, area, split, allow_missing_targets):
    """Controlla che le chiavi richieste siano presenti e vieta target mancanti su train."""
    if allow_missing_targets and split == TRAIN:
        raise ValueError("allow_missing_targets=True non è permesso su train: per allenare servono i target veri")
    missing_req = [k for k in REQUIRED_SAMPLE_KEYS if k not in arrays]
    if missing_req:
        raise ValueError(f"{area}: mancano chiavi obbligatorie nei dati: {missing_req}")
    if not allow_missing_targets:
        missing_tgt = [k for k in ("target", "target_mask") if k not in arrays]
        if missing_tgt:
            raise ValueError(f"{area}: mancano {missing_tgt}; per prevedere su file senza target "
                             "passa allow_missing_targets=True")


def select_sample_arrays(arrays, area, split, allow_missing_targets=False):
    """Estrae gli array usati da window_sample controllando le chiavi obbligatorie e opzionali."""
    _validate_sample_keys(arrays, area, split, allow_missing_targets)
    return {k: arrays[k] for k in SAMPLE_KEYS if k in arrays}


def _read_targets(arrays, i, target_pos):
    """Legge target, target_mask e date dei target; se mancano (con flag attivo),
    restituisce y=NaN, y_mask=True e date ricavate da future_timestamps[i][target_pos]."""
    if "target" in arrays:
        y = np.asarray(arrays["target"][i], dtype=np.float32)
        y_mask = (np.asarray(arrays["target_mask"][i], dtype=bool)
                  if "target_mask" in arrays else np.isnan(y))
    else:
        y = np.full((N_STEPS, N_INDICES), np.nan, dtype=np.float32)
        y_mask = np.ones((N_STEPS, N_INDICES), dtype=bool)
    if "target_timestamps" in arrays:
        dates = arrays["target_timestamps"][i]
    else:
        ft = arrays["future_timestamps"][i]
        dates = [ft[int(pos)] for pos in target_pos]
    return y, y_mask, [str(t)[:10] for t in dates]


def window_sample(arrays, meta, i, split, part=None, fill=None, scaler=None,
                  allow_missing_targets=False, fill_table=None):
    """Campione della finestra i di un'area (output di load_area).

    part: parte della validation ("train", "val-zone", "val-cubi") per le finestre
    di train; per gli altri split, se non indicata, è il nome dello split.
    Tre formati (al massimo uno tra fill e scaler):
    - nessuno dei due: grezzo, valori dei file con i NaN;
    - fill (21 valori, fill_values_from_scaler): riempito in scala originale;
    - scaler (Scaler di train): feature e target normalizzati, poi riempiti con 0 più
      maschere. È il formato che WindowDataset dà al modello.
    I due formati riempiti non contengono wind e day_of_year (EXCLUDED_INPUTS).
    fill_table: solo con scaler, tabella (12, 21) normalizzata del riempimento per mese
    (monthly_fill_table di src/data/weather_fill.py): ogni giorno si riempie con la riga del
    suo mese. None = media unica di train (0 normalizzato), il default.
    allow_missing_targets: se True (non permesso su train), accetta file senza
    target/target_mask (y tutto NaN, y_mask tutto True); target_timestamps è sempre
    opzionale e si ricava da future_timestamps[i][future_target_positions[i]].
    """
    if fill is not None and scaler is not None:
        raise ValueError("window_sample: passare fill (scala originale) oppure scaler "
                         "(normalizzato, riempito con 0), non entrambi")
    if fill_table is not None and scaler is None:
        raise ValueError("window_sample: fill_table è nella scala normalizzata, va passata insieme a scaler")
    if meta["feature_names"] != FEATURE_NAMES or meta["target_names"] != TARGET_NAMES:
        raise ValueError(f"{meta['area']}: ordine delle feature o dei target diverso da quello atteso")
    _validate_sample_keys(arrays, meta["area"], split, allow_missing_targets)
    rec = meta["metadata_records"][i]
    target_pos = np.asarray(arrays["future_target_positions"][i], dtype=np.int64)
    y, y_mask, target_dates = _read_targets(arrays, i, target_pos)
    sample = {
        "x_hist": np.asarray(arrays["history"][i], dtype=np.float32),
        "hist_mask": np.asarray(arrays["history_mask"][i], dtype=bool),
        # "future" ha già il rumore sul meteo ("future_noise" è solo il rumore aggiunto)
        "x_fut": np.asarray(arrays["future"][i], dtype=np.float32)[:, :N_FUT_FEATURES],
        "fut_mask": np.asarray(arrays["future_mask"][i], dtype=bool)[:, :N_FUT_FEATURES],
        "target_pos": target_pos,
        "y": y,
        "y_mask": y_mask,
        "normalized": False,   # diventa True in _normalize (solo con scaler)
        "meta": {
            "split": split, "part": part or split, "area": meta["area"], "idx": i,
            "csv": rec["csv"], "climate": rec["climate"],
            "target_dates": target_dates,
        },
    }
    if fill is None and scaler is None:
        return sample
    if scaler is None:
        return _fill_and_mask(sample, fill, fill)
    sample = _normalize(sample, scaler)
    if fill_table is None:
        zeros = np.zeros(N_FEATURES, dtype=np.float32)   # la media di train normalizzata vale 0
        return _fill_and_mask(sample, zeros, zeros)
    hist_months, fut_months = window_months(arrays["future_timestamps"][i], len(sample["x_hist"]))
    fill_table = np.asarray(fill_table, dtype=np.float32)
    return _fill_and_mask(sample, fill_table[hist_months], fill_table[fut_months])


def _pad(seqs, fill):
    """Impila sequenze (giorni, F) di lunghezza diversa in un tensore (B, T_max, F)."""
    t_max = max(len(s) for s in seqs)
    out = np.full((len(seqs), t_max, seqs[0].shape[1]), fill, dtype=seqs[0].dtype)
    for b, s in enumerate(seqs):
        out[b, :len(s)] = s
    return torch.from_numpy(out)


def collate_windows(samples):
    """Da una lista di campioni (window_sample) a un Batch, con padding e maschera True.

    Il padding di x_hist e x_fut è NaN nel formato grezzo e 0 in quello riempito.
    Si passa come collate_fn al DataLoader di PyTorch.
    """
    meta = {k: [s["meta"][k] for s in samples] for k in samples[0]["meta"]}
    normalized = {s["normalized"] for s in samples}
    if len(normalized) != 1:
        raise ValueError("campioni normalizzati e non normalizzati nello stesso batch: "
                         "costruirli tutti con lo stesso window_sample(..., scaler=...)")
    pad = 0.0 if samples[0]["x_hist"].shape[1] == N_HIST_INPUT else np.nan
    return Batch(
        x_hist=_pad([s["x_hist"] for s in samples], pad),
        hist_mask=_pad([s["hist_mask"] for s in samples], True),
        hist_len=torch.tensor([len(s["x_hist"]) for s in samples], dtype=torch.int64),
        x_fut=_pad([s["x_fut"] for s in samples], pad),
        fut_mask=_pad([s["fut_mask"] for s in samples], True),
        fut_len=torch.tensor([len(s["x_fut"]) for s in samples], dtype=torch.int64),
        target_pos=torch.from_numpy(np.stack([s["target_pos"] for s in samples])),
        y=torch.from_numpy(np.stack([s["y"] for s in samples])),
        y_mask=torch.from_numpy(np.stack([s["y_mask"] for s in samples])),
        meta=meta,
        normalized=normalized.pop(),
    )


# --- Controllo del Batch ------------------------------------------------------------

def check_batch(batch, pred=None, n_quantiles=N_QUANTILES):
    """Controlla forme, tipi e convenzioni di un Batch (e, se data, di una previsione).

    La previsione del modello ha forma (B, 3, 3, Q): [step, indice, quantile],
    con i quantili nell'ordine di config.yaml (0.1, 0.5, 0.9).
    Solleva AssertionError al primo controllo che non torna.
    """
    _check_shapes(batch)
    assert isinstance(batch.normalized, bool), "normalized deve essere un bool"
    assert batch.filled or not batch.normalized, "batch normalizzato ma non riempito (window_sample con scaler riempie sempre)"
    pad_h, pad_f = _padding(batch)
    _check_common(batch, pad_h, pad_f)
    if batch.filled:
        _check_filled(batch, pad_h, pad_f)
    else:
        _check_raw(batch)
    if pred is not None:
        B = batch.x_hist.shape[0]
        expected = (B, N_STEPS, N_INDICES, n_quantiles)
        assert tuple(pred.shape) == expected, f"previsione {tuple(pred.shape)}, attesa {expected}"


def _padding(batch):
    """Posizioni di padding (B, T): True oltre la lunghezza vera della sequenza."""
    T_h, T_f = batch.x_hist.shape[1], batch.x_fut.shape[1]
    pad_h = torch.arange(T_h)[None, :] >= batch.hist_len[:, None]
    pad_f = torch.arange(T_f)[None, :] >= batch.fut_len[:, None]
    return pad_h, pad_f


def _check_shapes(batch):
    """Forma e tipo di ogni tensore, nel formato grezzo o riempito."""
    B, T_h, T_f = batch.x_hist.shape[0], batch.x_hist.shape[1], batch.x_fut.shape[1]
    expected = {
        "x_hist": ((B, T_h, N_HIST_INPUT if batch.filled else N_FEATURES), torch.float32),
        "hist_mask": ((B, T_h, N_FEATURES), torch.bool),
        "hist_len": ((B,), torch.int64),
        "x_fut": ((B, T_f, N_FUT_INPUT if batch.filled else N_FUT_FEATURES), torch.float32),
        "fut_mask": ((B, T_f, N_FUT_FEATURES), torch.bool),
        "fut_len": ((B,), torch.int64),
        "target_pos": ((B, N_STEPS), torch.int64),
        "y": ((B, N_STEPS, N_INDICES), torch.float32),
        "y_mask": ((B, N_STEPS, N_INDICES), torch.bool),
    }
    for name, (shape, dtype) in expected.items():
        t = getattr(batch, name)
        assert tuple(t.shape) == shape and t.dtype == dtype, \
            f"{name}: {tuple(t.shape)} {t.dtype}, atteso {shape} {dtype}"


def _check_common(batch, pad_h, pad_f):
    """Controlli validi in entrambi i formati: target, padding, posizioni, meta."""
    assert torch.equal(batch.y_mask, torch.isnan(batch.y)), "y_mask diversa da isnan(y)"
    # oltre la lunghezza vera c'è solo padding, sempre mascherato
    assert bool(batch.hist_mask[pad_h].all()) and bool(batch.fut_mask[pad_f].all()), "padding non mascherato"
    # i target cadono dentro la parte vera del futuro
    assert bool((batch.target_pos < batch.fut_len[:, None]).all()), "target_pos oltre la fine del futuro"
    B = batch.x_hist.shape[0]
    assert all(len(v) == B for v in batch.meta.values()), "meta con lunghezza diversa da B"


def _check_raw(batch):
    """Formato grezzo: la maschera segna esattamente i NaN (padding compreso)."""
    assert torch.equal(batch.hist_mask, torch.isnan(batch.x_hist)), "hist_mask diversa da isnan(x_hist)"
    assert torch.equal(batch.fut_mask, torch.isnan(batch.x_fut)), "fut_mask diversa da isnan(x_fut)"


def _check_filled(batch, pad_h, pad_f):
    """Formato riempito: nessun NaN, padding a 0, colonne di maschera coerenti."""
    assert not bool(torch.isnan(batch.x_hist).any() or torch.isnan(batch.x_fut).any()), "NaN in input"
    assert not bool(batch.x_hist[pad_h].any() or batch.x_fut[pad_f].any()), "padding diverso da 0"
    real_h, real_f = ~pad_h, ~pad_f
    hm = batch.x_hist[..., HIST_MASK_COLS][real_h]
    fm = batch.x_fut[..., FUT_MASK_COLS][real_f]
    assert torch.equal(hm, batch.hist_mask[..., MISSING_COLS][real_h].float()), "maschere della storia incoerenti"
    assert torch.equal(fm, batch.fut_mask[..., MISSING_COLS][real_f].float()), "maschere del futuro incoerenti"
    # nessun mancante fuori dalle colonne previste (altrimenti sarebbe riempito senza maschera)
    assert not bool(batch.hist_mask[..., ALWAYS_OBSERVED][real_h].any()), "mancanti nella storia in nubi/Fourier"
    assert not bool(batch.fut_mask[..., ALWAYS_OBSERVED][real_f].any()), "mancanti nel futuro in nubi/Fourier"
    clear = batch.x_hist[..., CLEAR_SKY_COL]
    assert torch.equal(clear[real_h], (~batch.hist_mask[..., INDICES]).all(-1)[real_h].float()), \
        "colonna giorno clear-sky incoerente"
    assert bool((clear.sum(1) == N_CLEAR_SKY).all()), \
        f"storia senza esattamente {N_CLEAR_SKY} giorni clear-sky"
