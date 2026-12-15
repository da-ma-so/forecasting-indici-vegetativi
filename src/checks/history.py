"""Controllo di last_observed_targets e days_to_targets (comando `storia`).

Su uno split di valutazione (id di default) controlla:
1. per ogni finestra, i giorni ai target coincidono con la differenza tra la data del
   target e quella dell'ultimo passaggio clear-sky (letta da history_timestamps);
2. la versione per Batch (normalizzato e grezzo, con padding) coincide con quella per
   campione, e i giorni sono multipli di 5 (cadenza di Sentinel-2);
3. last_observed_targets riportato in scala originale coincide con l'ultimo indice
   osservato dei file entro TOLERANCE, nel formato normalizzato e in quello grezzo;
4. la persistenza costruita così ha lo stesso MAE della persistenza vera; per confronto
   stampa il bias del residuo "ingenuo" (indici della storia normalizzati usati come
   target normalizzati), il motivo per cui la funzione esiste;
5. gli errori d'uso si fermano con un messaggio.
Infine stampa come cambia lo scarto del residuo ingenuo lungo i valori degli indici.
"""

import numpy as np
import torch

from src.data import (BATCH_AXIS, INDEX_NAMES, INDICES, N_STEPS, STEP_AXIS, WindowDataset,
                      clear_sky_rows, collate_windows, days_to_targets, fill_values_from_scaler,
                      last_clear_sky, last_observed_targets, list_areas, load_area, load_scaler,
                      make_loader, masked_mean, window_sample)
from src.models.baselines import MEDIAN
from src.evaluation.metrics import evaluate_predictions
from src.data.scaler import forward

TOLERANCE = 1e-5     # andata e ritorno in float32
SENTINEL_CADENCE = 5  # giorni tra due passaggi di Sentinel-2


def check_history(data_dir, scaler, split, batch_size):
    """Lancia i controlli sullo split indicato; solleva AssertionError al primo che fallisce."""
    _check_errors(data_dir, scaler, split)
    print("Errori d'uso fermati con un messaggio: ok\n")
    expected = _check_samples(data_dir, scaler, split)
    _check_batches(data_dir, scaler, split, batch_size, expected)
    _report_naive_offset(scaler)


def _check_samples(data_dir, scaler, split):
    """Controlli 1 e 3 finestra per finestra; restituisce {(area, i): (giorni, ultimo indice)}."""
    expected = {}
    for area in list_areas(data_dir, split):
        arrays, meta = load_area(data_dir, split, area)
        for i in range(len(arrays["target"])):
            sample = window_sample(arrays, meta, i, split)
            days = days_to_targets(sample)
            last_day = _day(arrays["history_timestamps"][i][clear_sky_rows(sample["x_hist"])[-1]])
            from_dates = np.array([(_day(t) - last_day).astype(int) for t in arrays["target_timestamps"][i]])
            assert np.array_equal(days, from_dates), f"{area}/{i}: giorni {days}, dalle date {from_dates}"
            last = last_clear_sky(sample["x_hist"])
            back = scaler.targets_inverse(last_observed_targets(sample, scaler))
            assert np.allclose(back, last, atol=TOLERANCE), f"{area}/{i}: ultimo valore {back}, nei file {last}"
            expected[(area, i)] = (days, last)
    print(f"{split}: {len(expected)} finestre, giorni ai target uguali alla differenza tra le date "
          f"e ultimo valore osservato uguale ai file: ok")
    return expected


def _check_batches(data_dir, scaler, split, batch_size, expected):
    """Controlli 2-4 sui Batch (normalizzato e grezzo, stesso ordine)."""
    loaders = [make_loader(WindowDataset(data_dir, split, s), batch_size, shuffle=False) for s in (scaler, None)]
    days, y, y_mask, pers, true_pers, naive = [], [], [], [], [], []
    for norm, raw in zip(*loaders):
        keys = list(zip(norm.meta["area"], norm.meta["idx"]))
        want_days = torch.from_numpy(np.stack([expected[k][0] for k in keys]))
        want_last = np.stack([expected[k][1] for k in keys])
        for batch in (norm, raw):
            assert torch.equal(days_to_targets(batch), want_days), "giorni del Batch diversi dal campione"
        last_norm = last_observed_targets(norm, scaler)                       # (B, 3) scala dei target
        assert torch.allclose(last_norm, last_observed_targets(raw, scaler), atol=TOLERANCE), \
            "ultimo valore diverso tra formato normalizzato e grezzo"
        back = scaler.targets_inverse(last_norm).numpy()
        assert np.allclose(back, want_last, atol=TOLERANCE), "ultimo valore del Batch diverso dai file"
        days.append(want_days.numpy())
        y.append(raw.y.numpy())
        y_mask.append(raw.y_mask.numpy())
        pers.append(back)
        true_pers.append(want_last)
        naive.append(_naive_last(want_last, scaler))
    days, y, y_mask = np.concatenate(days), np.concatenate(y), np.concatenate(y_mask)
    _report_days(split, days)
    _report_persistence(y, y_mask, *(np.concatenate(p) for p in (pers, true_pers, naive)))


def persistence_mae(last, y, y_mask):
    """MAE per indice (3,) della persistenza `last` (N, 3), ripetuta uguale per i 3 step,
    con metrics.py dei docenti (previsione puntuale: un solo quantile, la mediana)."""
    point = np.broadcast_to(last[:, None, :, None], (*y.shape, 1))
    return evaluate_predictions(point, y, y_mask, last, [MEDIAN])["MAE"]


def _naive_last(last, scaler):
    """Residuo "ingenuo", in scala originale: l'ultimo indice (B, 3) normalizzato con le
    statistiche delle FEATURE, come sta nella storia del batch, e letto come se fosse un
    target normalizzato. Solo per misurare il bias che last_observed_targets evita."""
    as_history = forward(last, scaler.feature_mean[INDICES], scaler.feature_var[INDICES], scaler.eps)
    return scaler.targets_inverse(as_history)


def _report_days(split, days):
    """Controllo 2 sui giorni: multipli di 5; mediana [min, max] per step."""
    assert (days % SENTINEL_CADENCE == 0).all(), f"giorni non multipli di {SENTINEL_CADENCE}"
    stats = ", ".join(f"step {s + 1}: {np.median(days[:, s]):.0f} [{days[:, s].min()}, {days[:, s].max()}]"
                      for s in range(N_STEPS))
    print(f"{split}: giorni ai target (Batch = campione, tutti multipli di {SENTINEL_CADENCE}): ok")
    print(f"   mediana [min, max]: {stats}\n")


def _report_persistence(y, y_mask, pers, true_pers, naive):
    """Controllo 4: MAE della persistenza da last_observed_targets e da last_clear_sky,
    e bias (errore medio, previsione - target) della persistenza corretta e di quella ingenua."""
    y_mask = y_mask.astype(bool)
    rows = {}
    for name, last in (("last_observed_targets", pers), ("persistenza vera", true_pers), ("residuo ingenuo", naive)):
        err = last[:, None, :] - y
        rows[name] = (persistence_mae(last, y, y_mask),
                      masked_mean(err, y_mask, dim=(BATCH_AXIS, STEP_AXIS)))
    assert np.allclose(rows["last_observed_targets"][0], rows["persistenza vera"][0], atol=TOLERANCE), \
        "MAE della persistenza diverso da quello della persistenza vera"
    print("Persistenza in scala originale, tutti gli step (bias = previsione - target):")
    print(f"   {'':22s} {'':5s}" + "".join(f"{n:>9s}" for n in INDEX_NAMES))
    for name, (mae, bias) in rows.items():
        print(f"   {name:22s} {'MAE':5s}" + "".join(f"{v:9.4f}" for v in mae))
        print(f"   {'':22s} {'bias':5s}" + "".join(f"{v:+9.4f}" for v in bias))
    print("last_observed_targets = persistenza vera: ok")


def _report_naive_offset(scaler, low=-0.2, high=1.0, n_points=601):
    """Scarto del residuo ingenuo (scala originale) lungo i valori possibili di un indice.

    Se fosse costante, il modello potrebbe correggerlo imparando un bias; con l'arcsinh
    invece cambia lungo i valori (e per EVI anche di segno).
    """
    values = np.repeat(np.linspace(low, high, n_points)[:, None], len(INDEX_NAMES), axis=1)
    offset = _naive_last(values, scaler) - values
    print(f"\nScarto del residuo ingenuo per valori tra {low} e {high} (scala originale):")
    for k, name in enumerate(INDEX_NAMES):
        print(f"   {name:5s} da {offset[:, k].min():+.4f} a {offset[:, k].max():+.4f}")


def _check_errors(data_dir, scaler, split):
    """Un formato riempito in scala originale o con colonne sbagliate deve dare errore."""
    area = list_areas(data_dir, split)[0]
    arrays, meta = load_area(data_dir, split, area)
    filled_orig = window_sample(arrays, meta, 0, split, fill=fill_values_from_scaler(load_scaler(data_dir)))
    normalized = window_sample(arrays, meta, 0, split, scaler=scaler)
    wrong_cols = dict(window_sample(arrays, meta, 0, split), x_hist=np.zeros((5, 4), np.float32))
    wrong = {
        "formato riempito in scala originale": lambda: last_observed_targets(filled_orig, scaler),
        "Batch riempito in scala originale": lambda: last_observed_targets(collate_windows([filled_orig]), scaler),
        "campioni normalizzati e non nello stesso batch": lambda: collate_windows([normalized, filled_orig]),
        "x_hist con colonne sbagliate": lambda: days_to_targets(wrong_cols),
    }
    for name, call in wrong.items():
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"errore d'uso non fermato: {name}")


def _day(timestamp):
    """Timestamp dei file -> giorno (datetime64[D])."""
    return np.datetime64(str(timestamp)[:10], "D")
