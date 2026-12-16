"""Controllo finale del dataloader (comando `dataloader`).

Per ogni split (train diviso in parte "train" e "validation") costruisce WindowDataset,
scorre TUTTI i batch del DataLoader e controlla:
1. forme e convenzioni dell'interfaccia (check_batch), formato riempito, nessun NaN in input;
2. train e validation insieme danno tutto train, senza finestre in comune;
3. sul primo batch, le colonne del modello sono quelle dei file senza wind e day_of_year
: normalizzando i valori grezzi dei file si ritrovano le feature del batch,
   le maschere coincidono con quelle dei file e i target tornano in scala originale;
4. gli errori d'uso si fermano con un messaggio.
Stampa le forme di un batch, il numero di finestre e quanta parte del meteo E-OBS manca.
"""

import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from src.data import (EOBS, FUT_INPUT_FEATURES, HIST_INPUT_FEATURES, N_FEATURES,
                      N_FUT_INPUT_FEATURES, N_HIST_INPUT_FEATURES, N_INDICES, N_QUANTILES,
                      N_STEPS, OPTIONAL_SAMPLE_KEYS, SPLIT_DIRS, TRAIN, VALIDATION, WindowDataset,
                      check_batch, list_areas, load_area, make_loader, split_dir, window_sample)
from src.checks.interface import print_batch_shapes

TOLERANCE = 1e-4   # andata e ritorno in float32 (docs/interfaccia-dati.md, sezione scaler)


def check_dataloader(data_dir, scaler, labels, splits, batch_size):
    """Lancia i controlli sugli split indicati; solleva AssertionError al primo che fallisce."""
    _check_errors(data_dir, scaler, labels)
    print("Errori d'uso fermati con un messaggio: ok\n")
    for split in splits:
        parts = (TRAIN, VALIDATION) if split == TRAIN else (None,)
        datasets = {part: WindowDataset(data_dir, split, scaler, part, labels if split == TRAIN else None)
                    for part in parts}
        for part, ds in datasets.items():
            _check_all_batches(data_dir, ds, scaler, split if part is None else f"{split}/{part}", batch_size)
        if split == TRAIN:
            _check_train_partition(data_dir, scaler, labels, datasets)


def _check_all_batches(data_dir, ds, scaler, name, batch_size):
    """Scorre tutti i batch di un dataset e li controlla; il primo anche contro i file."""
    start = time.perf_counter()
    n, n_batches, eobs_missing, days = 0, 0, 0, 0
    for batch in make_loader(ds, batch_size, shuffle=False):
        check_batch(batch)
        assert batch.filled and batch.normalized, f"{name}: batch non nel formato riempito e normalizzato"
        if n_batches == 0:
            print_batch_shapes(batch, name)
            _check_against_files(data_dir, batch, scaler, ds.split)
        real = torch.arange(batch.x_hist.shape[1])[None, :] < batch.hist_len[:, None]
        eobs_missing += int(batch.hist_mask[..., EOBS].any(-1)[real].sum())
        days += int(real.sum())
        n += len(batch.hist_len)
        n_batches += 1
    print(f"{name}: {n} finestre in {n_batches} batch, controlli ok in {time.perf_counter() - start:.0f} s; "
          f"meteo E-OBS mancante nel {eobs_missing / days:.1%} dei giorni di storia; "
          f"confronto con i file: ok\n")


def _check_against_files(data_dir, batch, scaler, split):
    """Confronta il batch finestra per finestra con i file.

    Le feature del batch sono solo le colonne del modello (senza wind e day_of_year), che
    lo Scaler non sa invertire da sole: si normalizzano invece i valori grezzi dei file e
    se ne prendono le stesse colonne. I target si riportano in scala originale.
    """
    areas = {}
    for b, (area, i) in enumerate(zip(batch.meta["area"], batch.meta["idx"])):
        if area not in areas:
            areas[area] = load_area(data_dir, split, area)
        raw = window_sample(*areas[area], i, split)
        y = scaler.targets_inverse(batch.y[b].numpy())
        assert np.allclose(y, raw["y"], atol=TOLERANCE, equal_nan=True), f"{area}/{i}: target diversi dai file"
        for x_key, m_key, model_cols, n_cols, length in (
                ("x_hist", "hist_mask", HIST_INPUT_FEATURES, N_HIST_INPUT_FEATURES, batch.hist_len[b]),
                ("x_fut", "fut_mask", FUT_INPUT_FEATURES, N_FUT_INPUT_FEATURES, batch.fut_len[b])):
            x = getattr(batch, x_key)[b, :length, :n_cols].numpy()
            mask = getattr(batch, m_key)[b, :length].numpy()
            assert np.array_equal(mask, raw[m_key]), f"{area}/{i}: maschera di {x_key} diversa da quella dei file"
            expected = scaler.features(raw[x_key])[:, model_cols]
            ok = ~mask[:, model_cols]
            assert np.allclose(x[ok], expected[ok], atol=TOLERANCE, rtol=TOLERANCE), \
                f"{area}/{i}: {x_key} diverso dai file normalizzati"


def _check_train_partition(data_dir, scaler, labels, datasets):
    """Parte train e validation: nessuna finestra in comune e insieme tutto train."""
    windows = {part: {(area, i) for area, i, _ in ds.windows} for part, ds in datasets.items()}
    all_train = len(WindowDataset(data_dir, TRAIN, scaler, None, labels))
    common = windows[TRAIN] & windows[VALIDATION]
    assert not common, f"{len(common)} finestre sia in train sia in validation"
    total = len(windows[TRAIN]) + len(windows[VALIDATION])
    assert total == all_train, f"train + validation = {total}, ma train ha {all_train} finestre"
    print(f"train: parte train {len(windows[TRAIN])} + validation {len(windows[VALIDATION])} "
          f"= {all_train} finestre, nessuna in comune: ok\n")


def _check_errors(data_dir, scaler, labels):
    _assert_raises_value_error({
        "train senza etichette": lambda: WindowDataset(data_dir, TRAIN, scaler),
        "part fuori da train": lambda: WindowDataset(data_dir, "id", scaler, part=TRAIN),
        "part sconosciuta": lambda: WindowDataset(data_dir, TRAIN, scaler, "test", labels),
        "split sconosciuto": lambda: WindowDataset(data_dir, "test", scaler),
        "fill e scaler insieme": lambda: window_sample(*load_area(data_dir, "id", list_areas(data_dir, "id")[0]),
                                                       0, "id", fill=np.zeros(N_FEATURES), scaler=scaler),
    })


def _assert_raises_value_error(calls):
    """Verifica che ogni chiamata in `calls` {nome: fn} sollevi ValueError."""
    for name, call in calls.items():
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"errore d'uso non fermato: {name}")


def check_missing_targets(data_dir, scaler, labels, batch_size):
    """Controllo del test senza target: crea una copia temporanea di id senza target/target_mask/target_timestamps
    e verifica WindowDataset(allow_missing_targets=True), make_loader, check_batch ed errori."""
    start = time.perf_counter()
    src_id = split_dir(data_dir, "id")
    areas = list_areas(data_dir, "id")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dst_id = tmp_dir / SPLIT_DIRS["id"]
        dst_id.mkdir(parents=True)
        for area in areas:
            shutil.copy2(src_id / f"{area}.json", dst_id / f"{area}.json")
            arrays, _ = load_area(data_dir, "id", area)
            stripped = {k: v for k, v in arrays.items() if k not in OPTIONAL_SAMPLE_KEYS}
            np.savez(dst_id / f"{area}.npz", **stripped)

        first_arrays, first_meta = load_area(tmp_dir, "id", areas[0])
        _assert_raises_value_error({
            "WindowDataset senza flag": lambda: WindowDataset(tmp_dir, "id", scaler),
            "window_sample senza flag": lambda: window_sample(first_arrays, first_meta, 0, "id"),
            "WindowDataset su train con flag": lambda: WindowDataset(
                data_dir, TRAIN, scaler, part=TRAIN, labels=labels, allow_missing_targets=True),
            "window_sample su train con flag": lambda: window_sample(
                first_arrays, first_meta, 0, TRAIN, allow_missing_targets=True),
        })

        orig_ds = WindowDataset(data_dir, "id", scaler)
        ds = WindowDataset(tmp_dir, "id", scaler, allow_missing_targets=True)
        assert len(ds) == len(orig_ds) and ds.windows == orig_ds.windows, "finestre diverse dall'originale"

        n_batches = 0
        for batch, orig in zip(make_loader(ds, batch_size, shuffle=False),
                               make_loader(orig_ds, batch_size, shuffle=False)):
            pred = torch.zeros(len(batch.hist_len), N_STEPS, N_INDICES, N_QUANTILES, dtype=torch.float32)
            check_batch(batch, pred=pred)
            assert bool(batch.y_mask.all()), "y_mask non tutta True sui target mancanti"
            assert bool(torch.isnan(batch.y).all()), "y non tutta NaN sui target mancanti"
            assert batch.meta["target_dates"] == orig.meta["target_dates"], "target_dates diverse dalle vere"
            n_batches += 1

    print(f"id senza target ({len(ds)} finestre in {n_batches} batch): "
          f"y_mask=True, target_dates uguali alle vere, errori espliciti ok "
          f"in {time.perf_counter() - start:.1f} s")
