"""Campione, formato riempito, colonne del modello e Batch (src/data/batch.py, columns.py)."""

import json

import numpy as np
import pytest
import torch

from conftest import EOBS_MISSING_DAY, WINDOWS
from src.data import (CLEAR_SKY_COL, DAY_OF_YEAR, EOBS, EXCLUDED_INPUTS, FUT_INPUT_NAMES, FUT_MASK_COLS,
                      HIST_INPUT_FEATURES, HIST_INPUT_INDICES, HIST_INPUT_NAMES, HIST_MASK_COLS, INDICES,
                      MISSING_COLS, N_FEATURES, N_FUT_FEATURES, N_FUT_INPUT, N_HIST_INPUT, N_INDICES,
                      N_QUANTILES, N_STEPS, OPTIONAL_SAMPLE_KEYS, SPLIT_DIRS, WIND, WindowDataset,
                      check_batch, collate_windows, fill_values_from_scaler, input_position,
                      make_loader, window_sample)


def _samples(area, **kwargs):
    arrays, meta = area
    return [window_sample(arrays, meta, i, "id", **kwargs) for i in range(len(WINDOWS))]


def test_layout_del_formato_riempito():
    """wind e day_of_year fuori; storia 19 + 7 maschere + clear-sky, futuro 16 + 7."""
    assert (N_HIST_INPUT, N_FUT_INPUT) == (27, 23)
    assert WIND not in HIST_INPUT_FEATURES and DAY_OF_YEAR not in HIST_INPUT_FEATURES
    assert set(EXCLUDED_INPUTS) == {WIND, DAY_OF_YEAR}
    assert input_position(INDICES.start) == HIST_INPUT_INDICES.start == 16
    assert HIST_INPUT_NAMES[input_position(3)] == "rainfall"
    assert HIST_INPUT_NAMES[CLEAR_SKY_COL] == "clear_sky"
    assert HIST_INPUT_NAMES[HIST_MASK_COLS][0] == FUT_INPUT_NAMES[FUT_MASK_COLS][0] == "missing_humidity"
    with pytest.raises(ValueError):
        input_position(WIND)


def test_batch_grezzo_con_padding_nan(area):
    batch = collate_windows(_samples(area))
    check_batch(batch)
    hist_lens = [w[0] for w in WINDOWS]
    assert batch.hist_len.tolist() == hist_lens and not batch.filled and not batch.normalized
    assert batch.x_hist.shape == (2, max(hist_lens), N_FEATURES)
    assert batch.x_fut.shape[2] == N_FUT_FEATURES
    short = hist_lens[1]
    assert torch.isnan(batch.x_hist[1, short:]).all() and batch.hist_mask[1, short:].all()


@pytest.mark.parametrize("normalized", [False, True])
def test_batch_riempito_con_padding_zero(area, scaler, normalized):
    kwargs = {"scaler": scaler} if normalized else {"fill": fill_values_from_scaler(
        {"mean": scaler.feature_mean.tolist()})}
    batch = collate_windows(_samples(area, **kwargs))
    check_batch(batch)
    assert batch.filled and batch.normalized == normalized
    assert batch.x_hist.shape[2] == N_HIST_INPUT and batch.x_fut.shape[2] == N_FUT_INPUT
    short = WINDOWS[1][0]
    assert not batch.x_hist[1, short:].any(), "padding diverso da 0"
    # colonna clear-sky: 1 esattamente nei giorni clear-sky della finestra 0
    assert torch.nonzero(batch.x_hist[0, :, CLEAR_SKY_COL]).flatten().tolist() == WINDOWS[0][1]
    # maschere E-OBS: 1 solo nel giorno in cui il meteo manca
    masks = batch.x_hist[0, :, HIST_MASK_COLS]
    assert masks[EOBS_MISSING_DAY].tolist() == [1.0] * len(MISSING_COLS)
    assert masks.sum() == len(MISSING_COLS)


def test_feature_del_modello_sono_le_colonne_dei_file(area, scaler):
    """Le feature riempite sono le colonne dei file senza wind e day_of_year, nello stesso ordine."""
    raw = _samples(area)[0]
    norm = _samples(area, scaler=scaler)[0]
    expected = scaler.features(raw["x_hist"])[:, HIST_INPUT_FEATURES]
    observed = ~np.isnan(expected)
    np.testing.assert_allclose(norm["x_hist"][:, :len(HIST_INPUT_FEATURES)][observed], expected[observed],
                               rtol=1e-5)
    assert (norm["x_hist"][EOBS_MISSING_DAY, input_position(EOBS.start)] == 0), "mancante non riempito con 0"


def test_errori_d_uso(area, scaler):
    arrays, meta = area
    raw, filled = _samples(area)[0], _samples(area, scaler=scaler)[0]
    with pytest.raises(ValueError):
        window_sample(arrays, meta, 0, "id", fill=np.zeros(N_FEATURES), scaler=scaler)
    with pytest.raises(ValueError):
        collate_windows([filled, dict(raw, normalized=False, x_hist=filled["x_hist"], x_fut=filled["x_fut"])])
    with pytest.raises(ValueError):
        window_sample(arrays, meta, 0, "id", fill=np.zeros(3))


def test_campione_e_dataset_senza_target(tmp_path, area, scaler):
    """File senza target/target_mask/target_timestamps, date ricavate e flag vietato su train."""
    arrays, meta = area
    stripped = {k: v for k, v in arrays.items() if k not in OPTIONAL_SAMPLE_KEYS}
    # Date calcolate a mano da START = 2020-03-01, hist_len=[10, 7], target_pos=[[2,6,10], [0,3,8]]
    expected_dates = [["2020-03-13", "2020-03-17", "2020-03-21"],
                      ["2020-03-08", "2020-03-11", "2020-03-16"]]

    samples = [window_sample(stripped, meta, i, "id", scaler=scaler, allow_missing_targets=True)
               for i in range(len(WINDOWS))]
    batch = collate_windows(samples)
    check_batch(batch, pred=torch.zeros(len(WINDOWS), N_STEPS, N_INDICES, N_QUANTILES))
    assert bool(batch.y_mask.all()) and bool(torch.isnan(batch.y).all())
    assert batch.meta["target_dates"] == expected_dates

    # WindowDataset su una cartella finta senza target
    split_folder = tmp_path / SPLIT_DIRS["id"]
    split_folder.mkdir()
    np.savez(split_folder / f"{meta['area']}.npz", **stripped)
    (split_folder / f"{meta['area']}.json").write_text(json.dumps(meta), encoding="utf-8")

    ds = WindowDataset(tmp_path, "id", scaler, allow_missing_targets=True)
    ds_batch = next(iter(make_loader(ds, batch_size=len(WINDOWS), shuffle=False)))
    check_batch(ds_batch)
    assert bool(ds_batch.y_mask.all()) and ds_batch.meta["target_dates"] == expected_dates

    # Errori espliciti: senza flag, su train con flag, o senza chiave obbligatoria
    with pytest.raises(ValueError, match="allow_missing_targets"):
        window_sample(stripped, meta, 0, "id")
    with pytest.raises(ValueError, match="allow_missing_targets"):
        WindowDataset(tmp_path, "id", scaler)
    with pytest.raises(ValueError, match="train"):
        window_sample(stripped, meta, 0, "train", allow_missing_targets=True)
    with pytest.raises(ValueError, match="train"):
        WindowDataset(tmp_path, "train", scaler, part="train",
                      labels={meta["area"]: ["train", "train"]}, allow_missing_targets=True)
    no_fut_ts = {k: v for k, v in stripped.items() if k != "future_timestamps"}
    with pytest.raises(ValueError, match="future_timestamps"):
        window_sample(no_fut_ts, meta, 0, "id", allow_missing_targets=True)
