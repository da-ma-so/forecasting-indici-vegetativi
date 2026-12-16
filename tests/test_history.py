"""Ultimo valore osservato e giorni ai target (src/data/history.py)."""

import numpy as np
import pytest
import torch

from conftest import EXPECTED_DAYS, WINDOWS
from src.data import (INDICES, clear_sky_rows, collate_windows, days_to_targets, fill_values_from_scaler,
                      last_clear_sky, last_observed_targets, window_sample)


def _sample(area, i, **kwargs):
    arrays, meta = area
    return window_sample(arrays, meta, i, "id", **kwargs)


def _batch(area, **kwargs):
    return collate_windows([_sample(area, i, **kwargs) for i in range(len(WINDOWS))])


def _last_values(w):
    """Ultimo indice osservato della finestra w, come costruito in conftest: 0.5 + 0.1·w + (0, .01, .02)."""
    return 0.3 + 0.1 * (len(WINDOWS[w][1]) - 1) + 0.1 * w + np.array([0.0, 0.01, 0.02])


@pytest.mark.parametrize("w", range(len(WINDOWS)))
def test_giorni_clear_sky_e_ultimo_valore_del_campione(area, w):
    sample = _sample(area, w)
    assert clear_sky_rows(sample["x_hist"]).tolist() == WINDOWS[w][1]
    np.testing.assert_allclose(last_clear_sky(sample["x_hist"]), _last_values(w), rtol=1e-6)


@pytest.mark.parametrize("w", range(len(WINDOWS)))
def test_giorni_ai_target_del_campione(area, scaler, w):
    for kwargs in ({}, {"scaler": scaler}):                       # grezzo e riempito
        days = days_to_targets(_sample(area, w, **kwargs))
        assert days.tolist() == EXPECTED_DAYS[w] and days.dtype == np.int64


def test_giorni_ai_target_del_batch_con_padding(area, scaler):
    for kwargs in ({}, {"scaler": scaler}):
        days = days_to_targets(_batch(area, **kwargs))
        assert days.tolist() == EXPECTED_DAYS and days.dtype == torch.int64


def test_giorni_uguali_alla_differenza_tra_le_date(area):
    arrays, _ = area
    for w in range(len(WINDOWS)):
        last_day = arrays["history_timestamps"][w][WINDOWS[w][1][-1]]
        from_dates = (arrays["target_timestamps"][w] - last_day).astype(int)
        assert from_dates.tolist() == EXPECTED_DAYS[w]


def test_ultimo_valore_nella_scala_dei_target(area, scaler):
    """Campione e Batch, grezzo e normalizzato: sempre la scala dei target normalizzati."""
    expected = np.stack([_last_values(w) for w in range(len(WINDOWS))])
    want = scaler.targets(expected)
    for kwargs in ({}, {"scaler": scaler}):
        got = last_observed_targets(_batch(area, **kwargs), scaler)
        np.testing.assert_allclose(got.numpy(), want, rtol=1e-5, atol=1e-6)
        for w in range(len(WINDOWS)):
            np.testing.assert_allclose(last_observed_targets(_sample(area, w, **kwargs), scaler), want[w],
                                       rtol=1e-5, atol=1e-6)


def test_residuo_ingenuo_sarebbe_sbagliato(area, scaler):
    """Gli indici della storia normalizzati NON sono nella scala dei target: è il motivo di last_observed_targets."""
    batch = _batch(area, scaler=scaler)
    good = last_observed_targets(batch, scaler)
    naive = scaler.features(np.stack([_sample(area, w)["x_hist"][WINDOWS[w][1][-1]]
                                      for w in range(len(WINDOWS))]))[:, INDICES]
    assert not np.allclose(good.numpy(), naive, atol=1e-3)


def test_errori_d_uso(area, scaler):
    filled_orig = _sample(area, 0, fill=fill_values_from_scaler({"mean": scaler.feature_mean.tolist()}))
    with pytest.raises(ValueError):                               # scala dei valori sconosciuta
        last_observed_targets(filled_orig, scaler)
    with pytest.raises(ValueError):
        last_observed_targets(collate_windows([filled_orig]), scaler)
    no_clear = _sample(area, 0)
    no_clear["x_hist"] = no_clear["x_hist"].copy()
    no_clear["x_hist"][:, INDICES] = np.nan
    with pytest.raises(ValueError):                               # nessun giorno clear-sky
        days_to_targets(no_clear)
    with pytest.raises(ValueError):                               # colonne sbagliate
        days_to_targets(dict(no_clear, x_hist=np.zeros((5, 4), np.float32)))
