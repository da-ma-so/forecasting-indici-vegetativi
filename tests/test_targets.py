"""masked_mean (src/data/targets.py): la media sui soli target validi
usata da loss e metriche. Casi calcolati a mano, prima nel comando `maschera`."""

import numpy as np
import pytest
import torch

from src.data import BATCH_AXIS, INDEX_AXIS, QUANTILE_AXIS, STEP_AXIS, masked_mean

# Valori 0..17 in (2 finestre, 3 step, 3 indici), mancanti in 3 posizioni scelte (0, 15, 14).
# Somma dei validi: 0+1+...+17 - 0 - 15 - 14 = 153 - 29 = 124, su 15 target validi.
MEAN_VALID = 124 / 15
# Per indice (NDVI = colonne 0, 3, 6, ...): NDVI 3+6+9+12 = 30 su 4 (0 e 15 mancano);
# GNDVI 1+4+7+10+13+16 = 51 su 6; EVI 2+5+8+11+17 = 43 su 5 (14 manca).
MEAN_PER_INDEX = [30 / 4, 51 / 6, 43 / 5]


@pytest.fixture
def hand_case():
    values = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
    y_mask = np.zeros((2, 3, 3), dtype=bool)
    y_mask[0, 0, 0] = y_mask[1, 2, 0] = y_mask[1, 1, 2] = True
    values[y_mask] = np.nan                       # come y - pred sui target NaN
    return values, y_mask


def test_media_totale_e_per_indice(hand_case):
    values, y_mask = hand_case
    assert masked_mean(values, y_mask) == pytest.approx(MEAN_VALID)
    np.testing.assert_allclose(masked_mean(values, y_mask, dim=(BATCH_AXIS, STEP_AXIS)), MEAN_PER_INDEX,
                               rtol=1e-6)


def test_asse_dei_quantili_regressione_84(hand_case):
    """Riducendo l'asse Q si conta ogni (target, quantile): la media dei quantili, non la
    somma. Prima della correzione il risultato era moltiplicato per Q."""
    np.testing.assert_allclose(masked_mean(np.ones((2, 3, 3, 3)), np.zeros((2, 3, 3), bool)), 1.0)
    assert masked_mean(torch.ones(2, 3, 3, 3), torch.zeros(2, 3, 3, dtype=torch.bool)).item() == 1.0
    values, y_mask = hand_case
    with_q = np.stack([values, values + 100], axis=-1)              # (2, 3, 3, 2)
    np.testing.assert_allclose(masked_mean(with_q, y_mask, dim=(0, 1, 2)), [MEAN_VALID, MEAN_VALID + 100],
                               rtol=1e-6)
    assert masked_mean(with_q, y_mask) == pytest.approx(MEAN_VALID + 50)
    np.testing.assert_allclose(masked_mean(with_q, y_mask, dim=(BATCH_AXIS, STEP_AXIS, QUANTILE_AXIS)),
                               np.add(MEAN_PER_INDEX, 50), rtol=1e-6)


def test_gruppi_senza_target_validi(hand_case):
    values, y_mask = hand_case
    all_missing = np.ones_like(y_mask)
    assert np.isnan(masked_mean(values, all_missing))                   # metrica non definita
    assert masked_mean(values, all_missing, empty=0.0) == 0.0           # come nella loss
    no_ndvi = y_mask | (np.arange(3) == 0)                              # NDVI mancante ovunque
    np.testing.assert_allclose(masked_mean(values, no_ndvi, dim=(BATCH_AXIS, STEP_AXIS)),
                               [np.nan, 51 / 6, 43 / 5], rtol=1e-6)


@pytest.mark.parametrize("dim", [None, (BATCH_AXIS, STEP_AXIS, QUANTILE_AXIS), (BATCH_AXIS,),
                                 (BATCH_AXIS, INDEX_AXIS)])
def test_torch_uguale_a_numpy(dim):
    rng = np.random.default_rng(0)
    values = rng.normal(size=(64, 3, 3, 3)).astype(np.float32)
    y_mask = rng.random((64, 3, 3)) < 0.3
    expected = masked_mean(values, y_mask, dim=dim)
    got = masked_mean(torch.from_numpy(values), torch.from_numpy(y_mask), dim=dim)
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("wrong", [
    "maschera non bool", "maschera senza 3x3", "values con forma diversa",
    "values con troppi assi", "torch con NumPy", "NaN non segnato",
])
def test_errori_d_uso(hand_case, wrong):
    values, y_mask = hand_case
    calls = {
        "maschera non bool": lambda: masked_mean(values, y_mask.astype(np.float32)),
        "maschera senza 3x3": lambda: masked_mean(values[:, :2], y_mask[:, :2]),
        "values con forma diversa": lambda: masked_mean(values[:1], y_mask),
        "values con troppi assi": lambda: masked_mean(values[..., None, None], y_mask),
        "torch con NumPy": lambda: masked_mean(torch.from_numpy(values), y_mask),
        "NaN non segnato": lambda: masked_mean(values, np.zeros_like(y_mask)),
    }
    with pytest.raises(ValueError):
        calls[wrong]()
