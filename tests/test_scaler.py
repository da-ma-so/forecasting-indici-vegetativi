"""Scaler (src/data/scaler.py): valori noti, andata e ritorno e forme rifiutate."""

import numpy as np
import pytest
import torch

from src.data import INDICES, N_FEATURES, N_FUT_FEATURES, N_HIST_INPUT
from src.data.scaler import forward, inverse


def test_valori_noti_della_trasformazione():
    """y = arcsinh((x - mean) / sqrt(var + eps)): la media va in 0, una deviazione standard in arcsinh(1)."""
    mean, var, eps = 2.0, 4.0, 0.0
    np.testing.assert_allclose(forward(np.array([2.0, 4.0]), mean, var, eps), [0.0, np.arcsinh(1.0)])
    np.testing.assert_allclose(inverse(np.array([0.0, np.arcsinh(1.0)]), mean, var, eps), [2.0, 4.0])


@pytest.mark.parametrize("n_cols", [N_FEATURES, N_FUT_FEATURES])
def test_andata_e_ritorno_feature(scaler, n_cols):
    x = np.random.default_rng(0).uniform(0, 3, size=(5, n_cols))
    np.testing.assert_allclose(scaler.features_inverse(scaler.features(x)), x, rtol=1e-10)
    xt = torch.from_numpy(x).float()
    back = scaler.features_inverse(scaler.features(xt))
    assert back.dtype == torch.float32
    np.testing.assert_allclose(back.numpy(), x, rtol=1e-5, atol=1e-5)


def test_andata_e_ritorno_target_e_previsioni(scaler):
    rng = np.random.default_rng(1)
    y = rng.uniform(-0.2, 1.0, size=(4, 3, 3))
    pred = rng.uniform(-0.2, 1.0, size=(4, 3, 3, 3))
    np.testing.assert_allclose(scaler.targets_inverse(scaler.targets(y)), y, rtol=1e-10)
    np.testing.assert_allclose(scaler.predictions_inverse(scaler.predictions(pred)), pred, rtol=1e-10)
    # le previsioni usano le statistiche dell'indice (penultimo asse) per ogni quantile
    np.testing.assert_allclose(scaler.predictions(pred)[..., 1], scaler.targets(pred[..., 1]), rtol=1e-12)


def test_indici_della_storia_con_le_statistiche_delle_feature(scaler):
    """history_indices_inverse usa mean/var delle colonne 18-20, non quelle dei target."""
    x = np.random.default_rng(2).uniform(0, 1, size=(4, N_FEATURES))
    norm = scaler.features(x)
    np.testing.assert_allclose(scaler.history_indices_inverse(norm[:, INDICES]), x[:, INDICES], rtol=1e-10)
    assert not np.allclose(scaler.targets_inverse(norm[:, INDICES]), x[:, INDICES])


@pytest.mark.parametrize("wrong", ["target a 4 assi", "previsione a 3 assi", "feature riempite",
                                   "indici con 4 colonne"])
def test_forme_rifiutate(scaler, wrong):
    calls = {
        "target a 4 assi": lambda: scaler.targets(np.zeros((2, 3, 3, 3))),
        "previsione a 3 assi": lambda: scaler.predictions_inverse(np.zeros((2, 3, 3))),
        "feature riempite": lambda: scaler.features(np.zeros((5, N_HIST_INPUT))),
        "indici con 4 colonne": lambda: scaler.history_indices_inverse(np.zeros((2, 4))),
    }
    with pytest.raises(ValueError):
        calls[wrong]()
