"""Test su dati sintetici (senza DATA/) per le analisi e le feature extra."""

import json

import numpy as np
import pytest

from conftest import EOBS_MISSING_DAY
from src.exploration.extra_features import (collect_availability, eobs_history_features,
                                         koppen_classes, koppen_extra_features, koppen_one_hot,
                                         paired_comparison, with_climate)
from src.exploration.gap import paired_tile_bootstrap
from src.models.baselines import QuantileRegression
import src.models.baselines as baselines_mod
from src.data import EOBS, N_INDICES, N_STEPS, SPLIT_DIRS, UNKNOWN_CLIMATE, window_sample

QUANTILES = [0.1, 0.5, 0.9]


def _fake_sample(climate):
    return {"meta": {"climate": climate}}


def test_koppen_classes_e_one_hot_a_mano():
    """Ordine alfabetico con `unknown` sempre in fondo; one-hot calcolato a mano."""
    samples = [_fake_sample("Dfb"), _fake_sample("Csa"), _fake_sample("Dfb")]
    classes = koppen_classes(samples)
    assert classes == ["Csa", "Dfb", UNKNOWN_CLIMATE]

    np.testing.assert_array_equal(koppen_one_hot("Csa", classes), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(koppen_one_hot("Dfb", classes), [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(koppen_one_hot(UNKNOWN_CLIMATE, classes), [0.0, 0.0, 1.0])

    extra = koppen_extra_features(_fake_sample("Dfb"), classes)
    assert extra.shape == (N_STEPS, 3)
    np.testing.assert_array_equal(extra, np.tile([0.0, 1.0, 0.0], (N_STEPS, 1)))

    with pytest.raises(ValueError):
        koppen_one_hot("BSk", classes)
    with pytest.raises(ValueError):
        koppen_classes([])


def test_eobs_history_features_a_mano(area):
    """Media E-OBS sulla storia ignorando il giorno mancante; colonna tutta NaN resta NaN."""
    arrays, meta = area
    sample = window_sample(arrays, meta, 0, "id")
    # Nella finestra 0 il giorno EOBS_MISSING_DAY è NaN su EOBS
    valid_rows = [r for r in range(len(sample["x_hist"])) if r != EOBS_MISSING_DAY]
    expected_mean = sample["x_hist"][valid_rows, EOBS].astype(np.float64).mean(axis=0)

    got = eobs_history_features(sample)
    assert got.shape == (N_STEPS, EOBS.stop - EOBS.start)
    for step in range(N_STEPS):
        np.testing.assert_allclose(got[step], expected_mean, rtol=1e-6)

    # Colonna interamente NaN nella storia
    sample_nan = dict(sample)
    sample_nan["x_hist"] = sample["x_hist"].copy()
    sample_nan["x_hist"][:, EOBS.start] = np.nan
    got_nan = eobs_history_features(sample_nan)
    assert np.isnan(got_nan[:, 0]).all()
    np.testing.assert_allclose(got_nan[0, 1:], expected_mean[1:], rtol=1e-6)


def test_paired_tile_bootstrap_a_mano():
    """Caso a mano con 2 tile e NaN: media pesata sui target validi e intervallo bootstrap."""
    tiles = np.array(["T1", "T2"])
    # T1: 2 target validi, a=[0.1, 0.3] (somma 0.4), b=[0.2, 0.4] (somma 0.6) -> diff +0.1
    # T2: 1 target valido + 1 NaN, a=[0.4, NaN] (somma 0.4), b=[0.2, NaN] (somma 0.2) -> diff -0.2
    # Totale su 3 target: mean_a = 0.8/3, mean_b = 0.8/3, diff = 0.0
    a = np.array([[0.1, 0.3], [0.4, np.nan]], dtype=np.float64)
    b = np.array([[0.2, 0.4], [0.2, np.nan]], dtype=np.float64)
    res = paired_tile_bootstrap(tiles, a, b, np.random.default_rng(0), n_draws=200)

    assert res["n_tiles"] == 2
    assert res["mean_a"] == pytest.approx(0.8 / 3)
    assert res["mean_b"] == pytest.approx(0.8 / 3)
    assert res["diff"] == pytest.approx(0.0)
    assert res["per_tile_a"] == pytest.approx([0.2, 0.4])
    assert -0.2 - 1e-12 <= res["ci_diff"][0] <= res["ci_diff"][1] <= 0.1 + 1e-12

    # Errori su forme diverse o NaN non allineati
    with pytest.raises(ValueError):
        paired_tile_bootstrap(tiles, a, b[:1], np.random.default_rng(0))
    b_bad_nan = b.copy()
    b_bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        paired_tile_bootstrap(tiles, a, b_bad_nan, np.random.default_rng(0))


def test_paired_comparison_esclude_target_oltre_soglia_a_mano():
    """Il bootstrap appaiato usa gli stessi item di metrics() dei docenti.

    4 finestre, una per tile: T1 e T2 in val-zone, T3 e T4 in val-cubi. Target tutti 0, tranne
    finestra 0 (T1), step 1: target 2 su ogni indice, cioè |y| > 1, che metrics() esclude.
    Modello A: tutti i quantili a 0 (errore 0 ovunque). Modello B: tutti i quantili a 0.1 sulle
    finestre 0 e 2, a 0.3 sulle finestre 1 e 3.
    val-zone, item validi per indice: T1 2 (step 2 e 3, errore 0.1), T2 3 (errore 0.3).
      MAE B = (2 x 0.1 + 3 x 0.3) / 5 = 0.22   (col target 2 sarebbe (1.9 + 0.2 + 0.9) / 6 = 0.5)
      CRPS con quantili tutti a c e target 0: pinball (1 - q) x c -> 0.9c, 0.5c, 0.1c, pesi
      0.4, 0.8, 0.4 -> 0.36c + 0.4c + 0.04c = 0.8c; CRPS B = 0.8 x 0.22 = 0.176.
    val-cubi, 6 item validi: MAE B = (3 x 0.1 + 3 x 0.3) / 6 = 0.2; CRPS B = 0.16.
    A ha MAE e CRPS 0, quindi diff = B. Le estrazioni del bootstrap su 2 tile danno diff MAE
    0.1, 0.3 o la media pesata, quindi l'intervallo al 95% sta in [0.1, 0.3].
    """
    n = 4
    y = np.zeros((n, N_STEPS, N_INDICES), np.float32)
    y[0, 0, :] = 2.0
    y_mask = np.zeros_like(y, dtype=bool)
    pred_a = np.zeros((n, N_STEPS, N_INDICES, len(QUANTILES)), np.float32)
    level_b = np.array([0.1, 0.3, 0.1, 0.3], np.float32)[:, None, None, None]
    pred_b = np.broadcast_to(level_b, pred_a.shape).copy()
    areas = np.array(["T1", "T2", "T3", "T4"])
    parts = np.array(["val-zone", "val-zone", "val-cubi", "val-cubi"])

    out = paired_comparison(pred_a, pred_b, y, y_mask, np.array(QUANTILES), areas, parts,
                            np.random.default_rng(0))

    expected = {"val-zone": (0.22, 0.176), "val-cubi": (0.2, 0.16)}
    for part, (mae_b, crps_b) in expected.items():
        res = out[part]
        assert res["n_windows"] == 2 and res["n_tiles"] == 2
        np.testing.assert_allclose(res["mae_b"], [mae_b] * N_INDICES, atol=1e-6)   # metrics() dei docenti
        np.testing.assert_allclose(res["crps_b"], [crps_b] * N_INDICES, atol=1e-6)
        for k in range(N_INDICES):
            boot_mae, boot_crps = res["boot_mae"][k], res["boot_crps"][k]
            assert boot_mae["mean_a"] == pytest.approx(0.0)
            assert boot_mae["mean_b"] == pytest.approx(mae_b)       # stessi item di metrics()
            assert boot_mae["diff"] == pytest.approx(mae_b)
            assert boot_crps["diff"] == pytest.approx(crps_b)
            assert 0.1 - 1e-6 <= boot_mae["ci_diff"][0] <= boot_mae["ci_diff"][1] <= 0.3 + 1e-6   # float32


def test_quantile_regression_extra_features_e_with_climate(area):
    """Estensione extra_features di QuantileRegression e copia immutabile per ablation."""
    arrays, meta = area
    samples = [window_sample(arrays, meta, w, "id") for w in range(2)]
    samples[1] = with_climate(samples[1], "Csa")
    assert meta["metadata_records"][1]["climate"] == "Cfb"  # l'originale non è mutato

    classes = koppen_classes(samples)  # ["Cfb", "Csa", "unknown"]
    base = QuantileRegression(QUANTILES).fit(samples)
    ext = QuantileRegression(
        QUANTILES, extra_features=lambda s: koppen_extra_features(s, classes)
    ).fit(samples)

    assert base.weight.shape == (N_STEPS, N_INDICES, len(baselines_mod.QR_FEATURE_NAMES), len(QUANTILES))
    assert ext.weight.shape == (N_STEPS, N_INDICES, len(baselines_mod.QR_FEATURE_NAMES) + len(classes), len(QUANTILES))

    pred_unk = ext.predict(with_climate(samples[0], UNKNOWN_CLIMATE))
    assert pred_unk.shape == (N_STEPS, N_INDICES, len(QUANTILES))
    assert np.isfinite(pred_unk).all()
    assert (np.diff(pred_unk, axis=-1) >= 0).all()


def test_collect_availability_su_split_sintetici(tmp_path, monkeypatch):
    """Conteggi Köppen e verifica schema su una cartella sintetica con i 4 split."""
    monkeypatch.setattr("src.data.files.train_areas", lambda: frozenset({"A1"}))   # lista di train finta
    climates_by_split = {
        "train": ["Csa", "Csa", UNKNOWN_CLIMATE],
        "id": ["Cfb"],
        "ood-s": [UNKNOWN_CLIMATE, UNKNOWN_CLIMATE],
        "ood-t": ["Dfb"],
    }
    for split, clims in climates_by_split.items():
        sdir = tmp_path / SPLIT_DIRS[split]
        sdir.mkdir(parents=True)
        recs = [
            {"area": "A1", "csv": f"c_{i}.csv", "history_start": "2019-01-01",
             "history_end": "2019-01-10", "future_start": "2019-01-11",
             "future_end": "2019-01-25", "climate": c}
            for i, c in enumerate(clims)
        ]
        with open(sdir / "A1.json", "w", encoding="utf-8") as f:
            json.dump({"area": "A1", "metadata_records": recs}, f)
        np.savez(sdir / "A1.npz", history=np.zeros((len(clims), 1)), target=np.zeros((len(clims), 3, 3)))

    avail = collect_availability(tmp_path)
    assert dict(avail["split_counts"]["train"]) == {"Csa": 2, UNKNOWN_CLIMATE: 1}
    assert dict(avail["split_counts"]["ood-s"]) == {UNKNOWN_CLIMATE: 2}
    assert avail["json_keys"] == ["area", "metadata_records"]
    assert avail["record_keys"] == ["area", "csv", "history_start", "history_end",
                                    "future_start", "future_end", "climate"]
    assert avail["npz_keys"] == ["history", "target"]
