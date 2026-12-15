"""Metriche (src/evaluation/metrics.py): adattatore di metrics.py dei docenti, valori a mano.

Esempio di base: 2 finestre, y = 0.5 ovunque, mediana 0.4 nella finestra 0 (errore +0.1) e
0.8 nella finestra 1 (errore -0.3). Persistenza (naive) 0.9 nella finestra 0 e 0.1 nella 1:
errore 0.4 in entrambe. Per ogni indice ci sono 6 item (2 finestre x 3 step):
- MAE  = (3·0.1 + 3·0.3) / 6 = 0.2
- RMSE = sqrt((3·0.01 + 3·0.09) / 6) = sqrt(0.05)
- WMAPE = somma errori / somma |y| = 1.2 / 3.0 = 0.4
- MASE = MAE / MAE della persistenza sugli stessi item = 0.2 / 0.4 = 0.5
"""

import warnings

import numpy as np
import pytest

from src.evaluation.metrics import (ALL_METRICS, TARGET_THRESHOLD, crps_per_item, crps_weights, evaluate_data,
                         evaluate_predictions, excluded_targets, index_mean_rows, median_forecast, metrics_table, nominal_coverage, tail_rates, window_metric_rows,
                         write_table_csv, write_table_markdown)
from src.evaluation.official_metrics import metrics as official_metrics

QUANTILES = [0.1, 0.5, 0.9]


def _point_example():
    """Previsione puntuale (Q = 1) dell'esempio di base, target, maschera e persistenza."""
    y = np.full((2, 3, 3), 0.5)
    median = np.empty((2, 3, 3, 1))
    median[0], median[1] = 0.4, 0.8
    naive = np.array([[0.9] * 3, [0.1] * 3])
    return median, y, np.zeros((2, 3, 3), dtype=bool), naive


def test_metriche_sulla_mediana_a_mano():
    pred, y, y_mask, naive = _point_example()
    values = evaluate_predictions(pred, y, y_mask, naive, [0.5])
    assert values["MAE"] == pytest.approx([0.2] * 3)
    assert values["RMSE"] == pytest.approx([np.sqrt(0.05)] * 3)
    assert values["WMAPE"] == pytest.approx([0.4] * 3)
    assert values["MASE"] == pytest.approx([0.5] * 3)
    assert np.isnan(values["CRPS"]).all()          # previsione puntuale: niente metriche sui quantili


def test_persistenza_ha_mase_uno():
    """La previsione uguale a naive ha MASE = 1 per costruzione."""
    _, y, y_mask, naive = _point_example()
    pred = np.broadcast_to(naive[:, None, :, None], (2, 3, 3, 1))
    assert evaluate_predictions(pred, y, y_mask, naive, [0.5])["MASE"] == pytest.approx([1.0] * 3)


def test_per_step_e_indice():
    """Errore 0.1 / 0.2 / 0.3 nei 3 step, persistenza con errore 0.4 ovunque: MASE per step
    = 0.25 / 0.5 / 0.75 (divisore sugli item dello step)."""
    y = np.zeros((2, 3, 3))
    pred = np.broadcast_to(np.array([0.1, 0.2, 0.3])[None, :, None, None], (2, 3, 3, 1))
    values = evaluate_predictions(pred, y, np.zeros((2, 3, 3), bool), np.full((2, 3), 0.4), [0.5], by_step=True)
    assert values["MAE"].shape == (3, 3)                              # [step, indice]
    assert values["MAE"][:, 0] == pytest.approx([0.1, 0.2, 0.3])
    assert values["MASE"][:, 2] == pytest.approx([0.25, 0.5, 0.75])


def test_target_mancanti_esclusi():
    """Nella finestra 1 (errore -0.3) mancano tutti i target dell'NDVI: per l'NDVI resta
    solo l'errore +0.1 della finestra 0; GNDVI ed EVI non cambiano."""
    pred, y, y_mask, naive = _point_example()
    y_mask[1, :, 0] = True
    y[y_mask] = np.nan
    values = evaluate_predictions(pred, y, y_mask, naive, [0.5])
    assert values["MAE"] == pytest.approx([0.1, 0.2, 0.2])
    assert values["RMSE"] == pytest.approx([0.1, np.sqrt(0.05), np.sqrt(0.05)])


def test_maschera_applicata_anche_a_target_presenti():
    """y_mask esclude un target anche se il suo valore c'è (es. una fascia di giorni in gap.py)."""
    pred, y, y_mask, naive = _point_example()
    y_mask[1, :, 0] = True                    # y resta 0.5: lo esclude solo la maschera
    assert evaluate_predictions(pred, y, y_mask, naive, [0.5])["MAE"][0] == pytest.approx(0.1)


def test_target_oltre_1_esclusi():
    """metrics.py dei docenti esclude gli item con |y| > 1: y = 1.5 nella finestra 1 dell'NDVI."""
    pred, y, y_mask, naive = _point_example()
    y[1, :, 0] = 1.5
    assert evaluate_predictions(pred, y, y_mask, naive, [0.5])["MAE"] == pytest.approx([0.1, 0.2, 0.2])


def test_indice_senza_target_validi_da_nan_senza_avvisi():
    pred, y, y_mask, naive = _point_example()
    y_mask[:, :, 2] = True
    y[y_mask] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # nessun RuntimeWarning
        values = evaluate_predictions(pred, y, y_mask, naive, [0.5])
    for name in ("MAE", "RMSE", "WMAPE", "MASE"):
        assert np.isfinite(values[name][:2]).all() and np.isnan(values[name][2]), name


def test_senza_persistenza_la_mase_e_nan():
    pred, y, y_mask, _ = _point_example()
    values = evaluate_predictions(pred, y, y_mask, None, [0.5])
    assert np.isnan(values["MASE"]).all() and values["MAE"] == pytest.approx([0.2] * 3)


def test_median_forecast_trova_lo_0_5():
    pred = np.stack([np.full((2, 3, 3), v) for v in (1.0, 2.0, 3.0)], axis=-1)   # (2, 3, 3, 3)
    assert (median_forecast(pred, QUANTILES) == 2.0).all()
    assert (median_forecast(pred[..., 1:], [0.5, 0.9]) == 2.0).all()     # 0.5 non in mezzo
    with pytest.raises(ValueError):
        median_forecast(pred[..., [1, 0, 2]], [0.5, 0.1, 0.9])  # livelli non crescenti
    with pytest.raises(ValueError):
        median_forecast(pred, [0.1, 0.4, 0.9])          # manca la mediana
    with pytest.raises(ValueError):
        median_forecast(pred[0], QUANTILES)             # forma sbagliata


def test_errori_di_uso():
    pred, y, y_mask, naive = _point_example()
    with pytest.raises(ValueError):
        evaluate_predictions(pred[:, :2], y, y_mask, naive, [0.5])          # forme diverse
    with pytest.raises(ValueError):
        evaluate_predictions(pred, y, y_mask, naive[:, :2], [0.5])          # una persistenza per indice
    with pytest.raises(ValueError):
        evaluate_predictions(pred, y, y_mask.tolist(), naive, [0.5])        # maschera non NumPy
    y[0, 0, 0] = np.nan                                                     # NaN non segnato in y_mask
    with pytest.raises(ValueError):
        evaluate_predictions(pred, y, y_mask, naive, [0.5])


# --- Metriche sui quantili ------------------------------------------------------------
# Esempio di base (lo stesso di tests/test_losses.py): y = 1 ovunque, previsioni
# 0.9 / 1.0 / 1.3 per i quantili 0.1 / 0.5 / 0.9. Errore y - pred = 0.1, 0, -0.3:
# pinball q=0.1 -> 0.01, q=0.5 -> 0, q=0.9 -> max(-0.27, 0.03) = 0.03.
# Pinball media 0.04 / 3. CRPS dei docenti = 2 x trapezi sui livelli 0.1, 0.5, 0.9:
# 2 x [0.4 x (0.01 + 0) / 2 + 0.4 x (0 + 0.03) / 2] = 0.016 (con 2 x pinball media sarebbe 0.08 / 3).
# y = 1 sta tra 0.9 e 1.3 -> coverage 1; ampiezza 0.4; nessun incrocio.

def _quantile_example(n=1):
    pred = np.broadcast_to(np.array([0.9, 1.0, 1.3]), (n, 3, 3, 3)).copy()
    return pred, np.ones((n, 3, 3)), np.zeros((n, 3, 3), dtype=bool), np.ones((n, 3))


def test_pinball_crps_coverage_a_mano():
    pred, y, y_mask, naive = _quantile_example()
    values = evaluate_predictions(pred, y, y_mask, naive, QUANTILES)
    assert values["PINBALL"] == pytest.approx([0.04 / 3] * 3)
    assert values["CRPS"] == pytest.approx([0.016] * 3)
    assert values["COVERAGE"] == pytest.approx([1.0] * 3)
    assert values["INTERVAL_WIDTH"] == pytest.approx([0.4] * 3)
    assert values["CROSSING_RATE"] == pytest.approx([0.0] * 3)
    assert nominal_coverage(QUANTILES) == pytest.approx(0.8)


def test_pesi_del_crps_e_crps_per_item():
    """Pesi 0.4 / 0.8 / 0.4 per 0.1 / 0.5 / 0.9; il CRPS di ogni item vale 0.016 come sopra."""
    assert crps_weights(QUANTILES) == pytest.approx([0.4, 0.8, 0.4])
    pred, y, _, _ = _quantile_example(n=2)
    assert crps_per_item(pred, y, QUANTILES) == pytest.approx(np.full((2, 3, 3), 0.016))


def test_coverage_bordi_e_fuori():
    """Intervallo [0.9, 1.3]: y = 0.9 (sul bordo, dentro), 1.3 (fuori perché > 1, escluso),
    0.5 (sotto, fuori), 0.95 (dentro) -> 2 dentro su 3 item validi per step."""
    pred, _, y_mask, naive = _quantile_example(n=4)
    y = np.empty((4, 3, 3))
    for k, value in enumerate([0.9, 1.3, 0.5, 0.95]):
        y[k] = value
    assert evaluate_predictions(pred, y, y_mask, naive, QUANTILES)["COVERAGE"] == pytest.approx([2 / 3] * 3)


def test_code_sotto_e_sopra_a_mano():
    """Intervallo [0.9, 1.3] per ogni item. 5 finestre, stesso target su step e indici:
    0.5 (sotto q0.1), 0.9 (sul bordo: dentro, come nella coverage dei docenti), 1.0 (dentro),
    0.95 (dentro), 1.3 (sul bordo ma |target| > 1: escluso come in metrics()).
    Item validi per indice: 4 finestre x 3 step = 12; sotto = 3/12 = 0.25, sopra = 0.
    La finestra 2 (target 1.0) si maschera allo step 1 per l'NDVI: NDVI ha 11 item, 3 sotto."""
    pred = np.broadcast_to(np.array([0.9, 1.0, 1.3]), (5, 3, 3, 3)).copy()
    y = np.empty((5, 3, 3))
    for k, value in enumerate([0.5, 0.9, 1.0, 0.95, 1.3]):
        y[k] = value
    y_mask = np.zeros((5, 3, 3), dtype=bool)
    y_mask[2, 0, 0] = True
    y[y_mask] = np.nan
    below, above = tail_rates(pred, y, y_mask, QUANTILES)
    np.testing.assert_allclose(below, [3 / 11, 3 / 12, 3 / 12])
    np.testing.assert_allclose(above, [0, 0, 0])
    coverage = evaluate_predictions(pred, y, y_mask, None, QUANTILES)["COVERAGE"]
    np.testing.assert_allclose(coverage, 1 - below - above)    # le tre quote si sommano a 1


def test_code_sopra_e_indice_vuoto():
    """Target 0.8 sopra l'intervallo [0.1, 0.3]: sopra = 1, sotto = 0; un indice tutto
    mancante dà NaN (nessun item valido) invece di dividere per zero."""
    pred = np.broadcast_to(np.array([0.1, 0.2, 0.3]), (2, 3, 3, 3)).copy()
    y = np.full((2, 3, 3), 0.8)
    y_mask = np.zeros((2, 3, 3), dtype=bool)
    y_mask[:, :, 2] = True
    y[y_mask] = np.nan
    below, above = tail_rates(pred, y, y_mask, QUANTILES)
    np.testing.assert_allclose(below[:2], [0, 0])
    np.testing.assert_allclose(above[:2], [1, 1])
    assert np.isnan(below[2]) and np.isnan(above[2])


# --- Tutte le metriche con target mancanti sparsi --------------------------
# 2 finestre, y = 1 ovunque, persistenza 1.2 (errore 0.2 ovunque). Quantili previsti:
# - finestra 0: 0.9 / 1.0 / 1.3 -> errore della mediana 0, y dentro, ampiezza 0.4;
#   pinball 0.01 / 0 / 0.03, CRPS 0.016;
# - finestra 1: 0.5 / 0.6 / 0.7 -> errore della mediana 0.4, y fuori, ampiezza 0.2;
#   pinball q·err = 0.05 / 0.2 / 0.27 (somma 0.52), CRPS 0.4·0.05 + 0.8·0.2 + 0.4·0.27 = 0.288.
# Mancano 3 target dell'NDVI: finestra 1 step 1 e 2, finestra 0 step 3.
# NDVI valido: finestra 0 step 1-2 e finestra 1 step 3 (3 item); GNDVI ed EVI tutti (6).
#   NDVI : MAE = 0.4/3, RMSE = sqrt(0.16/3), WMAPE = 0.4/3, MASE = (0.4/3)/0.2 = 2/3,
#          pinball = (2·0.04 + 0.52)/9 = 0.6/9, CRPS = (2·0.016 + 0.288)/3 = 0.32/3,
#          coverage = 2/3, ampiezza = (2·0.4 + 0.2)/3 = 1/3;
#   GNDVI, EVI: MAE = 0.2, RMSE = sqrt(0.08), WMAPE = 0.2, MASE = 1,
#          pinball = 1.68/18, CRPS = (0.016 + 0.288)/2 = 0.152, coverage = 0.5, ampiezza 0.3.

def _sparse_nan_example():
    pred = np.empty((2, 3, 3, 3))
    pred[0], pred[1] = [0.9, 1.0, 1.3], [0.5, 0.6, 0.7]
    y = np.ones((2, 3, 3))
    y_mask = np.zeros((2, 3, 3), dtype=bool)
    y_mask[1, 0, 0] = y_mask[1, 1, 0] = y_mask[0, 2, 0] = True     # [finestra, step, indice]
    y[y_mask] = np.nan
    return pred, y, y_mask, np.full((2, 3), 1.2)


def test_tutte_le_metriche_con_mancanti_sparsi():
    values = evaluate_predictions(*_sparse_nan_example(), QUANTILES)
    assert list(values) == list(ALL_METRICS)
    expected = {
        "MAE": [0.4 / 3, 0.2, 0.2],
        "RMSE": [np.sqrt(0.16 / 3), np.sqrt(0.08), np.sqrt(0.08)],
        "WMAPE": [0.4 / 3, 0.2, 0.2],
        "MASE": [2 / 3, 1.0, 1.0],
        "PINBALL": [0.6 / 9, 1.68 / 18, 1.68 / 18],
        "CRPS": [0.32 / 3, 0.152, 0.152],
        "COVERAGE": [2 / 3, 0.5, 0.5],
        "INTERVAL_WIDTH": [1 / 3, 0.3, 0.3],
        "CROSSING_RATE": [0.0, 0.0, 0.0],
    }
    for metric, value in expected.items():
        assert values[metric] == pytest.approx(value), metric


def test_crps_per_item_media_uguale_al_crps_dei_docenti():
    pred, y, y_mask, naive = _sparse_nan_example()
    per_item = crps_per_item(pred, y, QUANTILES)
    assert np.isnan(per_item[y_mask]).all()
    means = [np.nanmean(per_item[..., k]) for k in range(3)]
    assert means == pytest.approx(evaluate_predictions(pred, y, y_mask, naive, QUANTILES)["CRPS"])


def test_adattatore_uguale_a_metrics_dei_docenti_chiamato_a_mano():
    """Su dati sintetici l'adattatore dà ESATTAMENTE i numeri di metrics()
    chiamato a mano come nel docstring dello script dei docenti, per ogni indice."""
    rng = np.random.default_rng(0)
    pred = np.sort(rng.uniform(0, 0.9, size=(50, 3, 3, 3)), axis=-1)
    y = rng.uniform(0, 1.1, size=(50, 3, 3))                 # alcuni target > 1, esclusi
    y_mask = rng.random((50, 3, 3)) < 0.2
    y[y_mask] = np.nan
    naive = rng.uniform(0, 0.9, size=(50, 3))
    values = evaluate_predictions(pred, y, y_mask, naive, QUANTILES)
    official_keys = {"MAE": "mae", "RMSE": "rmse", "WMAPE": "wmape", "MASE": "mase", "PINBALL": "pinball_loss",
                     "CRPS": "crps", "COVERAGE": "coverage", "INTERVAL_WIDTH": "interval_width",
                     "CROSSING_RATE": "crossing_rate"}
    for k in range(3):
        by_hand = official_metrics(pred[:, :, k, :], y[:, :, k], naive[:, k], quantiles=QUANTILES)
        for name, key in official_keys.items():
            assert values[name][k] == by_hand[key], (name, k)


# --- Dal file delle previsioni alle tabelle ----------------------------

def _save_prediction_file(path):
    """File delle previsioni dell'esempio sparso, con metadati minimi ma validi."""
    pred, y, y_mask, naive = _sparse_nan_example()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, pred=pred.astype(np.float32), y=y.astype(np.float32), y_mask=y_mask,
             quantiles=np.array(QUANTILES, dtype=np.float32), area=np.array(["A", "B"]), idx=np.array([0, 1]),
             part=np.array(["val-zone", "val-cubi"]),
             target_dates=np.full((2, 3), "2020-04-01", dtype="datetime64[D]"),
             days_to_target=np.full((2, 3), 5, dtype=np.int16), climate=np.array(["Cfb", "Cfb"]),
             naive=naive.astype(np.float32))


def test_tabella_da_file_delle_previsioni(tmp_path):
    """Un modello finto, un insieme: 3 righe (una per indice) nei file Markdown e CSV."""
    _save_prediction_file(tmp_path / "finto" / "id.npz")
    rows = metrics_table(tmp_path, ["finto"], ["id"])
    assert [(r["modello"], r["insieme"], r["indice"], r["finestre"]) for r in rows] == \
        [("finto", "id", "NDVI", 2), ("finto", "id", "GNDVI", 2), ("finto", "id", "EVI", 2)]
    assert rows[0]["MAE"] == pytest.approx(0.4 / 3, abs=1e-6)
    assert rows[1]["MASE"] == pytest.approx(1.0, abs=1e-6)
    write_table_csv(rows, tmp_path / "t.csv")
    lines = (tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "modello,insieme,indice,finestre," + ",".join(ALL_METRICS)
    assert lines[1].startswith("finto,id,NDVI,2,0.1333,")
    write_table_markdown(rows, tmp_path / "t.md", "Prova")
    text = (tmp_path / "t.md").read_text(encoding="utf-8")
    assert "## id (2 finestre)" in text and "| finto | NDVI | 0.1333 |" in text and "66.7%" in text
    with pytest.raises(FileNotFoundError):
        metrics_table(tmp_path, ["manca"], ["id"])


def _rows_for_mean(model, set_name, mae):
    """Righe finte di metrics_table: un modello, un insieme, MAE dato per NDVI, GNDVI, EVI; le altre metriche 0."""
    return [{"modello": model, "insieme": set_name, "indice": name, "finestre": 10,
             **{m: 0.0 for m in ALL_METRICS}, "MAE": v} for name, v in zip(["NDVI", "GNDVI", "EVI"], mae)]


def test_media_dei_3_indici_a_mano():
    rows = _rows_for_mean("a", "id", [0.3, 0.6, 0.9]) + _rows_for_mean("b", "id", [0.1, 0.1, 0.4])
    means = index_mean_rows(rows)
    # a: (0.3 + 0.6 + 0.9) / 3 = 0.6; b: (0.1 + 0.1 + 0.4) / 3 = 0.2
    assert [(r["modello"], r["indice"], r["finestre"]) for r in means] == [("a", "media", 10), ("b", "media", 10)]
    assert means[0]["MAE"] == pytest.approx(0.6) and means[1]["MAE"] == pytest.approx(0.2)
    assert means[0]["CRPS"] == 0.0
    with pytest.raises(ValueError, match="servono una riga"):
        index_mean_rows(rows[:2])                       # manca l'EVI: la media non sarebbe confrontabile


def test_righe_per_parte_e_per_step(tmp_path):
    """val-cubi = solo la finestra 1: per il GNDVI errore della mediana 0.4 su 3 item, MASE 2."""
    from src.evaluation.predictions import load_predictions
    _save_prediction_file(tmp_path / "f.npz")
    data = load_predictions(tmp_path / "f.npz")
    rows = window_metric_rows(data, "finto", "val-cubi")
    assert rows[1]["finestre"] == 1 and rows[1]["MAE"] == pytest.approx(0.4, abs=1e-6)
    assert rows[1]["MASE"] == pytest.approx(2.0, abs=1e-5)
    assert evaluate_data(data, by_step=True)["MAE"].shape == (3, 3)


def test_controllo_mase_della_persistenza():
    """`tabella` e `metriche` si fermano se la persistenza non ha MASE = 1."""
    from src.reporting.metric_tables import check_persistence_mase
    check_persistence_mase([1.0, 1.0, 1.0], "id")
    with pytest.raises(AssertionError, match="attesa 1"):
        check_persistence_mase([1.0, 0.98, 1.0], "id")


def test_crps_con_quantili_uguali_vale_0_8_mae():
    """docs/metriche.md: con i tre quantili uguali alla mediana il CRPS dei docenti è 0.8 x MAE
    (pesi 0.4, 0.8, 0.4 sulle pinball 0.1·e, 0.5·e, 0.9·e), non il MAE come il vecchio CRPS."""
    pred, y, y_mask, naive = _point_example()                  # MAE = 0.2 per indice
    pred3 = np.repeat(pred, 3, axis=-1)
    values = evaluate_predictions(pred3, y, y_mask, naive, QUANTILES)
    assert values["CRPS"] == pytest.approx(0.8 * values["MAE"])


def test_excluded_targets_a_mano():
    """Item esclusi come in metrics() dei docenti: mancanti oppure |y| > 1 (soglia letta dalla firma)."""
    assert TARGET_THRESHOLD == 1.0
    y = np.array([0.5, 1.0, -1.0, 1.2, -3.0, np.nan], np.float32).reshape(1, 2, 3)
    y_mask = np.isnan(y)
    # 1.0 e -1.0 sono sulla soglia e contano (metrics() esclude solo |y| > soglia).
    assert excluded_targets(y, y_mask).ravel().tolist() == [False, False, False, True, True, True]
    with pytest.raises(ValueError):
        excluded_targets(y, y_mask[:, :1])
