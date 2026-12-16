"""Test su dati sintetici (senza DATA/) per l'analisi degli errori."""

import numpy as np
import pytest

from src.reporting.errors import (align_to, day_groups, grouped_rows, month_groups, step_groups,
                                 subset_metrics)

QUANTILES = np.array([0.1, 0.5, 0.9], dtype=np.float32)


def _fake_predictions(medians, areas=("a", "b"), idx=(0, 1)):
    """2 finestre, target tutti 0 tranne uno mancante; previsione = mediana ± 0.1 su ogni indice.

    Persistenza `naive` = 0.1 per ogni finestra e indice: errore 0.1 su ogni target.

    medians: (2,) mediana della finestra, uguale per i 3 step e i 3 indici.
    Giorni ai target: finestra 0 -> 5, 15, 25; finestra 1 -> 8, 35, 40.
    Mesi dei target: finestra 0 tutti a luglio, finestra 1 tutti a gennaio.
    """
    y = np.zeros((2, 3, 3), np.float32)
    y[1, 2, :] = np.nan                                   # finestra 1, step 3: target mancante
    med = np.asarray(medians, np.float32)[:, None, None, None]
    pred = np.broadcast_to(med + np.array([-0.1, 0.0, 0.1], np.float32), (2, 3, 3, 3)).copy()
    return {
        "pred": pred, "quantiles": QUANTILES, "y": y, "y_mask": np.isnan(y),
        "naive": np.full((2, 3), 0.1, np.float32),
        "area": np.array(areas), "idx": np.array(idx, np.int64), "part": np.array(["val-zone", "val-cubi"]),
        "target_dates": np.array([["2019-07-01"] * 3, ["2020-01-10"] * 3], dtype="datetime64[D]"),
        "days_to_target": np.array([[5, 15, 25], [8, 35, 40]], np.int16),
        "climate": np.array(["Cfb", "Cfb"]),
    }


def test_gruppi_per_step_giorni_e_mese():
    data = _fake_predictions([0.0, 0.0])
    steps = dict(step_groups(data))
    assert steps["2"].tolist() == [[False, True, False], [False, True, False]]
    days = dict(day_groups(data))
    assert days["<=10"].tolist() == [[True, False, False], [True, False, False]]
    assert days[">30"].tolist() == [[False, False, False], [False, True, True]]
    months = dict(month_groups(data))
    assert list(months) == ["gen", "lug"]                 # solo i mesi presenti, in ordine
    assert months["gen"].tolist() == [[False] * 3, [True] * 3]


def test_metriche_di_un_gruppo_a_mano():
    # Mediane 0.2 e 0.05 con target 0: errore 0.2 sulla finestra 0, 0.05 sulla finestra 1.
    data = _fake_predictions([0.2, 0.05])
    select = dict(day_groups(data))["<=10"]               # step 1 di entrambe le finestre
    values, n = subset_metrics(data, data["pred"], select)
    assert n.tolist() == [2, 2, 2]
    np.testing.assert_allclose(values["MAE"], [0.125] * 3, atol=1e-6)     # (0.2 + 0.05) / 2
    # Intervallo [0.1, 0.3] non contiene 0, [-0.05, 0.15] sì: coverage 1/2.
    np.testing.assert_allclose(values["COVERAGE"], [0.5] * 3)
    # MASE = MAE / MAE della persistenza sugli stessi target = 0.125 / 0.1.
    np.testing.assert_allclose(values["MASE"], [1.25] * 3, atol=1e-5)
    # Pinball per quantile (0.1, 0.5, 0.9), target 0: finestra 0 -> 0.09, 0.1, 0.03;
    # finestra 1 -> 0.005, 0.025, 0.015. CRPS dei docenti = pinball pesate 0.4, 0.8, 0.4:
    # finestra 0 -> 0.036 + 0.08 + 0.012 = 0.128; finestra 1 -> 0.002 + 0.02 + 0.006 = 0.028.
    np.testing.assert_allclose(values["CRPS"], [(0.128 + 0.028) / 2] * 3, atol=1e-6)


def test_target_oltre_soglia_esclusi_dal_conteggio():
    # Finestra 0, step 1: target 2 (|target| > 1), escluso da metrics() dei docenti e dal conteggio.
    data = _fake_predictions([0.2, 0.05])
    data["y"][0, 0, :] = 2.0
    select = dict(day_groups(data))["<=10"]
    values, n = subset_metrics(data, data["pred"], select)
    assert n.tolist() == [1, 1, 1]
    np.testing.assert_allclose(values["MAE"], [0.05] * 3, atol=1e-6)    # resta solo la finestra 1
    np.testing.assert_allclose(values["MASE"], [0.5] * 3, atol=1e-5)    # 0.05 / 0.1


def test_target_mancanti_esclusi_e_quota():
    data = _fake_predictions([0.2, 0.05])
    rows = grouped_rows(data, data, "giorni")
    over_30 = [r for r in rows if r["insieme"] == "validation" and r["valore"] == ">30"][0]
    # Su 5 target validi per indice, >30 giorni ne ha 1 (il secondo, giorni 40, manca).
    assert over_30["target"] == 1 and over_30["quota"] == pytest.approx(0.2)
    assert over_30["MAE"] == pytest.approx(0.05) and over_30["diff MAE"] == 0.0
    empty = [r for r in rows if r["insieme"] == "val-zone" and r["valore"] == ">30"][0]
    assert empty["target"] == 0 and np.isnan(empty["MAE"])


def test_allineamento_delle_finestre():
    data = _fake_predictions([0.2, 0.05])
    swapped = _fake_predictions([0.05, 0.2], areas=("b", "a"), idx=(1, 0))
    swapped["y"], swapped["y_mask"] = data["y"][::-1].copy(), data["y_mask"][::-1].copy()
    aligned = align_to(data, swapped)
    np.testing.assert_array_equal(aligned["pred"], data["pred"])
    assert aligned["area"].tolist() == ["a", "b"]
    other = _fake_predictions([0.2, 0.05], idx=(0, 7))
    with pytest.raises(ValueError, match="stesse finestre"):
        align_to(data, other)
    other_naive = _fake_predictions([0.2, 0.05])
    other_naive["naive"][0, 0] = 0.3
    with pytest.raises(ValueError, match="persistenza"):
        align_to(data, other_naive)
