"""Test su dati sintetici (senza DATA/) per il controllo della regola 2."""

import numpy as np
import pytest

from src.evaluation.calibration import (HALF_B, excluded_decision, factor_for_coverage, factors_path, half_a_mask,
                                      load_adopted_factor, paired_crps, run_excluded_calibration,
                                      save_adopted_factors, scale_interval)
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.predictions import check_predictions, load_predictions

QUANTILES = np.array([0.1, 0.5, 0.9], dtype=np.float32)


def _interval_data():
    """10 finestre, mediana 0 e intervallo [-0.1, 0.1] ovunque.

    Target della finestra i (0-9) allo step s (0-2), uguale per i 3 indici:
    y = 0.01 x (i + 1) x (s + 1). Allo step 1 i target sono 0.01, 0.02, ..., 0.10, allo
    step 2 0.02, ..., 0.20 e allo step 3 0.03, ..., 0.30. Con il fattore f l'intervallo è
    [-0.1 f, 0.1 f] e copre i target fino a 0.1 f.
    """
    i = np.arange(1, 11)[:, None, None]
    s = np.arange(1, 4)[None, :, None]
    y = np.broadcast_to(0.01 * i * s, (10, 3, 3)).astype(np.float32)
    pred = np.broadcast_to(np.array([-0.1, 0.0, 0.1], np.float32), (10, 3, 3, 3)).copy()
    return {"pred": pred, "quantiles": QUANTILES, "y": y, "y_mask": np.zeros_like(y, bool)}


def test_scale_interval_a_mano():
    pred = np.zeros((1, 3, 3, 3), np.float32)
    pred[...] = [0.1, 0.2, 0.4]                     # mediana 0.2, distanze -0.1 e +0.2
    np.testing.assert_allclose(scale_interval(pred, QUANTILES, 2.0)[0, 0, 0], [0.0, 0.2, 0.6], atol=1e-6)
    np.testing.assert_allclose(scale_interval(pred, QUANTILES, 0.5)[0, 0, 0], [0.15, 0.2, 0.3], atol=1e-6)
    np.testing.assert_array_equal(scale_interval(pred, QUANTILES, 1.0), pred)
    # Un fattore per step (colonna) uguale per i 3 indici: lo step 3 si allarga di 3 volte.
    by_step = scale_interval(pred, QUANTILES, np.array([[1.0], [2.0], [3.0]]))
    np.testing.assert_allclose(by_step[0, 2, 1], [-0.1, 0.2, 0.8], atol=1e-6)
    assert by_step.dtype == np.float32


@pytest.mark.parametrize("factor", [0.0, -1.0, np.nan, np.ones(2)])
def test_scale_interval_rifiuta_fattori_sbagliati(factor):
    with pytest.raises(ValueError):
        scale_interval(np.zeros((1, 3, 3, 3), np.float32), QUANTILES, factor)


def test_fattore_per_step_a_mano():
    # Per l'80% servono 8 target su 10 per step: allo step s il limite è 0.08 x s,
    # quindi 0.1 f = 0.08 s, cioè f = 0.8, 1.6, 2.4, uguale per i 3 indici.
    factor = factor_for_coverage(_interval_data(), 0.8, by_step=True)
    assert factor.shape == (3, 3)
    np.testing.assert_allclose(factor, np.array([[0.8], [1.6], [2.4]]).repeat(3, axis=1), atol=1e-3)


def test_fattore_unico_a_mano():
    # Un fattore per tutti i 30 target di un indice; ne servono 24 (80%).
    # Limite 0.16 (f = 1.6): step 1 tutti 10, step 2 fino a 0.16 -> 8, step 3 fino a 0.15 -> 5: 23.
    # Limite 0.18 (f = 1.8): 10 + 9 + 6 = 25 >= 24. Nessun target tra 0.16 e 0.18: f = 1.8.
    factor = factor_for_coverage(_interval_data(), 0.8, by_step=False)
    assert factor.shape == (3,)
    np.testing.assert_allclose(factor, [1.8] * 3, atol=1e-3)


def test_fattore_irraggiungibile():
    data = _interval_data()
    data["pred"][...] = 0.0                         # intervallo nullo: nessun fattore lo allarga
    with pytest.raises(ValueError, match="non raggiungibile"):
        factor_for_coverage(data, 0.8)


# --- Calibrazione tarata sulle aree escluse -----------------------------------------------

def _full_file(pred, y, areas, parts):
    """File di previsioni completo e valido (tutte le chiavi del formato) da pred, y e aree."""
    n = len(pred)
    data = {
        "pred": np.asarray(pred, np.float32), "quantiles": QUANTILES,
        "y": np.asarray(y, np.float32), "y_mask": np.isnan(y),
        "area": np.asarray(areas), "idx": np.arange(n, dtype=np.int64), "part": np.asarray(parts),
        "target_dates": np.full((n, 3), np.datetime64("2019-06-01"), dtype="datetime64[D]"),
        "days_to_target": np.full((n, 3), 5, dtype=np.int16), "climate": np.full(n, "Cfb"),
        "naive": np.zeros((n, 3), np.float32),
    }
    check_predictions(data)
    return data


def _excluded_file(zero_targets_in_b=False):
    """4 aree escluse (E1-E4), ognuna con le 10 finestre di _interval_data.

    Metà A = E1, E3 (posizioni 0 e 2 in ordine alfabetico), metà B = E2, E4. Con
    zero_targets_in_b le finestre di B hanno tutti i target = 0 (la mediana): lì
    l'intervallo [-0.1, 0.1] li copre già tutti e allargarlo può solo peggiorare il CRPS.
    """
    base = _interval_data()
    areas = np.repeat(["E1", "E2", "E3", "E4"], 10)
    y = np.tile(base["y"], (4, 1, 1))
    if zero_targets_in_b:
        y[np.isin(areas, ["E2", "E4"])] = 0.0
    return _full_file(np.tile(base["pred"], (4, 1, 1, 1)), y, areas, ["escluse"] * 40)


def test_meta_a_a_pettine():
    # Aree distinte in ordine: A, B, C, D -> metà A = A, C (posizioni 0 e 2).
    mask = half_a_mask(np.array(["D", "A", "C", "B", "A"]))
    np.testing.assert_array_equal(mask, [False, True, True, False, True])
    with pytest.raises(ValueError, match="almeno 2"):
        half_a_mask(np.array(["A", "A"]))


def test_paired_crps_coincide_con_il_crps_ufficiale():
    """La differenza del bootstrap è CRPS(dopo) - CRPS(prima) di metrics() dei docenti."""
    data = _excluded_file()
    after = scale_interval(data["pred"], QUANTILES, 2.0)
    boots = paired_crps(data["pred"], after, data, np.random.default_rng(0))
    before_crps = evaluate_predictions(data["pred"], data["y"], data["y_mask"], None, QUANTILES)["CRPS"]
    after_crps = evaluate_predictions(after, data["y"], data["y_mask"], None, QUANTILES)["CRPS"]
    np.testing.assert_allclose([b["diff"] for b in boots], after_crps - before_crps, atol=1e-6)


def test_criterio_adotta_il_fattore_se_b_migliora():
    """A e B uguali: il fattore di A è quello calcolato a mano in test_fattore_per_step_a_mano
    (0.8, 1.6, 2.4 per step) e su B il CRPS migliora in tutte le tile, quindi si adotta."""
    decision = excluded_decision(_excluded_file(), seed=0)
    expected = np.array([[0.8], [1.6], [2.4]]).repeat(3, axis=1)
    np.testing.assert_allclose(decision["factor"], expected, atol=1e-3)
    assert decision["accepted"].all()
    np.testing.assert_allclose(decision["adopted"], decision["factor"])
    assert all(b["ci_diff"][1] < 0 for b in decision["boots"])
    assert set(decision["halves"][HALF_B]["area"]) == {"E2", "E4"}


def test_criterio_scarta_il_fattore_se_b_peggiora():
    """Target di B tutti sulla mediana: allargare l'intervallo peggiora il CRPS, quindi
    nessun indice passa e il fattore adottato resta 1 (nessuna calibrazione)."""
    decision = excluded_decision(_excluded_file(zero_targets_in_b=True), seed=0)
    assert not decision["accepted"].any()
    np.testing.assert_array_equal(decision["adopted"], np.ones((3, 3)))


def _write_model(predictions_dir, model, excluded):
    """Cartella di un modello con escluse, validation (val-zone + val-cubi), id, ood-s e ood-t."""
    base = _interval_data()
    out = predictions_dir / model
    out.mkdir(parents=True)
    np.savez_compressed(out / "escluse.npz", **excluded)
    pred, y = np.tile(base["pred"], (2, 1, 1, 1)), np.tile(base["y"], (2, 1, 1))
    parts = ["val-zone"] * 10 + ["val-cubi"] * 10
    np.savez_compressed(out / "validation.npz", **_full_file(pred, y, np.repeat(["V1", "V2"], 10), parts))
    for split in ("id", "ood-s", "ood-t"):
        np.savez_compressed(out / f"{split}.npz", **_full_file(base["pred"], base["y"], ["T1"] * 10, [split] * 10))


def test_comando_salva_le_previsioni_calibrate(tmp_path):
    """Se il criterio passa: report scritto e predictions/<modello>-calibrato/ con tutti gli
    insiemi, mediana invariata e intervallo allargato del fattore di A (step 3: 2.4 volte)."""
    _write_model(tmp_path / "pred", "m", _excluded_file())
    run_excluded_calibration(["m"], tmp_path / "pred", tmp_path / "results", seed=0)
    assert (tmp_path / "results" / "calibrazione" / "escluse.md").exists()
    saved = sorted(p.name for p in (tmp_path / "pred" / "m-calibrato").glob("*.npz"))
    assert saved == ["escluse.npz", "id.npz", "ood-s.npz", "ood-t.npz", "validation.npz"]
    calibrated = load_predictions(tmp_path / "pred" / "m-calibrato" / "id.npz")
    np.testing.assert_allclose(calibrated["pred"][0, 2, 0], [-0.24, 0.0, 0.24], atol=1e-3)
    # Il fattore adottato si rilegge dal JSON: 0.8 / 1.6 / 2.4 per step, uguale per i 3 indici,
    # e applicato all'id originale ridà esattamente le previsioni calibrate salvate.
    factor = load_adopted_factor(tmp_path / "results", "m")
    np.testing.assert_allclose(factor, np.repeat([[0.8], [1.6], [2.4]], 3, axis=1), atol=1e-3)
    original = load_predictions(tmp_path / "pred" / "m" / "id.npz")
    assert np.array_equal(scale_interval(original["pred"], original["quantiles"], factor), calibrated["pred"])


def test_fattori_adottati_si_rileggono_identici_e_con_errori_chiari(tmp_path):
    factor = np.array([[1.17271234567891, 1.0, 1.0], [1.2, 1.0, 1.0], [1.3, 1.0, 1.0]])
    save_adopted_factors({"m": factor}, tmp_path)
    assert np.array_equal(load_adopted_factor(tmp_path, "m"), factor)     # nessun arrotondamento
    with pytest.raises(KeyError, match="nessun fattore per 'altro'"):
        load_adopted_factor(tmp_path, "altro")
    with pytest.raises(FileNotFoundError, match="calibrazione-escluse"):
        load_adopted_factor(tmp_path / "vuota", "m")
    path = factors_path(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace('"NDVI"', '"EVI2"'), encoding="utf-8")
    with pytest.raises(ValueError, match="indici"):
        load_adopted_factor(tmp_path, "m")


def test_comando_non_salva_se_il_criterio_non_passa(tmp_path):
    _write_model(tmp_path / "pred", "m", _excluded_file(zero_targets_in_b=True))
    run_excluded_calibration(["m"], tmp_path / "pred", tmp_path / "results", seed=0)
    assert not (tmp_path / "pred" / "m-calibrato").exists()
    assert np.array_equal(load_adopted_factor(tmp_path / "results", "m"), np.ones((3, 3)))   # nessun indice adottato


def test_comando_senza_escluse_dice_cosa_lanciare(tmp_path):
    (tmp_path / "m").mkdir()
    with pytest.raises(FileNotFoundError, match="--splits escluse"):
        run_excluded_calibration(["m"], tmp_path, tmp_path / "results", seed=0)
