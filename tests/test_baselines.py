"""Feature e stima esatta della quantile regression (src/models/baselines.py) e parti della
validation (src/data/validation.py) su casi costruiti a mano."""

import json

import numpy as np
import pytest

from conftest import EXPECTED_DAYS, WINDOWS
from src.models.baselines import (DAYS_IN_YEAR, QR_FEATURE_NAMES, Persistence, day_of_year, fit_linear_quantiles,
                           solve_linear_quantile, window_features)
from src.data import (EOBS, FEATURE_NAMES, INDICES, N_CLEAR_SKY, N_INDICES, TRAIN, VAL_CUBI, VAL_ZONE, VALIDATION_FORMAT,
                      last_clear_sky, load_validation, validation_part, window_sample)

QUANTILES = [0.1, 0.5, 0.9]

N_PAST = N_CLEAR_SKY * N_INDICES          # 9 valori: i 3 passaggi della storia per i 3 indici
DAYS_COL = N_PAST                         # poi giorni al target, sin e cos del giorno dell'anno
SIN_COL, COS_COL = N_PAST + 1, N_PAST + 2
WEATHER_COLS = slice(N_PAST + 3, None)    # media del meteo E-OBS futuro fino al target


@pytest.mark.parametrize("w", range(len(WINDOWS)))
def test_window_features_su_una_finestra_nota(area, w):
    arrays, meta = area
    sample = window_sample(arrays, meta, w, "id")
    features = window_features(sample)
    _, clear_days, _, target_pos = WINDOWS[w]
    assert features.shape == (3, len(QR_FEATURE_NAMES))
    # i 3 passaggi della storia, dal più vecchio al più recente, uguali nei 3 step
    past = sample["x_hist"][clear_days][:, INDICES].ravel()
    np.testing.assert_allclose(features[:, :N_PAST], np.tile(past, (3, 1)), rtol=1e-6)
    # orizzonte: giorni dall'ultimo passaggio (days_to_targets)
    assert features[:, DAYS_COL].tolist() == EXPECTED_DAYS[w]
    for step, pos in enumerate(target_pos):
        angle = 2 * np.pi * day_of_year(sample["meta"]["target_dates"][step]) / DAYS_IN_YEAR
        assert features[step, SIN_COL] == pytest.approx(np.sin(angle))
        assert features[step, COS_COL] == pytest.approx(np.cos(angle))
        expected_weather = sample["x_fut"][:pos + 1, EOBS].astype(np.float64).mean(axis=0)
        np.testing.assert_allclose(features[step, WEATHER_COLS], expected_weather, rtol=1e-6)


def test_window_features_meteo_mancante_resta_nan(area):
    """Un giorno senza meteo si ignora; una variabile mancante in tutti i giorni resta NaN."""
    arrays, meta = area
    sample = window_sample(arrays, meta, 1, "id")
    sample["x_fut"] = sample["x_fut"].copy()
    sample["x_fut"][:, EOBS.start] = np.nan                       # humidity mancante sempre
    sample["x_fut"][0, EOBS.start + 1] = np.nan                   # solar_irradiance mancante il giorno 0
    features = window_features(sample)
    assert np.isnan(features[:, WEATHER_COLS.start]).all()
    pos = WINDOWS[1][3][2]
    expected = sample["x_fut"][1:pos + 1, EOBS.start + 1].astype(np.float64).mean()
    assert features[2, WEATHER_COLS.start + 1] == pytest.approx(expected)


def _persistence_sample(last, residual):
    """Campione minimo per la persistenza: storia di 2 giorni, l'ultimo clear-sky con
    indici `last`; target = last + residual uguale per tutti gli step e gli indici."""
    x_hist = np.full((2, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    x_hist[1, INDICES] = last
    y = np.full((3, N_INDICES), last + residual, dtype=np.float32)
    return {"x_hist": x_hist, "y": y, "y_mask": np.zeros((3, N_INDICES), dtype=bool)}


def test_persistenza_a_mano_e_da_array():
    """Residui -0.1, 0, +0.2 (ultimo valore 0.5). Quantili con interpolazione lineare:
    0.1 -> posizione 0.2 tra -0.1 e 0: -0.08; 0.9 -> posizione 1.8 tra 0 e 0.2: +0.16;
    la mediana ha offset 0 (persistenza pura). fit_arrays/predict_arrays danno lo
    stesso risultato di fit/predict."""
    samples = [_persistence_sample(0.5, r) for r in (-0.1, 0.0, 0.2)]
    model = Persistence(QUANTILES).fit(samples)
    np.testing.assert_allclose(model.offsets[..., 0], -0.08, atol=1e-6)
    np.testing.assert_allclose(model.offsets[..., 1], 0.0)
    np.testing.assert_allclose(model.offsets[..., 2], 0.16, atol=1e-6)
    pred = model.predict(samples[0])
    np.testing.assert_allclose(pred[..., 1], 0.5)
    last = np.stack([last_clear_sky(s["x_hist"]) for s in samples])
    from_arrays = Persistence(QUANTILES).fit_arrays(last, np.stack([s["y"] for s in samples]),
                                                    np.stack([s["y_mask"] for s in samples]))
    np.testing.assert_array_equal(from_arrays.offsets, model.offsets)
    np.testing.assert_array_equal(model.predict_arrays(last)[0], pred)


# Caso a mano per la quantile regression: due gruppi di 3 punti, x = 0 e x = 1.
# Il quantile q di ogni gruppo di 3 è il minimo (q = 0.1: 3 * 0.1 < 1), la mediana o il
# massimo (q = 0.9), quindi la retta esatta passa per i due quantili dei gruppi:
# q = 0.1: 0 -> 10 (intercetta 0, pendenza 10); q = 0.5: 1 -> 11; q = 0.9: 2 -> 12.
QR_X = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
QR_Y = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
QR_EXPECTED = {0.1: (0.0, 10.0), 0.5: (1.0, 10.0), 0.9: (2.0, 10.0)}
# Pinball a mano: residui per gruppo (0, 1, 2) con q = 0.1 -> 0.1 * (0, 1, 2), media 0.1;
# (-1, 0, 1) con q = 0.5 -> media 1/3; (-2, -1, 0) con q = 0.9 -> 0.1 * (2, 1, 0), media 0.1.
QR_EXPECTED_LOSS = (0.1 + 1 / 3 + 0.1) / 3


@pytest.mark.parametrize("q", QUANTILES)
def test_solve_linear_quantile_a_mano(q):
    intercept, coefficients = solve_linear_quantile(QR_X[:, None], QR_Y, q)
    assert (intercept, coefficients[0]) == pytest.approx(QR_EXPECTED[q], abs=1e-9)


@pytest.mark.parametrize("q, expected", [(0.1, 1.0), (0.5, 3.0), (0.9, 5.0)])
def test_solve_linear_quantile_senza_feature_e_il_quantile_empirico(q, expected):
    intercept, coefficients = solve_linear_quantile(np.empty((5, 0)), np.array([3.0, 1.0, 5.0, 2.0, 4.0]), q)
    assert coefficients.shape == (0,)
    assert intercept == pytest.approx(expected, abs=1e-9)


def test_solve_linear_quantile_senza_target_si_ferma():
    with pytest.raises(ValueError, match="nessun target valido"):
        solve_linear_quantile(np.empty((0, 2)), np.empty(0), 0.5)


def _qr_arrays():
    """Il caso a mano uguale in ogni (step, indice), più una finestra con target 1000
    mascherato: features (7, 3, 1), y e y_mask (7, 3, 3)."""
    x = np.append(QR_X, 0.0)
    y = np.append(QR_Y, 1000.0)
    features = np.repeat(x[:, None, None], 3, axis=1)
    y_all = np.repeat(np.repeat(y[:, None, None], 3, axis=1), N_INDICES, axis=2)
    y_mask = np.zeros(y_all.shape, dtype=bool)
    y_mask[-1] = True
    return features, y_all, y_mask


def test_fit_linear_quantiles_a_mano_e_target_mancanti_esclusi():
    weight, bias, loss = fit_linear_quantiles(*_qr_arrays(), QUANTILES)
    assert weight.shape == (3, N_INDICES, 1, len(QUANTILES)) and bias.shape == (3, N_INDICES, len(QUANTILES))
    for k, q in enumerate(QUANTILES):
        assert np.allclose(bias[..., k], QR_EXPECTED[q][0], atol=1e-9)
        assert np.allclose(weight[..., 0, k], QR_EXPECTED[q][1], atol=1e-9)
    assert loss == pytest.approx(QR_EXPECTED_LOSS, abs=1e-6)


def test_fit_linear_quantiles_non_dipende_dall_ordine_delle_righe():
    """Il motivo della stima esatta: cambiare l'ordine delle righe, come cambia
    l'ordine delle somme su un'altra macchina, non cambia i coefficienti."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(300, 3, 4))
    y = features.sum(axis=2, keepdims=True) * 0.1 + rng.standard_t(3, size=(300, 3, N_INDICES)) * 0.05
    y_mask = rng.random(y.shape) < 0.1
    order = rng.permutation(len(y))
    w1, b1, _ = fit_linear_quantiles(features, y, y_mask, QUANTILES)
    w2, b2, _ = fit_linear_quantiles(features[order], y[order], y_mask[order], QUANTILES)
    assert np.allclose(w1, w2, atol=1e-10) and np.allclose(b1, b2, atol=1e-10)


def test_fit_linear_quantiles_forme_sbagliate():
    features, y, y_mask = _qr_arrays()
    with pytest.raises(ValueError, match="forme incompatibili"):
        fit_linear_quantiles(features, y[:-1], y_mask[:-1], QUANTILES)


def test_day_of_year():
    assert day_of_year("2020-01-01") == 1
    assert day_of_year("2020-12-31") == 366                       # anno bisestile
    assert day_of_year("2019-12-31") == 365


@pytest.fixture
def valfile(tmp_path):
    """File della validation finto: una tile in val-zone, un minicubo in val-cubi."""
    path = tmp_path / "validation.json"
    path.write_text(json.dumps({"format": VALIDATION_FORMAT, "val_zone_tiles": ["T_ZONA"],
                                "val_cubi_minicubes": ["cubo_val.csv"]}), encoding="utf-8")
    return load_validation(path)


@pytest.mark.parametrize("area_name, csv, part", [
    ("T_ZONA", "cubo_qualsiasi.csv", VAL_ZONE),
    ("T_ZONA", "cubo_val.csv", VAL_ZONE),          # la tile intera vince sul minicubo
    ("T_ALTRA", "cubo_val.csv", VAL_CUBI),
    ("T_ALTRA", "cubo_train.csv", TRAIN),
])
def test_validation_part(valfile, area_name, csv, part):
    assert validation_part(area_name, csv, valfile) == part


def test_validation_file_con_formato_sbagliato(tmp_path):
    path = tmp_path / "validation.json"
    path.write_text(json.dumps({"format": VALIDATION_FORMAT + 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_validation(path)
    with pytest.raises(FileNotFoundError):
        load_validation(tmp_path / "non_esiste.json")
