"""Riempimento del meteo mancante con la media del mese (src/data/weather_fill.py).

Casi calcolati a mano, con le 2 finestre finte di conftest.py: la storia della finestra 0
va dal 1 al 10 marzo 2020 e il meteo E-OBS manca il 4 marzo (EOBS_MISSING_DAY = 3).
"""

import numpy as np
import pytest

from conftest import EOBS_MISSING_DAY
from src.data import (EOBS, FEATURE_NAMES, N_FEATURES, N_MONTHS, fill_table_for, input_position,
                      monthly_fill_table, monthly_weather_means, weather_fill_option, window_months,
                      window_sample)

HUMIDITY = FEATURE_NAMES.index("humidity")   # una colonna E-OBS
N_EOBS = EOBS.stop - EOBS.start


def _dates(start, n):
    return np.datetime64(start) + np.arange(n)


def test_mesi_della_storia_e_del_futuro_anche_in_anno_bisestile():
    """Futuro dal 1 marzo 2020: i 2 giorni di storia sono 28 e 29 febbraio (mese 1)."""
    hist, fut = window_months(_dates("2020-03-01", 3), hist_len=2)
    assert hist.tolist() == [1, 1] and fut.tolist() == [2, 2, 2]


def test_mesi_a_cavallo_di_capodanno():
    """Futuro dal 1 gennaio 2021: il giorno di storia è il 31 dicembre 2020 (mese 11)."""
    hist, fut = window_months(_dates("2021-01-01", 2), hist_len=1)
    assert hist.tolist() == [11] and fut.tolist() == [0, 0]


def test_date_del_futuro_non_consecutive_si_fermano():
    dates = np.array(["2020-03-01", "2020-03-03"], dtype="datetime64[D]")
    with pytest.raises(ValueError, match="consecutivi"):
        window_months(dates, hist_len=1)


def _days_all_months(value_of_month):
    """Un giorno per mese, con tutte le E-OBS uguali a value_of_month(mese)."""
    x = np.zeros((N_MONTHS, N_FEATURES))
    for m in range(N_MONTHS):
        x[m, EOBS] = value_of_month(m)
    return x, np.arange(N_MONTHS)


def test_media_per_mese_calcolata_a_mano():
    """Gennaio: valori 1 (primo gruppo) e 3 (secondo), più un NaN ignorato -> (1 + 3) / 2 = 2.
    Gli altri mesi hanno solo il valore del primo gruppo: mese + 1."""
    extra = np.zeros((2, N_FEATURES))
    extra[0, EOBS] = 3.0
    extra[1, EOBS] = np.nan
    means, counts = monthly_weather_means([_days_all_months(lambda m: m + 1), (extra, np.array([0, 0]))])
    expected = np.arange(1, N_MONTHS + 1, dtype=float)
    expected[0] = 2.0
    assert means.shape == (N_MONTHS, N_EOBS)
    np.testing.assert_allclose(means[:, 0], expected)
    assert counts[0, 0] == 2 and counts[1, 0] == 1


def test_mese_senza_valori_si_ferma():
    x, months = _days_all_months(lambda m: 1.0)
    x[5, EOBS] = np.nan    # giugno senza nessun valore
    with pytest.raises(ValueError, match="mese 6"):
        monthly_weather_means([(x, months)])


def test_tabella_normalizzata(scaler):
    """Colonne non E-OBS = 0 (media unica normalizzata). Humidity: media 1,05, var 0,25:
    il valore 1,55 diventa arcsinh((1,55 - 1,05) / sqrt(0,25 + 1e-5)) = arcsinh(0,99999) = 0,88137."""
    means = np.full((N_MONTHS, N_EOBS), 1.05)
    means[:, HUMIDITY - EOBS.start] = 1.55
    assert scaler.feature_mean[HUMIDITY] == pytest.approx(1.05)
    table = monthly_fill_table(means, scaler)
    assert table.shape == (N_MONTHS, N_FEATURES)
    others = [j for j in range(N_FEATURES) if not EOBS.start <= j < EOBS.stop]
    assert not table[:, others].any()
    np.testing.assert_allclose(table[:, HUMIDITY], 0.88137, atol=1e-4)


def test_window_sample_riempie_con_la_riga_del_mese(area, scaler):
    """Il giorno mancante (4 marzo) prende il valore di marzo della tabella; il resto non cambia."""
    arrays, meta = area
    table = np.zeros((N_MONTHS, N_FEATURES), dtype=np.float32)
    table[:, EOBS] = np.arange(N_MONTHS, dtype=np.float32)[:, None] + 1   # marzo (mese 2) -> 3
    by_month = window_sample(arrays, meta, 0, "id", scaler=scaler, fill_table=table)
    default = window_sample(arrays, meta, 0, "id", scaler=scaler)
    col = input_position(HUMIDITY)
    assert by_month["x_hist"][EOBS_MISSING_DAY, col] == 3.0
    assert default["x_hist"][EOBS_MISSING_DAY, col] == 0.0
    changed = by_month["x_hist"] != default["x_hist"]
    assert changed[EOBS_MISSING_DAY].sum() == N_EOBS and changed.sum() == N_EOBS   # le 7 E-OBS del 4 marzo
    np.testing.assert_array_equal(by_month["x_fut"], default["x_fut"])   # nel futuro non manca niente


def test_tabella_a_zero_uguale_al_default(area, scaler):
    """Una tabella tutta a 0 riempie come la media unica: stesso campione bit per bit."""
    arrays, meta = area
    zeros = np.zeros((N_MONTHS, N_FEATURES), dtype=np.float32)
    for i in range(2):
        a = window_sample(arrays, meta, i, "id", scaler=scaler, fill_table=zeros)
        b = window_sample(arrays, meta, i, "id", scaler=scaler)
        np.testing.assert_array_equal(a["x_hist"], b["x_hist"])
        np.testing.assert_array_equal(a["x_fut"], b["x_fut"])


def test_errori_d_uso(area, scaler):
    arrays, meta = area
    with pytest.raises(ValueError, match="insieme a scaler"):
        window_sample(arrays, meta, 0, "id", fill_table=np.zeros((N_MONTHS, N_FEATURES)))
    with pytest.raises(ValueError, match="weather_fill"):
        weather_fill_option({"weather_fill": "regione"})
    assert weather_fill_option({}) == "mean"
    assert fill_table_for({"cell": "gru"}, "DATA_CHE_NON_SERVE", None, scaler) is None


def test_giorni_di_train_solo_dalla_parte_train(monkeypatch, area):
    """Con la finestra 1 in validation, le medie usano solo la storia della finestra 0 (marzo)."""
    import src.data.weather_fill as weather_fill
    monkeypatch.setattr(weather_fill, "list_areas", lambda data_dir, split: ["AREA_FINTA"])
    monkeypatch.setattr(weather_fill, "load_area", lambda data_dir, split, name: area)
    days = list(weather_fill.train_history_days("DATA", {"AREA_FINTA": ["train", "val-zone"]}))
    assert len(days) == 1
    history, months = days[0]
    assert len(history) == 10 and set(months.tolist()) == {2}


def test_finestre_con_meteo_mancante_e_restrizione():
    """Meteo mancante in storia o futuro; restrict_to maschera i target delle altre finestre."""
    from src.reporting.weather_fill import has_missing_weather, restrict_to
    full = np.ones((4, N_FEATURES))
    gap = full.copy()
    gap[2, EOBS.start] = np.nan
    assert not has_missing_weather(full, full[:, :18])
    assert has_missing_weather(gap, full[:, :18]) and has_missing_weather(full, gap[:, :18])
    data = {"y_mask": np.zeros((3, 3, 3), dtype=bool), "y": np.zeros((3, 3, 3))}
    out = restrict_to(data, np.array([True, False, True]))
    assert out["y_mask"][1].all() and not out["y_mask"][[0, 2]].any()
    assert not data["y_mask"].any(), "restrict_to non deve modificare il file originale"
