"""Test del formato definitivo delle previsioni (src/evaluation/predictions.py)."""

import numpy as np
import pytest

from conftest import EXPECTED_DAYS, WINDOWS
from src.data import INDICES, N_FEATURES, N_INDICES, N_STEPS, window_sample
from src.evaluation.predictions import (PREDICTION_KEYS, PREDICTION_SCHEMA, check_predictions,
                             load_predictions, naive_forecast, save_predictions)

QUANTILES = [0.1, 0.5, 0.9]


def _samples_and_pred(area, n_windows=len(WINDOWS)):
    arrays, meta = area
    samples = [window_sample(arrays, meta, i, "id") for i in range(n_windows)]
    # Inseriamo un NaN mascherato per verificare la tenuta di y / y_mask in andata e ritorno.
    samples[0]["y"] = samples[0]["y"].copy()
    samples[0]["y_mask"] = samples[0]["y_mask"].copy()
    samples[0]["y"][1, 2] = np.nan
    samples[0]["y_mask"][1, 2] = True
    base = np.linspace(0.2, 0.7, n_windows * N_STEPS * N_INDICES, dtype=np.float32)
    base = base.reshape(n_windows, N_STEPS, N_INDICES)
    pred = np.stack([base - 0.1, base, base + 0.1], axis=-1)
    return samples, pred


def _valid_dict(area):
    samples, pred = _samples_and_pred(area)
    return {
        "pred": pred.astype(np.float32),
        "quantiles": np.asarray(QUANTILES, dtype=np.float32),
        "y": np.stack([s["y"] for s in samples]).astype(np.float32),
        "y_mask": np.stack([s["y_mask"] for s in samples]).astype(bool),
        "area": np.array([s["meta"]["area"] for s in samples]),
        "idx": np.array([s["meta"]["idx"] for s in samples], dtype=np.int64),
        "part": np.array([s["meta"]["part"] for s in samples]),
        "target_dates": np.array([s["meta"]["target_dates"] for s in samples], dtype="datetime64[D]"),
        "days_to_target": np.array(EXPECTED_DAYS, dtype=np.int16),
        "climate": np.array([s["meta"]["climate"] for s in samples]),
        "naive": naive_forecast(samples),
    }


def _fake_sample(hist_len, last_clear_day, target_pos, climate="Cfb"):
    """Campione grezzo minimo costruito a mano per controllare days_to_target e casi limite."""
    x_hist = np.full((hist_len, N_FEATURES), np.nan, dtype=np.float32)
    x_hist[last_clear_day, INDICES] = [0.4, 0.5, 0.3]
    return {
        "x_hist": x_hist,
        "hist_mask": np.isnan(x_hist),
        "normalized": False,
        "target_pos": np.asarray(target_pos, dtype=np.int64),
        "y": np.full((N_STEPS, N_INDICES), 0.5, dtype=np.float32),
        "y_mask": np.zeros((N_STEPS, N_INDICES), dtype=bool),
        "meta": {
            "area": "TILE_TEST",
            "idx": 0,
            "part": "id",
            "climate": climate,
            "target_dates": ["2020-04-01", "2020-04-06", "2020-04-11"],
        },
    }


def test_salvataggio_e_lettura_restituiscono_valori_e_dtype_identici(tmp_path, area):
    samples, pred = _samples_and_pred(area)
    path = tmp_path / "model" / "id.npz"
    saved = save_predictions(path, pred, samples, QUANTILES)

    # Lettura esplicita senza allow_pickle e ordine delle chiavi conforme al documento.
    with np.load(path, allow_pickle=False) as z:
        assert tuple(z.files) == PREDICTION_KEYS

    loaded = load_predictions(path)
    assert tuple(loaded) == PREDICTION_KEYS
    for key in PREDICTION_KEYS:
        assert loaded[key].dtype == saved[key].dtype, key
        expected_type = PREDICTION_SCHEMA[key]
        if expected_type == "U":
            assert loaded[key].dtype.kind == "U", key
        else:
            assert loaded[key].dtype == expected_type, key
        np.testing.assert_array_equal(loaded[key], saved[key])


def test_days_to_target_calcolato_a_mano(tmp_path):
    """Storia lunga 6 giorni, ultimo clear-sky al giorno 3 (2 giorni di storia dopo l'ultimo),
    target_pos [1, 4, 7] -> giorni = (6 - 1 - 3) + [1, 4, 7] + 1 = [4, 7, 10]."""
    sample = _fake_sample(hist_len=6, last_clear_day=3, target_pos=[1, 4, 7])
    pred = np.broadcast_to(np.array([0.4, 0.5, 0.6], dtype=np.float32), (1, N_STEPS, N_INDICES, 3)).copy()
    path = tmp_path / "hand.npz"
    saved = save_predictions(path, pred, [sample], QUANTILES)
    assert saved["days_to_target"].dtype == np.int16
    assert saved["days_to_target"].tolist() == [[4, 7, 10]]
    assert load_predictions(path)["days_to_target"].tolist() == [[4, 7, 10]]


def test_errore_chiave_mancante_o_in_piu(area):
    data = _valid_dict(area)
    missing = {k: v for k, v in data.items() if k != "climate"}
    with pytest.raises(ValueError, match="mancanti=\\['climate'\\]") as exc_info:
        check_predictions(missing, "test")
    msg = str(exc_info.value)
    assert "formato provvisorio" in msg and "python -m src.main baseline <nome>" in msg

    extra = dict(data, extra_key=np.zeros(len(WINDOWS)))
    with pytest.raises(ValueError, match="in più=\\['extra_key'\\]"):
        check_predictions(extra, "test")


def test_errore_quantili_incrociati_e_livelli_non_crescenti(area):
    data = _valid_dict(area)
    crossed = dict(data, pred=data["pred"][..., ::-1].copy())
    with pytest.raises(ValueError, match="quantili incrociati"):
        check_predictions(crossed, "test")

    bad_levels = dict(data, quantiles=np.array([0.1, 0.9, 0.5], dtype=np.float32))
    with pytest.raises(ValueError, match="strettamente crescenti"):
        check_predictions(bad_levels, "test")


def test_errore_y_mask_incoerente_con_nan(area):
    data = _valid_dict(area)
    unmasked_nan = dict(data, y=data["y"].copy())
    unmasked_nan["y"][1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="y_mask"):
        check_predictions(unmasked_nan, "test")

    masked_valid = dict(data, y_mask=data["y_mask"].copy())
    masked_valid["y_mask"][1, 0, 0] = True
    with pytest.raises(ValueError, match="y_mask"):
        check_predictions(masked_valid, "test")


def test_errore_stringhe_object(tmp_path, area):
    data = _valid_dict(area)
    obj_area = dict(data, area=data["area"].astype(object))
    with pytest.raises(ValueError, match="object"):
        check_predictions(obj_area, "test")

    # Anche il salvataggio con un metadato non stringa (es. None -> object) deve fermarsi.
    sample = _fake_sample(hist_len=5, last_clear_day=2, target_pos=[0, 2, 4], climate=None)
    pred = np.broadcast_to(np.array([0.4, 0.5, 0.6], dtype=np.float32), (1, N_STEPS, N_INDICES, 3)).copy()
    with pytest.raises(ValueError, match="object"):
        save_predictions(tmp_path / "obj.npz", pred, [sample], QUANTILES)

    # Un .npz scritto con dtype=object non deve essere leggibile senza allow_pickle.
    path = tmp_path / "corrupt.npz"
    np.savez_compressed(path, **obj_area)
    with pytest.raises(ValueError):
        load_predictions(path)


@pytest.mark.parametrize("bad_days", [[0, 2, 4], [-1, 2, 4]])
def test_errore_days_to_target_non_positivo(area, bad_days):
    data = _valid_dict(area)
    days = data["days_to_target"].copy()
    days[0] = bad_days
    with pytest.raises(ValueError, match="days_to_target"):
        check_predictions(dict(data, days_to_target=days), "test")


@pytest.mark.parametrize("overflow_pos", [40000, 65536])
def test_errore_days_to_target_fuori_range_int16_prima_del_cast(tmp_path, overflow_pos):
    """65536 con hist_len=4, last=3 darebbe 65537, che troncato a int16 varrebbe +1:
    il controllo deve scattare prima del cast, non dopo."""
    sample = _fake_sample(hist_len=4, last_clear_day=3, target_pos=[0, 1, overflow_pos])
    pred = np.broadcast_to(np.array([0.4, 0.5, 0.6], dtype=np.float32), (1, N_STEPS, N_INDICES, 3)).copy()
    with pytest.raises(ValueError, match="int16"):
        save_predictions(tmp_path / "overflow.npz", pred, [sample], QUANTILES)


def test_errore_pred_non_finita(area):
    data = _valid_dict(area)
    nan_pred = dict(data, pred=data["pred"].copy())
    nan_pred["pred"][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non finiti"):
        check_predictions(nan_pred, "test")


# --- Persistenza "naive" per la MASE dei docenti ---------------------------

def test_naive_ultimo_valore_valido_per_indice():
    """Storia di 6 giorni: indici osservati il giorno 1 (0.4, 0.5, 0.3) e il giorno 4
    (0.6, 0.7, 0.2) -> naive = valori del giorno 4. Se il giorno 4 l'EVI è segnato mancante
    in hist_mask, per l'EVI vale quello del giorno 1 (last_observation guarda ogni indice)."""
    sample = _fake_sample(hist_len=6, last_clear_day=1, target_pos=[0, 5, 10])
    sample["x_hist"][4, INDICES] = [0.6, 0.7, 0.2]
    sample["hist_mask"] = np.isnan(sample["x_hist"])
    assert naive_forecast([sample]) == pytest.approx(np.array([[0.6, 0.7, 0.2]]))
    sample["hist_mask"][4, INDICES.stop - 1] = True          # colonna dell'EVI
    assert naive_forecast([sample]) == pytest.approx(np.array([[0.6, 0.7, 0.3]]))


def test_naive_salvata_nel_file(tmp_path):
    sample = _fake_sample(hist_len=4, last_clear_day=2, target_pos=[0, 5, 10])
    pred = np.full((1, N_STEPS, N_INDICES, 3), 0.5, np.float32) + np.array([-0.1, 0, 0.1], np.float32)
    saved = save_predictions(tmp_path / "m" / "id.npz", pred, [sample], QUANTILES)
    assert saved["naive"].dtype == np.float32 and saved["naive"] == pytest.approx(np.array([[0.4, 0.5, 0.3]]))


def test_errore_campioni_normalizzati(tmp_path):
    sample = _fake_sample(hist_len=4, last_clear_day=2, target_pos=[0, 5, 10])
    sample["normalized"] = True
    pred = np.zeros((1, N_STEPS, N_INDICES, 3), np.float32)
    with pytest.raises(ValueError, match="grezzi"):
        save_predictions(tmp_path / "m" / "id.npz", pred, [sample], QUANTILES)


def test_naive_uguale_alla_persistenza_della_baseline(area):
    """Sull'area finta l'ultimo valore della baseline (last_clear_sky) e quello dei docenti
    (last_observation) coincidono: è ciò che dà MASE = 1 alla persistenza. Sui dati veri lo
    controllano `tabella` e `metriche` (check_persistence_mase in src/reporting/metric_tables.py)."""
    from src.data import last_clear_sky
    samples, _ = _samples_and_pred(area)
    expected = np.stack([last_clear_sky(s["x_hist"]) for s in samples])
    np.testing.assert_array_equal(naive_forecast(samples), expected)
