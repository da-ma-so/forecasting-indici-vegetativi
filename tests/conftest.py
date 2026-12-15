"""Dati sintetici comuni ai test: nessun file di DATA/.

Un'area finta con la stessa struttura di load_area (array del .npz e metadati del .json),
così i test passano per window_sample, collate_windows e check_batch come i dati veri.
Le due finestre hanno lunghezze diverse (il batch ha padding) e valori scelti a mano:

    finestra | giorni storia | giorni clear-sky | giorni futuro | target_pos | giorni ai target
    0        | 10            | 1, 4, 8          | 12            | 2, 6, 10   | 4, 8, 12
    1        | 7             | 0, 2, 5          | 9             | 0, 3, 8    | 2, 5, 10

Giorni ai target = (giorni di storia dopo l'ultimo passaggio) + target_pos + 1,
per esempio finestra 0: (10 - 1 - 8) + 2 + 1 = 4.
"""

import numpy as np
import pytest

from src.data import EOBS, FEATURE_NAMES, INDICES, N_FEATURES, N_INDICES, TARGET_NAMES
from src.data.scaler import Scaler

START = np.datetime64("2020-03-01")   # primo giorno di storia di ogni finestra

# (giorni di storia, giorni clear-sky, giorni di futuro, target_pos) di ogni finestra
WINDOWS = [
    (10, [1, 4, 8], 12, [2, 6, 10]),
    (7, [0, 2, 5], 9, [0, 3, 8]),
]
EXPECTED_DAYS = [[4, 8, 12], [2, 5, 10]]   # giorni ai target, calcolati a mano (vedi sopra)
EOBS_MISSING_DAY = 3                        # nella finestra 0 il meteo E-OBS manca in questo giorno


def _object_array(items):
    """Array di oggetti come nei .npz (una sequenza per finestra, lunghezze diverse)."""
    out = np.empty(len(items), dtype=object)
    out[:] = items
    return out


def _window(w, hist_len, clear_days, fut_len, target_pos):
    """Array grezzi di una finestra: valori distinti e riconoscibili, NaN dove i file li hanno."""
    rng = np.random.default_rng(w)
    history = rng.uniform(1.0, 2.0, size=(hist_len, N_FEATURES)).astype(np.float32)
    history[:, INDICES] = np.nan
    for k, day in enumerate(clear_days):           # indici osservati: 0.3, 0.4, 0.5 (+ 0.1 per finestra)
        history[day, INDICES] = 0.3 + 0.1 * k + 0.1 * w + np.array([0.0, 0.01, 0.02])
    if w == 0:
        history[EOBS_MISSING_DAY, EOBS] = np.nan
    future = rng.uniform(1.0, 2.0, size=(fut_len, N_FEATURES)).astype(np.float32)
    future[:, INDICES] = np.nan                    # nel futuro gli indici sono ciò che si prevede
    target = (0.6 + 0.1 * w + np.arange(9).reshape(3, 3) / 100).astype(np.float32)
    days = START + np.arange(hist_len + fut_len)
    return {
        "history": history, "history_mask": np.isnan(history),
        "future": future, "future_mask": np.isnan(future),
        "future_target_positions": np.asarray(target_pos, dtype=np.int64),
        "target": target, "target_mask": np.zeros((3, N_INDICES), dtype=bool),
        "history_timestamps": days[:hist_len],
        "future_timestamps": days[hist_len:],
        "target_timestamps": days[hist_len + np.asarray(target_pos)],
    }


def make_area():
    """(arrays, meta) di un'area finta con le finestre di WINDOWS, come load_area."""
    windows = [_window(w, *spec) for w, spec in enumerate(WINDOWS)]
    arrays = {k: _object_array([win[k] for win in windows]) for k in windows[0]}
    meta = {
        "area": "AREA_FINTA", "feature_names": list(FEATURE_NAMES), "target_names": list(TARGET_NAMES),
        "metadata_records": [{"area": "AREA_FINTA", "csv": f"minicubo_{w}.csv", "climate": "Cfb"}
                             for w in range(len(WINDOWS))],
    }
    return arrays, meta


def make_scaler():
    """Scaler con statistiche semplici e DIVERSE tra indici della storia e target, come
    nei dati veri (lì 0,4524 contro 0,4459): così un errore di statistiche si vede."""
    mean = np.linspace(1.0, 2.0, N_FEATURES)
    mean[INDICES] = 0.45
    var = np.full(N_FEATURES, 0.25)
    var[INDICES] = 0.04
    return Scaler.from_json({
        "mode": "standardization_arcsinh", "mean": mean.tolist(), "var": var.tolist(),
        "target_mean": [0.40, 0.35, 0.30], "target_var": [0.09, 0.05, 0.08], "eps": 1e-5,
    })


@pytest.fixture
def area():
    return make_area()


@pytest.fixture
def scaler():
    return make_scaler()


# --- Dati finti per i comandi completi (training, tuning, modello finale) ----------------

class FakeDataset(list):
    """Lista di campioni con l'attributo windows, come WindowDataset."""

    def __init__(self, samples):
        super().__init__(samples)
        self.windows = list(range(len(samples)))


def install_fake_data(monkeypatch, area):
    """Sostituisce WindowDataset (training e valutazione) con le 2 finestre finte dell'area."""
    import src.evaluation.evaluate as checkpoints
    import src.training.full_run as training
    from src.data import window_sample

    arrays, meta = area

    def dataset(data_dir, split, scaler_arg, part=None, labels=None, fill_table=None):
        return FakeDataset([window_sample(arrays, meta, i, "id", scaler=scaler_arg, fill_table=fill_table)
                            for i in range(2)])

    monkeypatch.setattr(training, "WindowDataset", dataset)
    monkeypatch.setattr(checkpoints, "WindowDataset", dataset)


@pytest.fixture
def fake_data(monkeypatch, area):
    """I comandi completi (training, tuning, modello finale) leggono le 2 finestre finte."""
    install_fake_data(monkeypatch, area)
