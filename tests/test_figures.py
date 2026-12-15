"""Test su dati sintetici (senza DATA/) per i grafici finali."""

import numpy as np
import pytest

from src.reporting.figures import coverage_rows, example_windows, run_figures
from src.models.baselines import EVAL_SETS
from src.evaluation.predictions import check_predictions

QUANTILES = np.array([0.1, 0.5, 0.9], dtype=np.float32)


def _file(n_windows=10, y_value=0.0, nan_windows=()):
    """File valido: intervallo [-0.1, 0.1] con mediana 0 per ogni finestra; target = y_value (NaN nelle finestre date)."""
    pred = np.broadcast_to(np.array([-0.1, 0.0, 0.1], np.float32), (n_windows, 3, 3, 3)).copy()
    y = np.full((n_windows, 3, 3), y_value, np.float32)
    y[list(nan_windows)] = np.nan
    data = {
        "pred": pred, "quantiles": QUANTILES, "y": y, "y_mask": np.isnan(y),
        "area": np.full(n_windows, "T1"), "idx": np.arange(n_windows, dtype=np.int64),
        "part": np.full(n_windows, "val-zone"),
        "target_dates": np.full((n_windows, 3), np.datetime64("2019-06-01"), dtype="datetime64[D]"),
        "days_to_target": np.tile(np.array([5, 10, 15], np.int16), (n_windows, 1)),
        "climate": np.full(n_windows, "Cfb"), "naive": np.zeros((n_windows, 3), np.float32),
    }
    check_predictions(data)
    return data


def _write_model(predictions_dir, y_by_split):
    out = predictions_dir / "modello"
    out.mkdir(parents=True)
    for split in EVAL_SETS:
        np.savez_compressed(out / f"{split}.npz", **_file(y_value=y_by_split[split]))


def test_coverage_a_mano(tmp_path):
    # Intervallo [-0.1, 0.1]: i target 0.05 stanno dentro (coverage 1), i target 0.5 fuori (coverage 0); i docenti escludono |target| > 1.
    _write_model(tmp_path, {"validation": 0.05, "id": 0.5, "ood-s": 0.05, "ood-t": 0.5})
    rows = coverage_rows("modello", tmp_path)
    assert len(rows) == len(EVAL_SETS) * 3
    by_split = {r["insieme"]: r["coverage"] for r in rows}
    assert by_split == {"validation": 1.0, "id": 0.0, "ood-s": 1.0, "ood-t": 0.0}
    assert all(r["attesa"] == pytest.approx(0.8) and r["step1"] == r["coverage"] for r in rows)
    # code: 0.5 sta sopra q0.9 = 0.1 (sopra 1), 0.05 sta dentro (sotto e sopra 0)
    tails = {r["insieme"]: (r["sotto"], r["sopra"]) for r in rows}
    assert tails == {"validation": (0.0, 0.0), "id": (0.0, 1.0), "ood-s": (0.0, 0.0), "ood-t": (0.0, 1.0)}


def test_esempi_solo_finestre_complete_e_riproducibili():
    data = _file(n_windows=10, nan_windows=(0, 1, 2, 3))     # le prime 4 finestre hanno target mancanti
    a = example_windows(data, index=0, n_examples=6, seed=42)
    assert sorted(a.tolist()) == [4, 5, 6, 7, 8, 9]          # con 6 complete e 6 richieste, sono tutte quelle
    np.testing.assert_array_equal(a, example_windows(data, 0, 6, 42))
    b = example_windows(data, 0, 3, 42)
    assert len(set(b.tolist())) == 3 and set(b.tolist()) <= set(a.tolist())


def test_esempi_si_ferma_se_le_finestre_complete_non_bastano():
    data = _file(n_windows=10, nan_windows=range(8))
    with pytest.raises(ValueError, match="ne servono 6"):
        example_windows(data, 0, 6, 42)


def test_comando_scrive_grafici_e_csv(tmp_path):
    _write_model(tmp_path / "predictions", {"validation": 0.05, "id": 0.05, "ood-s": 0.5, "ood-t": 0.05})
    run_figures("modello", tmp_path / "predictions", tmp_path / "results", seed=42)
    out = tmp_path / "results" / "grafici"
    names = {p.name for p in out.iterdir()}
    assert names == {"coverage-per-insieme.png", "coverage-per-insieme.csv", "esempi-previsione-NDVI.png",
                     "esempi-previsione-GNDVI.png", "esempi-previsione-EVI.png"}
    assert all((out / n).stat().st_size > 0 for n in names)
    lines = (out / "coverage-per-insieme.csv").read_text().splitlines()
    assert lines[0] == "insieme,indice,coverage,step1,step2,step3,attesa,sotto,sopra" and len(lines) == 13
