"""Test su dati sintetici (senza DATA/) per la tabella delle ablation."""

import csv

import numpy as np
import pytest

from src.reporting.ablations import (ABLATIONS, BASE, BASE_MEMBERS, ablation_members, run_ablations, seed_summary)
from src.evaluation.predictions import check_predictions

QUANTILES = np.array([0.1, 0.5, 0.9], dtype=np.float32)
N_WINDOWS = 10
SHIFT = 0.05


def _file(shift=0.0):
    """10 finestre su 5 tile (metà val-zone, metà val-cubi), target 0; previsioni = [-0.1, 0, 0.1] + shift."""
    pred = np.broadcast_to(np.array([-0.1, 0.0, 0.1], np.float32) + shift, (N_WINDOWS, 3, 3, 3)).copy()
    y = np.zeros((N_WINDOWS, 3, 3), np.float32)
    data = {
        "pred": pred, "quantiles": QUANTILES, "y": y, "y_mask": np.zeros(y.shape, bool),
        "area": np.repeat([f"T{i}" for i in range(5)], 2), "idx": np.arange(N_WINDOWS, dtype=np.int64),
        "part": np.array(["val-zone"] * 5 + ["val-cubi"] * 5),
        "target_dates": np.full((N_WINDOWS, 3), np.datetime64("2019-06-01"), dtype="datetime64[D]"),
        "days_to_target": np.tile(np.array([5, 10, 15], np.int16), (N_WINDOWS, 1)),
        "climate": np.full(N_WINDOWS, "Cfb"), "naive": np.full((N_WINDOWS, 3), 0.1, np.float32),
    }
    check_predictions(data)
    return data


def _write(predictions_dir, model, shift=0.0):
    out = predictions_dir / model
    out.mkdir(parents=True)
    np.savez_compressed(out / "validation.npz", **_file(shift))


def _write_all(predictions_dir, shifted_ensemble):
    """Tutti i modelli letti dal comando; solo `shifted_ensemble` (e le sue run) ha le previsioni spostate."""
    for member in BASE_MEMBERS:
        _write(predictions_dir, member)
    _write(predictions_dir, BASE)
    for name, _, _ in ABLATIONS:
        shift = SHIFT if name == shifted_ensemble else 0.0
        _write(predictions_dir, name, shift)
        for member in ablation_members(name):
            _write(predictions_dir, member, shift)


def test_nomi_delle_run_dei_seed():
    assert ablation_members("ens-abl-senza-residuo") == (
        "abl-senza-residuo-seed42", "abl-senza-residuo-seed1", "abl-senza-residuo-seed2")


def test_rumore_tra_seed_a_mano():
    rows = [{"modello": "ens-a", "run": f"r{i}", "PINBALL": v} for i, v in enumerate((0.01, 0.02, 0.03))]
    rows += [{"modello": "ens-b", "run": "r3", "PINBALL": 0.05}]
    [a, b] = seed_summary(rows)
    assert a["pinball media seed"] == pytest.approx(0.02) and a["spread seed"] == pytest.approx(0.02)
    assert b["pinball media seed"] == pytest.approx(0.05) and b["spread seed"] == 0.0


def test_comando_scrive_le_tre_tabelle_e_la_differenza_a_mano(tmp_path):
    _write_all(tmp_path / "predictions", "ens-abl-senza-orizzonte")
    run_ablations(tmp_path / "predictions", tmp_path / "results", seed=42)
    out = tmp_path / "results" / "ablazioni"
    assert {p.name for p in out.iterdir()} == {"ablazioni.md", "ablazioni.csv", "seed.csv", "appaiato.csv"}
    with open(out / "appaiato.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(ABLATIONS) * 2 * 3            # ablation x (val-zone, val-cubi) x indici
    for row in rows:
        # target 0: l'ensemble spostato di 0.05 ha MAE 0.05 e il base 0; le altre ablation sono uguali al base.
        expected = SHIFT if row["modello"] == "ens-abl-senza-orizzonte" else 0.0
        assert float(row["diff MAE"]) == pytest.approx(expected, abs=1e-4)
    assert "## Rumore tra seed" in (out / "ablazioni.md").read_text(encoding="utf-8")
