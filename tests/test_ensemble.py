"""Ensemble (src/evaluation/ensemble.py): media delle previsioni di più modelli sulle stesse finestre."""

import numpy as np
import pytest

from test_predictions import _valid_dict
from src.evaluation.ensemble import average_predictions, run_ensemble
from src.evaluation.predictions import load_predictions


def _member(area, shift):
    """File di previsioni valido con pred spostato di `shift` (i quantili restano ordinati)."""
    data = _valid_dict(area)
    data["pred"] = (data["pred"] + shift).astype(np.float32)
    return data


def test_media_calcolata_a_mano(area):
    """Tre membri con pred spostato di 0, +0,3 e -0,6: la media è pred - 0,1, elemento per
    elemento ((0 + 0,3 - 0,6) / 3 = -0,1); il resto del file è quello del primo membro."""
    members = [_member(area, s) for s in (0.0, 0.3, -0.6)]
    out = average_predictions(members)
    np.testing.assert_allclose(out["pred"], members[0]["pred"] - 0.1, atol=1e-6)
    np.testing.assert_array_equal(out["idx"], members[0]["idx"])
    assert out["pred"].dtype == np.float32


def test_un_valore_a_mano(area):
    """Su un solo elemento: q0.1 dei due membri 0,20 e 0,30 -> media 0,25."""
    a, b = _member(area, 0.0), _member(area, 0.0)
    a["pred"][0, 0, 0] = [0.20, 0.40, 0.60]
    b["pred"][0, 0, 0] = [0.30, 0.50, 0.90]
    np.testing.assert_allclose(average_predictions([a, b])["pred"][0, 0, 0], [0.25, 0.45, 0.75], atol=1e-6)


def test_finestre_diverse_si_ferma(area):
    a, b = _member(area, 0.0), _member(area, 0.0)
    b["idx"] = b["idx"][::-1].copy()
    with pytest.raises(ValueError, match="'idx' diverso"):
        average_predictions([a, b], ["a", "b"])


def test_un_solo_membro_si_ferma(area):
    with pytest.raises(ValueError, match="almeno 2"):
        average_predictions([_member(area, 0.0)])


def test_comando_salva_gli_insiemi_in_comune(tmp_path, area):
    """run_ensemble: salva solo gli insiemi presenti in tutti i membri, rileggibili e validi."""
    for name, shift, sets in (("m1", 0.0, ("validation", "id")), ("m2", 0.2, ("validation",))):
        for set_name in sets:
            path = tmp_path / "tuning" / name / f"{set_name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **_member(area, shift))
    saved = run_ensemble(["tuning/m1", "tuning/m2"], "ens", tmp_path)
    assert saved == ["validation"]
    out = load_predictions(tmp_path / "ens" / "validation.npz")
    np.testing.assert_allclose(out["pred"], _member(area, 0.1)["pred"], atol=1e-6)
