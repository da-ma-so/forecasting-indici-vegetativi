"""Checkpoint e tabella comparativa (src/models/checkpoint.py, src/evaluation/evaluate.py).

Dati sintetici, nessun file di DATA/. Numeri calcolati a mano nei commenti.
"""

import numpy as np
import pytest
import torch

from conftest import WINDOWS
from src.evaluation.evaluate import comparison_rows, evaluate_checkpoint, models_with_validation
from src.evaluation.predictions import load_predictions
from src.models.checkpoint import load_checkpoint, save_checkpoint
from src.data import collate_windows, window_sample
from src.models.network import build_model

QUANTILES = [0.1, 0.5, 0.9]
CFG = {"quantiles": QUANTILES, "model": {"cell": "lstm", "hidden_size": 8, "num_layers": 2, "dropout": 0.0,
                                         "bidirectional_future": True, "horizon_scale_days": 30}}


def _batch(area, scaler):
    arrays, meta = area
    return collate_windows([window_sample(arrays, meta, i, "id", scaler=scaler) for i in range(len(WINDOWS))])


def _trained_looking_model(scaler):
    """Modello con pesi casuali (anche nell'ultimo strato, che parte da zero): previsioni diverse."""
    torch.manual_seed(0)
    model = build_model(CFG, scaler)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3) if p.dim() > 1 else torch.nn.init.normal_(p, std=0.1)
    return model.eval()


def test_checkpoint_ricostruisce_lo_stesso_modello_dalla_config_salvata(tmp_path, scaler, area):
    """La rete è LSTM bidirezionale a 2 strati: la config di default (GRU) non c'entra, e le
    previsioni dopo il caricamento sono identiche a quelle del modello salvato."""
    model, batch = _trained_looking_model(scaler), _batch(area, scaler)
    with torch.no_grad():
        expected = model(batch)
    save_checkpoint(tmp_path / "cartella" / "run.pt", model, CFG, epoch=7, val_loss=0.0731)
    loaded, info = load_checkpoint(tmp_path / "cartella" / "run.pt", scaler)
    with torch.no_grad():
        assert torch.equal(loaded(batch), expected)
    assert not loaded.training
    assert info == {"epoch": 7, "val_loss": 0.0731, "quantiles": QUANTILES, "model": CFG["model"]}


def test_checkpoint_errori_chiari(tmp_path, scaler):
    model = _trained_looking_model(scaler)
    with pytest.raises(FileNotFoundError, match="non esiste"):
        load_checkpoint(tmp_path / "manca.pt", scaler)
    torch.save(model.state_dict(), tmp_path / "solo_pesi.pt")      # errore tipico: niente config
    with pytest.raises(ValueError, match="save_checkpoint"):
        load_checkpoint(tmp_path / "solo_pesi.pt", scaler)
    save_checkpoint(tmp_path / "ok.pt", model, CFG, epoch=1)
    state = torch.load(tmp_path / "ok.pt", weights_only=True)
    state["model"]["hidden_size"] = 16                            # pesi e forma della rete scollegati
    torch.save(state, tmp_path / "rotto.pt")
    with pytest.raises(ValueError, match="non corrispondono"):
        load_checkpoint(tmp_path / "rotto.pt", scaler)
    state["format"] = 99
    torch.save(state, tmp_path / "vecchio.pt")
    with pytest.raises(ValueError, match="formato 99"):
        load_checkpoint(tmp_path / "vecchio.pt", scaler)


def test_evaluate_checkpoint_rifiuta_insiemi_e_nomi_sbagliati(tmp_path, scaler):
    with pytest.raises(ValueError, match="sconosciuti"):
        evaluate_checkpoint(tmp_path / "run.pt", tmp_path, scaler, None, 4, "cpu", tmp_path, ["val"])
    with pytest.raises(ValueError, match="baseline"):
        evaluate_checkpoint(tmp_path / "quantreg.pt", tmp_path, scaler, None, 4, "cpu", tmp_path, ["validation"])


def _save_validation_file(root, model, offsets):
    """File delle previsioni con 2 finestre (val-zone, val-cubi): y = 0.5 ovunque e mediana = 0.5 + offset,
    quantili 0.1 e 0.9 a ±0.05 dalla mediana. offsets = [offset finestra 0, offset finestra 1]."""
    offsets = np.asarray(offsets, dtype=np.float32)[:, None, None]
    median = np.full((2, 3, 3), 0.5, np.float32) + offsets
    pred = np.stack([median - 0.05, median, median + 0.05], axis=-1)
    (root / model).mkdir()
    np.savez(root / model / "validation.npz", pred=pred, y=np.full((2, 3, 3), 0.5, np.float32),
             y_mask=np.zeros((2, 3, 3), bool), quantiles=np.array(QUANTILES, dtype=np.float32),
             area=np.array(["A", "B"]), idx=np.array([0, 1]), part=np.array(["val-zone", "val-cubi"]),
             target_dates=np.full((2, 3), "2020-04-01", dtype="datetime64[D]"),
             days_to_target=np.full((2, 3), 5, dtype=np.int16), climate=np.array(["Cfb", "Cfb"]),
             naive=np.full((2, 3), 0.6, np.float32))


def test_tabella_comparativa_validation_e_parti(tmp_path):
    """Due modelli (una baseline e un checkpoint): righe per insieme, modello e indice, baseline per prima.
    Errore della mediana 0.1 sulla finestra val-zone e 0.3 su val-cubi -> MAE 0.1, 0.3 e 0.2 sulla
    validation intera. Persistenza 0.6 (errore 0.1 ovunque): MASE 2, 1 e 3. I quantili 0.1 e 0.9 stanno a ±0.05 dalla
    mediana e y è 0.1 o 0.3 sotto: nessun target dentro l'intervallo, coverage 0."""
    _save_validation_file(tmp_path, "run1", [0.1, 0.3])
    _save_validation_file(tmp_path, "quantreg", [0.0, 0.0])
    assert models_with_validation(tmp_path) == ["quantreg", "run1"]
    rows = comparison_rows(tmp_path)
    assert len(rows) == 3 * 2 * 3                                   # insiemi x modelli x indici
    run1 = {(r["insieme"], r["indice"]): r for r in rows if r["modello"] == "run1"}
    assert [run1[(s, "NDVI")]["MAE"] for s in ("validation", "val-zone", "val-cubi")] == pytest.approx([0.2, 0.1, 0.3])
    assert [run1[(s, "EVI")]["MASE"] for s in ("validation", "val-zone", "val-cubi")] == pytest.approx([2.0, 1.0, 3.0], abs=1e-5)
    assert [run1[(s, "GNDVI")]["finestre"] for s in ("validation", "val-zone", "val-cubi")] == [2, 1, 1]
    assert run1[("validation", "NDVI")]["COVERAGE"] == 0.0
    quantreg = [r for r in rows if r["modello"] == "quantreg" and r["insieme"] == "validation"]
    assert quantreg[0]["MAE"] == pytest.approx(0.0) and quantreg[0]["COVERAGE"] == 1.0   # y dentro [0.45, 0.55]


def test_evaluate_checkpoint_salva_le_previsioni_nel_formato_comune(tmp_path, scaler, area, monkeypatch):
    """Dalla lettura delle finestre al file .npz: area finta al posto di DATA/ (come load_area).
    Le previsioni salvate sono quelle del modello, riportate in scala originale e rileggibili."""
    monkeypatch.setattr("src.data.dataset.list_areas", lambda data_dir, split: ["AREA_FINTA"])
    monkeypatch.setattr("src.data.dataset.load_area", lambda data_dir, split, a: area)
    model = _trained_looking_model(scaler)
    save_checkpoint(tmp_path / "run1.pt", model, CFG, epoch=3, val_loss=0.1)
    name, info = evaluate_checkpoint(tmp_path / "run1.pt", tmp_path, scaler, None, 4, "cpu", tmp_path / "pred", ["id"])
    saved = load_predictions(tmp_path / "pred" / "run1" / "id.npz")
    with torch.no_grad():
        expected = scaler.predictions_inverse(model(_batch(area, scaler))).numpy()
    assert name == "run1" and info["epoch"] == 3
    np.testing.assert_allclose(saved["pred"], expected, rtol=1e-5)
    assert saved["pred"].shape == (len(WINDOWS), 3, 3, 3) and saved["quantiles"].tolist() == pytest.approx(QUANTILES)


def test_evaluate_checkpoint_sulle_aree_escluse(tmp_path, scaler, area, monkeypatch):
    """L'insieme "escluse" si valuta come gli altri: niente etichette della validation, la
    parte di ogni finestra è "train-escluse" e il file si chiama escluse.npz."""
    monkeypatch.setattr("src.data.dataset.list_areas", lambda data_dir, split: ["AREA_FINTA"])
    monkeypatch.setattr("src.data.dataset.load_area", lambda data_dir, split, a: area)
    save_checkpoint(tmp_path / "run1.pt", _trained_looking_model(scaler), CFG, epoch=3, val_loss=0.1)
    evaluate_checkpoint(tmp_path / "run1.pt", tmp_path, scaler, None, 4, "cpu", tmp_path / "pred", ["escluse"])
    saved = load_predictions(tmp_path / "pred" / "run1" / "escluse.npz")
    assert set(saved["part"]) == {"train-escluse"} and len(saved["pred"]) == len(WINDOWS)
