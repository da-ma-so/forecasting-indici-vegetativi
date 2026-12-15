"""Previsioni su una cartella qualsiasi (comando `predict`, src/evaluation/predict.py).

Dati sintetici, nessun file di DATA/: l'area finta di conftest.py salvata su disco come i file
veri (un .npz e un .json per area), con nomi di area che sono celle di latitudine come in ood-s.
"""

import json
import shutil

import numpy as np
import pytest
import torch

from conftest import make_area
from src.evaluation.calibration import save_adopted_factors
from src.evaluation.evaluate import evaluate_checkpoint
from src.evaluation.predict import SCALER_FILE, calibrated, folder_predictions, model_scaler, output_path, run_predict
from src.models.checkpoint import save_checkpoint
from src.data import EXTERNAL, SPLIT_DIRS, TARGET_KEYS, has_targets, list_areas
from src.models.network import build_model
from src.evaluation.predictions import PREDICTION_KEYS, load_predictions

QUANTILES = [0.1, 0.5, 0.9]
MODEL_CFG = {"cell": "gru", "hidden_size": 8, "num_layers": 1, "dropout": 0.0,
             "bidirectional_future": False, "horizon_scale_days": 30}
CFG = {"quantiles": QUANTILES, "model": MODEL_CFG, "train": {"batch_size": 4}}
AREAS = ("36.25", "41.75")   # nomi come le celle di latitudine di ood-s e del test nascosto


def _write_area(folder, name, arrays, meta, with_targets=True):
    """Salva un'area come i file veri: <name>.npz (array di oggetti) e <name>.json."""
    folder.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in arrays.items() if with_targets or k not in TARGET_KEYS + ("target_timestamps",)}
    np.savez(folder / f"{name}.npz", **keep)
    meta = dict(meta, area=name,
                metadata_records=[dict(r, area=name) for r in meta["metadata_records"]])
    (folder / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_folder(folder, names=AREAS, with_targets=True):
    arrays, meta = make_area()
    for name in names:
        _write_area(folder, name, arrays, meta, with_targets)
    return folder


def _checkpoint(path, scaler, seed):
    """Rete piccola con pesi casuali (seed diverso = previsioni diverse), salvata come dal training."""
    torch.manual_seed(seed)
    model = build_model(CFG, scaler)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3) if p.dim() > 1 else torch.nn.init.normal_(p, std=0.1)
    save_checkpoint(path, model.eval(), CFG, epoch=1)
    return path


# --- Lettura della cartella ---------------------------------------------------------------------

def test_cartella_esterna_aree_in_ordine_e_target(tmp_path):
    folder = _write_folder(tmp_path / "nascosto", names=("41.75", "36.25"))
    assert list_areas(folder, EXTERNAL) == ["36.25", "41.75"]
    assert has_targets(folder, EXTERNAL)
    assert not has_targets(_write_folder(tmp_path / "senza", with_targets=False), EXTERNAL)


def test_cartella_esterna_errori_chiari(tmp_path):
    with pytest.raises(FileNotFoundError, match="non esiste"):
        list_areas(tmp_path / "manca", EXTERNAL)
    (tmp_path / "vuota").mkdir()
    with pytest.raises(FileNotFoundError, match="nessun file .npz"):
        has_targets(tmp_path / "vuota", EXTERNAL)
    arrays, meta = make_area()
    _write_area(tmp_path / "mista", "36.25", arrays, meta, with_targets=True)
    _write_area(tmp_path / "mista", "41.75", arrays, meta, with_targets=False)
    with pytest.raises(ValueError, match="solo alcune aree"):
        has_targets(tmp_path / "mista", EXTERNAL)


# --- Previsioni ---------------------------------------------------------------------------------

def test_stesse_previsioni_di_evaluate_sullo_split_copiato(tmp_path, scaler):
    """La prova del comando in piccolo: la cartella di id copiata con un altro nome dà lo stesso
    file di `evaluate` su id (a parte la colonna part, che è il nome dello split)."""
    data_dir = tmp_path / "DATA"
    _write_folder(data_dir / SPLIT_DIRS["id"])
    copy = shutil.copytree(data_dir / SPLIT_DIRS["id"], tmp_path / "copia-di-id")
    path = _checkpoint(tmp_path / "rete.pt", scaler, seed=0)
    evaluate_checkpoint(path, data_dir, scaler, None, 4, "cpu", tmp_path / "pred", ["id"])
    expected = load_predictions(tmp_path / "pred" / "rete" / "id.npz")
    data, with_targets = folder_predictions([("rete", path)], copy, scaler, 4, "cpu")
    assert with_targets
    for key in PREDICTION_KEYS:
        if key != "part":
            np.testing.assert_array_equal(data[key], expected[key], err_msg=key)


def test_ensemble_e_la_media_delle_reti(tmp_path, scaler):
    folder = _write_folder(tmp_path / "nascosto")
    nets = [("a", _checkpoint(tmp_path / "a.pt", scaler, 0)), ("b", _checkpoint(tmp_path / "b.pt", scaler, 1))]
    single = [folder_predictions([net], folder, scaler, 4, "cpu")[0]["pred"] for net in nets]
    ensemble, _ = folder_predictions(nets, folder, scaler, 4, "cpu")
    assert not np.array_equal(single[0], single[1])
    np.testing.assert_allclose(ensemble["pred"], (single[0] + single[1]) / 2, rtol=0, atol=1e-7)


def test_il_nome_delle_aree_non_cambia_le_previsioni(tmp_path, scaler):
    """Nessuna feature dipende dal nome dell'area: con nomi diversi le previsioni sono identiche."""
    path = _checkpoint(tmp_path / "rete.pt", scaler, seed=0)
    tiles, _ = folder_predictions([("rete", path)], _write_folder(tmp_path / "tile", ("29SND", "33TYM")),
                                  scaler, 4, "cpu")
    cells, _ = folder_predictions([("rete", path)], _write_folder(tmp_path / "celle"), scaler, 4, "cpu")
    assert list(cells["area"]) == ["36.25", "36.25", "41.75", "41.75"]
    np.testing.assert_array_equal(tiles["pred"], cells["pred"])


def test_calibrazione_allarga_attorno_alla_mediana(tmp_path, scaler):
    """Fattore 2 sullo step 1 dell'NDVI: q' = mediana + 2 x (q - mediana); il resto non cambia."""
    folder = _write_folder(tmp_path / "nascosto")
    data, _ = folder_predictions([("rete", _checkpoint(tmp_path / "rete.pt", scaler, 0))], folder, scaler, 4, "cpu")
    factor = np.ones((3, 3))
    factor[0, 0] = 2.0
    out = calibrated(data, factor)
    q, q2 = data["pred"][:, 0, 0], out["pred"][:, 0, 0]
    np.testing.assert_allclose(q2[:, 0], q[:, 1] - 2 * (q[:, 1] - q[:, 0]), atol=1e-6)
    np.testing.assert_allclose(q2[:, 2], q[:, 1] + 2 * (q[:, 2] - q[:, 1]), atol=1e-6)
    np.testing.assert_array_equal(q2[:, 1], q[:, 1])
    np.testing.assert_array_equal(out["pred"][:, 1:], data["pred"][:, 1:])


def test_comando_modello_finale_senza_target(tmp_path, scaler, capsys):
    """Modello finale (2 reti + fattore) su una cartella senza target: file nel formato, y tutto
    NaN, nessuna metrica; il file è l'ensemble calibrato con il fattore salvato."""
    folder = _write_folder(tmp_path / "test-nascosto", with_targets=False)
    for seed in (42, 1):
        _checkpoint(tmp_path / "ckpt" / f"cfg-seed{seed}.pt", scaler, seed)
    plan = {"config": "cfg", "params": {}, "seeds": [42, 1], "ensemble": "ens"}
    factor = np.full((3, 3), 1.5)
    save_adopted_factors({"ens": factor}, tmp_path / "results")
    cfg = dict(CFG, seed=42)
    path = run_predict(folder, folder.name, None, scaler, cfg, "cpu", tmp_path / "pred", tmp_path / "results",
                       plan=plan, checkpoint_dir=tmp_path / "ckpt")
    assert path == tmp_path / "pred" / "ens-calibrato" / "test-nascosto.npz"
    saved = load_predictions(path)
    assert np.isnan(saved["y"]).all() and saved["y_mask"].all()
    nets = [(n, tmp_path / "ckpt" / f"{n}.pt") for n in ("cfg-seed42", "cfg-seed1")]
    ensemble, _ = folder_predictions(nets, folder, scaler, 4, "cpu")
    np.testing.assert_array_equal(saved["pred"], calibrated(ensemble, factor)["pred"])
    assert "nessuna metrica" in capsys.readouterr().out


def test_comando_con_target_stampa_le_metriche(tmp_path, scaler, capsys):
    folder = _write_folder(tmp_path / "copia")
    out = tmp_path / "uscita" / "previsioni.npz"
    run_predict(folder, "copia", out, scaler, CFG, "cpu", tmp_path / "pred", tmp_path / "results",
                checkpoint=_checkpoint(tmp_path / "rete.pt", scaler, 0))
    assert out.exists()
    printed = capsys.readouterr().out
    assert "CRPS" in printed and "(4 finestre)" in printed


def test_comando_errori_chiari(tmp_path, scaler):
    with pytest.raises(ValueError, match="--nome"):
        output_path(None, tmp_path, "ens-calibrato", "ood-s")      # non sovrascrive le previsioni ufficiali
    plan = {"config": "cfg", "params": {}, "seeds": [42], "ensemble": "ens"}
    with pytest.raises(FileNotFoundError, match="checkpoints/finale/"):
        run_predict(_write_folder(tmp_path / "x"), "x", None, scaler, CFG, "cpu", tmp_path, tmp_path,
                    plan=plan, checkpoint_dir=tmp_path / "manca")


# --- Scaler accanto ai checkpoint ---------------------------------------------------------------

SCALER_JSON = {"mode": "standardization_arcsinh", "eps": 1e-5, "target_mean": [0.4, 0.35, 0.3],
               "target_var": [0.09, 0.05, 0.08]}


def test_scaler_letto_accanto_ai_checkpoint(tmp_path, scaler):
    """predict legge scaler.json dalla cartella dei checkpoint (o del singolo .pt), non dai dati."""
    sc = dict(SCALER_JSON, mean=scaler.feature_mean.tolist(), var=scaler.feature_var.tolist())
    (tmp_path / SCALER_FILE).write_text(json.dumps(sc), encoding="utf-8")
    for loaded in (model_scaler(checkpoint_dir=tmp_path), model_scaler(checkpoint=tmp_path / "rete.pt")):
        np.testing.assert_array_equal(loaded.feature_mean, scaler.feature_mean)
        np.testing.assert_array_equal(loaded.target_mean, [0.4, 0.35, 0.3])
    with pytest.raises(FileNotFoundError, match="train_multi_output_clear_sky/scaler.json"):
        model_scaler(checkpoint_dir=tmp_path / "manca")
