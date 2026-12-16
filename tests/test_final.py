"""Test su dati sintetici (senza DATA/) del modello finale: piano finale.yaml, confronto dei
checkpoint e comando `finale` completo. Numeri calcolati a mano nei commenti."""

import copy

import numpy as np
import pytest
import torch
import yaml

import src.training.final_run as final
from conftest import install_fake_data, make_area
from src.evaluation.calibration import save_calibrated
from src.models.checkpoint import file_sha256, max_weight_difference, save_checkpoint
from src.config import load_config, project_path
from src.training.final_plan import check_final_plan, load_final_plan, member_config
from src.models.network import build_model

QUANTILES = [0.1, 0.5, 0.9]


# --- Piano finale.yaml ------------------------------------------------------------------------

def test_il_piano_della_repo_e_valido_ed_e_config_22():
    cfg = load_config(project_path("config.yaml"))
    plan = load_final_plan(project_path("finale.yaml"), cfg)
    assert plan["config"] == "config-22" and plan["seeds"] == [42, 1, 2]
    member = member_config(plan, cfg, 1)
    assert member["seed"] == 1 and member["train"]["lr"] == 0.001
    assert member["model"]["hidden_size"] == 128 and member["model"]["num_layers"] == 2
    assert cfg["seed"] == 42 and cfg["model"]["hidden_size"] == 64   # la config di base non cambia


def _small_plan():
    return {"config": "config-01", "params": {"model.hidden_size": 8}, "seeds": [42, 1], "ensemble": "ens"}


@pytest.mark.parametrize("change, error", [
    (lambda p: p.pop("seeds"), ValueError),                                 # chiave mancante
    (lambda p: p.update(params={}), ValueError),                            # nessun iperparametro
    (lambda p: p.update(params={"model.hiden_size": 8}), KeyError),         # chiave scritta male
    (lambda p: p.update(seeds=[1, 1]), ValueError),                         # seed ripetuto
    (lambda p: p.update(seeds=[1.5]), ValueError),                          # seed non intero
])
def test_piano_sbagliato_si_ferma(change, error):
    plan = _small_plan()
    change(plan)
    with pytest.raises(error):
        check_final_plan(plan, {"model": {"hidden_size": 64}})


# --- Confronto e impronta dei checkpoint ------------------------------------------------------

def test_differenza_dei_pesi_a_mano():
    a = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([0.0])}
    b = {"w": torch.tensor([1.0, 2.5]), "b": torch.tensor([-0.25])}
    assert max_weight_difference(a, b) == 0.5          # |2 - 2.5| = 0.5 > |0 - (-0.25)| = 0.25
    assert max_weight_difference(a, copy.deepcopy(a)) == 0.0
    with pytest.raises(ValueError, match="nomi diversi"):
        max_weight_difference(a, {"w": a["w"]})
    with pytest.raises(ValueError, match="forma"):
        max_weight_difference(a, {"w": torch.zeros(3), "b": a["b"]})


def test_sha256_a_mano(tmp_path):
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    # Impronta standard di "abc" (esempio del documento FIPS 180-2).
    assert file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _tiny_cfg():
    return {"seed": 42, "quantiles": QUANTILES, "data": {"validation_file": "splits/validation.json"},
            "model": {"cell": "gru", "hidden_size": 8, "num_layers": 1, "dropout": 0.0,
                      "bidirectional_future": False, "horizon_scale_days": 30},
            "train": {"epochs": 2, "patience": 2, "lr_patience": 1, "lr_factor": 0.5, "max_grad_norm": 1.0,
                      "batch_size": 2, "lr": 0.01}}


def test_checkpoint_di_una_rete_diversa_si_ferma(tmp_path, scaler):
    cfg = _tiny_cfg()
    path = tmp_path / "config-01-seed42.pt"
    save_checkpoint(path, build_model(cfg, scaler), cfg, epoch=1)
    final.check_same_network(path, cfg)                         # stessa rete: nessun errore
    other = copy.deepcopy(cfg)
    other["model"]["hidden_size"] = 16
    with pytest.raises(ValueError, match="hidden_size"):
        final.check_same_network(path, other)


# --- Comando completo su dati finti -----------------------------------------------------------

def _fake_baseline(name, data_dir, validation_file, quantiles, out_dir):
    """Al posto di run_baseline: la persistenza pura (tutti i quantili = ultimo valore osservato)
    sulle stesse finestre dell'ensemble, così la sua MASE vale 1 come quella vera."""
    for path in sorted((out_dir / "ens").glob("*.npz")):
        data = dict(np.load(path))
        data["pred"] = np.broadcast_to(data["naive"][:, None, :, None], data["pred"].shape).astype(np.float32)
        (out_dir / name).mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / name / path.name, **data)


def test_finale_completo_riproducibile(fake_data, monkeypatch, tmp_path, scaler):
    """2 reti allenate, valutate, ensemble e calibrazione; poi la stessa run dai checkpoint e una
    seconda run da zero: con lo stesso seed su CPU i pesi sono identici (differenza 0)."""
    calls = []

    def calibration(models, predictions_dir, results_dir, seed):
        # La calibrazione vera ha già i suoi test: qui si controlla che riceva l'ensemble e il
        # seed della config, e si salvano previsioni "calibrate" con fattore 1.
        calls.append((models, seed))
        save_calibrated(models[0], predictions_dir, np.ones((3, 3)))

    monkeypatch.setattr(final, "run_excluded_calibration", calibration)
    monkeypatch.setattr(final, "run_baseline", _fake_baseline)
    cfg, plan = _tiny_cfg(), _small_plan()
    dirs = {"checkpoints": tmp_path / "ckpt", "results": tmp_path / "res", "predictions": tmp_path / "pred"}

    assert final.run_final(plan, None, scaler, None, cfg, "cpu", dirs) == "ens-calibrato"
    assert calls == [(["ens"], 42)]
    ckpt_dir = tmp_path / "ckpt" / final.FINAL_DIR
    assert sorted(p.name for p in ckpt_dir.glob("*.pt")) == ["config-01-seed1.pt", "config-01-seed42.pt"]
    for set_name in ("validation", "escluse", "id", "ood-s", "ood-t"):
        assert (tmp_path / "pred" / final.FINAL_DIR / "config-01-seed42" / f"{set_name}.npz").exists()
        assert (tmp_path / "pred" / "ens" / f"{set_name}.npz").exists()
    summary = (tmp_path / "res" / final.FINAL_DIR / final.SUMMARY_FILE).read_text(encoding="utf-8")
    assert file_sha256(ckpt_dir / "config-01-seed1.pt") in summary
    assert "predictions/ens-calibrato/" in summary
    # Tabella delle metriche: baseline calcolate perché mancavano, modello finale e media dei 3 indici.
    table = (tmp_path / "res" / final.FINAL_DIR / f"{final.METRICS_TABLE}.md").read_text(encoding="utf-8")
    for set_name in ("validation", "id", "ood-s", "ood-t"):
        assert f"## {set_name} (2 finestre)" in table
    assert "| persistence | media | 0.0000 |" not in table and "| persistence | media |" in table
    assert "| quantreg | NDVI |" in table and "| ens-calibrato | media |" in table
    assert "| ens | media |" in table   # l'ensemble senza calibrazione, per leggere l'effetto della calibrazione
    assert final.uncalibrated_reference("ens", "ens") == []   # calibrazione non adottata: nessuna riga in più
    assert (tmp_path / "res" / final.FINAL_DIR / f"{final.METRICS_TABLE}.csv").exists()

    # Dagli stessi checkpoint, senza allenare, confrontandoli con sé stessi: differenza 0.
    def no_training(*args, **kwargs):
        raise AssertionError("con --da-checkpoint non si allena")
    monkeypatch.setattr(final, "run_training", no_training)
    final.run_final(plan, None, scaler, None, cfg, "cpu", dirs, from_checkpoints=ckpt_dir, compare_with=ckpt_dir)
    assert "| config-01-seed42 | 42 |" in (tmp_path / "res" / final.FINAL_DIR / final.SUMMARY_FILE).read_text()

    # Seconda run da zero in un'altra cartella, confrontata con la prima: pesi identici.
    monkeypatch.undo()
    monkeypatch.setattr(final, "run_excluded_calibration", calibration)
    monkeypatch.setattr(final, "run_baseline", _fake_baseline)
    install_fake_data(monkeypatch, make_area())
    again = {key: tmp_path / "bis" / key for key in dirs}
    final.run_final(plan, None, scaler, None, cfg, "cpu", again, compare_with=ckpt_dir)
    rows = (tmp_path / "bis" / "results" / final.FINAL_DIR / final.SUMMARY_FILE).read_text().splitlines()
    member_rows = [r for r in rows if r.startswith("| config-01")]
    assert len(member_rows) == 2 and all(r.rstrip(" |").endswith("| 0") for r in member_rows)


def test_finale_yaml_si_legge_come_yaml_semplice():
    # Il piano non deve contenere tag Python: si legge con safe_load.
    with open(project_path("finale.yaml"), encoding="utf-8") as f:
        assert set(yaml.safe_load(f)) == {"config", "params", "seeds", "ensemble"}
