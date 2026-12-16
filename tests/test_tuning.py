"""Tuning con la ricerca casuale: piano, estrazione, scelta del vincitore e comando completo.

Casi calcolati a mano e dati finti, senza DATA/.
"""

import copy
import json
import math

import numpy as np
import pytest

from src.config import project_path
from src.training.tuning import (apply_params, check_plan, choose_winner, edge_warnings, load_plan,
                        n_configurations, plan_fingerprint, rank_configurations, sample_configurations,
                        sample_value, seed_summary)

QUANTILES = [0.1, 0.5, 0.9]


def small_plan():
    """Piano piccolo per i test: 2 celle x 2 run, lr log-uniforme, dimensione a scelta."""
    return {"sampling_seed": 0,
            "balanced": {"key": "model.cell", "values": ["gru", "lstm"], "runs_per_value": 2},
            "space": {"train.lr": {"type": "log_uniform", "low": 0.0001, "high": 0.01},
                      "model.hidden_size": {"type": "choice", "values": [32, 64, 128]},
                      "model.dropout": {"type": "uniform", "low": 0.0, "high": 0.4},
                      "model.num_layers": {"type": "choice", "values": [1, 2]}},
            "selection": {"metric": "PINBALL", "top": 2, "extra_seeds": [1, 2]}}


class MidpointRng:
    """Generatore finto: uniform restituisce il punto medio, integers sempre l'ultimo indice."""

    def uniform(self, low, high):
        return (low + high) / 2

    def integers(self, n):
        return n - 1


# --- Piano -----------------------------------------------------------------------------------

def test_piano_coppie_condivide_gli_iperparametri():
    plan = load_plan(project_path("tuning-coppie-ricorrenti.yaml"))
    configs = sample_configurations(plan)
    assert len(configs) == 108
    expected_pairs = {f"{past}/{future}" for past in ("gru", "lstm", "rnn")
                      for future in ("gru", "lstm", "rnn")}
    for start in range(0, len(configs), 9):
        params = [config["params"].copy() for config in configs[start:start + 9]]
        assert {candidate.pop("model.cell_pair") for candidate in params} == expected_pairs
        assert all(candidate == params[0] for candidate in params)


def test_il_piano_della_repo_e_valido():
    """tuning.yaml: 3 celle x 12 run = 36 configurazioni, scelta sul pinball."""
    plan = load_plan(project_path("tuning.yaml"))
    assert n_configurations(plan) == 36
    assert plan["selection"]["metric"] == "PINBALL"


@pytest.mark.parametrize("change, message", [
    (lambda p: p["space"]["train.lr"].update(low=0.01, high=0.0001), "low < high"),
    (lambda p: p["space"]["train.lr"].update(low=0.0), "low < high|low > 0"),
    (lambda p: p["space"]["model.dropout"].update(type="normale"), "sconosciuto"),
    (lambda p: p["selection"].update(metric="COVERAGE"), "selection.metric"),
    (lambda p: p["selection"].update(top=5), "selection.top"),
    (lambda p: p["selection"].update(extra_seeds=[1, 1]), "ripetuti"),
    (lambda p: p["space"].update({"model.cell": {"type": "choice", "values": ["rnn"]}}), "sia in balanced"),
    (lambda p: p.pop("selection"), "senza"),
])
def test_piano_sbagliato_si_ferma(change, message):
    plan = small_plan()
    change(plan)
    with pytest.raises(ValueError, match=message):
        check_plan(plan)


def test_log_uniform_richiede_low_positivo():
    plan = small_plan()
    plan["space"]["train.lr"].update(low=-1.0, high=0.01)
    with pytest.raises(ValueError, match="low > 0"):
        check_plan(plan)


# --- Estrazione ---------------------------------------------------------------------------

def test_valori_estratti_calcolati_a_mano():
    """Con il punto medio: log_uniform tra 1e-4 e 1e-2 dà 1e-3 (media dei logaritmi, non
    0.00505 della media semplice); uniform tra 0 e 0.4 dà 0.2; choice dà l'ultimo valore."""
    rng = MidpointRng()
    assert sample_value({"type": "log_uniform", "low": 0.0001, "high": 0.01}, rng) == pytest.approx(0.001)
    assert sample_value({"type": "uniform", "low": 0.0, "high": 0.4}, rng) == pytest.approx(0.2)
    assert sample_value({"type": "choice", "values": [32, 64, 128]}, rng) == 128


def test_valori_arrotondati_a_tre_cifre():
    class FixedRng(MidpointRng):
        def uniform(self, low, high):
            return 0.123456
    assert sample_value({"type": "uniform", "low": 0.0, "high": 0.4}, FixedRng()) == 0.123


def test_configurazioni_ripetibili_bilanciate_e_negli_intervalli():
    plan = small_plan()
    configs = sample_configurations(plan)
    assert configs == sample_configurations(copy.deepcopy(plan))          # stesso seed, stesse configurazioni
    assert [c["name"] for c in configs] == ["config-1", "config-2", "config-3", "config-4"]
    assert [c["params"]["model.cell"] for c in configs] == ["gru", "lstm", "gru", "lstm"]   # alternate
    for c in configs:
        assert 0.0001 <= c["params"]["train.lr"] <= 0.01
        assert 0.0 <= c["params"]["model.dropout"] <= 0.4
        assert c["params"]["model.hidden_size"] in (32, 64, 128)
    other_seed = dict(plan, sampling_seed=1)
    assert sample_configurations(other_seed) != configs


def test_piano_della_repo_ha_12_configurazioni_per_cella():
    configs = sample_configurations(load_plan(project_path("tuning.yaml")))
    cells = [c["params"]["model.cell"] for c in configs]
    assert {cell: cells.count(cell) for cell in set(cells)} == {"gru": 12, "lstm": 12, "rnn": 12}
    assert configs[0]["name"] == "config-01" and configs[-1]["name"] == "config-36"


def test_apply_params_non_cambia_la_config_di_base():
    cfg = {"seed": 42, "train": {"lr": 0.001, "epochs": 50}, "model": {"cell": "gru", "hidden_size": 64}}
    run_cfg = apply_params(cfg, {"train.lr": 0.003, "model.cell": "lstm"}, seed=1)
    assert run_cfg == {"seed": 1, "train": {"lr": 0.003, "epochs": 50}, "model": {"cell": "lstm", "hidden_size": 64}}
    assert cfg["train"]["lr"] == 0.001 and cfg["seed"] == 42 and cfg["model"]["cell"] == "gru"


def test_impronta_cambia_con_il_contenuto_dei_file():
    plan, cfg = small_plan(), {"seed": 42}
    assert plan_fingerprint(plan, cfg, {"validation": "a"}) != plan_fingerprint(plan, cfg, {"validation": "b"})


def test_impronta_cambia_con_il_piano_non_con_il_device():
    plan, cfg = small_plan(), {"seed": 42, "train": {"lr": 0.001}, "device": "cpu"}
    base = plan_fingerprint(plan, cfg)
    assert plan_fingerprint(plan, dict(cfg, device="mps")) == base
    assert plan_fingerprint(plan, dict(cfg, seed=1)) != base
    changed = copy.deepcopy(plan)
    changed["selection"]["top"] = 1
    assert plan_fingerprint(changed, cfg) != base


# --- Scelta del vincitore -------------------------------------------------------------------

def _result(config, seed, pinball):
    return {"config": config, "seed": seed, "mean": {"PINBALL": pinball}}


def test_classifica_con_nan_in_fondo():
    results = [_result("a", 42, 0.30), _result("b", 42, math.nan), _result("c", 42, 0.25)]
    assert rank_configurations(results, "PINBALL") == ["c", "a", "b"]


def test_vince_la_media_sui_seed_non_la_run_fortunata():
    """A: 0,28 0,34 0,34 -> media 0,32, spread 0,06 (ha la run singola migliore, 0,28).
    B: 0,31 0,30 0,32 -> media 0,31, spread 0,02. Vince B: la prima di A era fortuna."""
    results = [_result("A", 42, 0.28), _result("A", 1, 0.34), _result("A", 2, 0.34),
               _result("B", 42, 0.31), _result("B", 1, 0.30), _result("B", 2, 0.32)]
    summary = seed_summary(results, "PINBALL")
    assert summary["A"]["mean"] == pytest.approx(0.32) and summary["A"]["spread"] == pytest.approx(0.06)
    assert summary["B"]["mean"] == pytest.approx(0.31) and summary["B"]["spread"] == pytest.approx(0.02)
    assert summary["B"]["n_seeds"] == 3
    assert choose_winner(summary) == "B"


def test_nessuna_run_si_ferma():
    with pytest.raises(ValueError, match="nessuna configurazione"):
        choose_winner({})


def test_parametri_sul_bordo_calcolati_a_mano():
    """lr 0.0001 = inizio dell'intervallo (posizione 0); lr 0.001 = metà sul logaritmo (0,5).
    dropout 0.39: (0,39 - 0) / 0,4 = 0,975 > 0,95 -> bordo; 0.2 -> 0,5. Dimensione 128 =
    valore estremo di 3; num_layers 2 non si segnala (con 2 valori ogni scelta è un bordo)."""
    plan = small_plan()
    on_edge = {"train.lr": 0.0001, "model.hidden_size": 128, "model.dropout": 0.39, "model.num_layers": 2}
    warnings = edge_warnings(on_edge, plan)
    assert len(warnings) == 3
    assert any("train.lr" in w for w in warnings) and any("hidden_size" in w for w in warnings)
    assert any("dropout" in w for w in warnings)
    inside = {"train.lr": 0.001, "model.hidden_size": 64, "model.dropout": 0.2, "model.num_layers": 1}
    assert edge_warnings(inside, plan) == []


# --- Comando completo su dati finti ---------------------------------------------------------

def _tiny_cfg():
    return {"seed": 42, "quantiles": QUANTILES,
            "model": {"cell": "gru", "hidden_size": 8, "num_layers": 1, "dropout": 0.0,
                      "bidirectional_future": False, "horizon_scale_days": 30},
            "train": {"epochs": 2, "patience": 2, "lr_patience": 1, "lr_factor": 0.5, "max_grad_norm": 1.0, "batch_size": 2, "lr": 0.01}}


def _tiny_plan():
    plan = small_plan()
    plan["balanced"]["runs_per_value"] = 1
    plan["space"] = {"train.lr": {"type": "log_uniform", "low": 0.001, "high": 0.01},
                     "model.hidden_size": {"type": "choice", "values": [4, 8]}}
    plan["selection"] = {"metric": "PINBALL", "top": 1, "extra_seeds": [1]}
    return plan


def test_tune_completo_ripresa_e_piano_cambiato(fake_data, monkeypatch, tmp_path, scaler):
    """2 configurazioni (gru, lstm), la migliore rilanciata con il seed 1: 3 run. Rilanciando,
    le run si leggono dai file senza allenare; con il piano o la validation cambiati si ferma."""
    import src.training.tuning_run as tuning

    validation_file = tmp_path / "validation.json"
    validation_file.write_text('{"versione": 1}', encoding="utf-8")
    dirs = {"checkpoints": tmp_path / "ckpt", "results": tmp_path / "res", "predictions": tmp_path / "pred"}
    plan, cfg = _tiny_plan(), _tiny_cfg()
    cfg.update(data={"validation_file": str(validation_file)})

    with pytest.raises(ValueError, match="intervallo"):
        tuning.run_tuning(plan, None, scaler, None, cfg, "cpu", dirs, interval=(1, 3))
    tuning.run_tuning(plan, None, scaler, None, cfg, "cpu", dirs, interval=(2, 2))
    out = tmp_path / "res" / tuning.TUNING_DIR
    worker_files = list((out / tuning.RUNS_DIR).glob("*.json"))
    assert [path.stem for path in worker_files] == ["config-2-seed42"]
    assert not (out / "vincitore.md").exists()

    winner = tuning.run_tuning(plan, None, scaler, None, cfg, "cpu", dirs)

    runs = sorted(p.stem for p in (out / tuning.RUNS_DIR).glob("*.json"))
    assert len(runs) == 3 and f"{winner}-seed1" in runs
    for name in ("configurazioni.md", "configurazioni.csv", "vincitore.md", tuning.PLAN_FILE):
        assert (out / name).exists()
    result = json.loads((out / tuning.RUNS_DIR / f"{winner}-seed42.json").read_text(encoding="utf-8"))
    assert result["mean"]["PINBALL"] == pytest.approx(np.mean(list(result["metrics"]["PINBALL"].values())))
    assert f"Vincitore: {winner}" in (out / "vincitore.md").read_text(encoding="utf-8")

    def no_training(*args, **kwargs):
        raise AssertionError("una run già fatta non si deve rifare")
    real_training = tuning.run_training
    monkeypatch.setattr(tuning, "run_training", no_training)
    assert tuning.run_tuning(plan, None, scaler, None, cfg, "cpu", dirs) == winner

    changed = copy.deepcopy(plan)
    changed["selection"]["extra_seeds"] = [7]
    with pytest.raises(RuntimeError, match="sono cambiati"):
        tuning.run_tuning(changed, None, scaler, None, cfg, "cpu", dirs)

    # un piano diverso con un altro nome va nella sua cartella e non tocca le run di prima
    monkeypatch.setattr(tuning, "run_training", real_training)
    tuning.run_tuning(changed, None, scaler, None, cfg, "cpu", dirs, name="tuning-variante")
    assert (tmp_path / "res" / "tuning-variante" / tuning.PLAN_FILE).exists()
    assert (tmp_path / "ckpt" / "tuning-variante").is_dir()
    assert len(list((out / tuning.RUNS_DIR).glob("*.json"))) == 3

    validation_file.write_text('{"versione": 2}', encoding="utf-8")   # stessa config, validation nuova
    with pytest.raises(RuntimeError, match="sono cambiati"):
        tuning.run_tuning(plan, None, scaler, None, cfg, "cpu", dirs)
