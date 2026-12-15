"""Training completo: arresto anticipato e learning rate che cala, su dati finti."""

import pytest
import torch

from src.training.train import EarlyStopping, fit

QUANTILES = [0.1, 0.5, 0.9]

def _rows(losses):
    """Righe della storia con solo la colonna di validation, epoche da 1."""
    return [(epoch, {"validation": loss}) for epoch, loss in enumerate(losses, start=1)]

def test_early_stopping_calcolato_a_mano():
    """Loss 0,5 0,4 0,45 0,41 0,4 con patience 3: il minimo è all'epoca 2 (0,4); le epoche
    3, 4, 5 non migliorano (0,4 a parità non conta), quindi si ferma all'epoca 5."""
    saved = []
    stopper = EarlyStopping("validation", patience=3, on_best=lambda e, l: saved.append((e, l)))
    decisions = [stopper.step(epoch, row) for epoch, row in _rows([0.5, 0.4, 0.45, 0.41, 0.4])]
    assert decisions == [False, False, False, False, True]
    assert (stopper.best_epoch, stopper.best_loss) == (2, 0.4)
    assert saved == [(1, 0.5), (2, 0.4)]   # il checkpoint si salva solo ai nuovi minimi

def test_early_stopping_errori_chiari():
    with pytest.raises(ValueError, match="almeno 1"):
        EarlyStopping("validation", patience=0)
    with pytest.raises(KeyError, match="val-zone"):
        EarlyStopping("val-zone", patience=2).step(1, {"validation": 0.3})
    with pytest.raises(FloatingPointError, match="non finita"):
        EarlyStopping("validation", patience=2).step(1, {"validation": float("nan")})

def test_fit_si_ferma_e_abbassa_il_learning_rate(monkeypatch):
    """Validation finta 1,0 poi sempre 2,0. Con lr_patience 1 il lr si dimezza dopo la 2a
    epoca di fila senza miglioramento (l'epoca 3), quindi l'epoca 4 usa 0,05; con patience 3
    si ferma all'epoca 4. Il migliore resta l'epoca 1."""
    import src.training.train as train_module
    val_losses = iter([1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    monkeypatch.setattr(train_module, "train_epoch", lambda *a: 0.0)
    monkeypatch.setattr(train_module, "eval_loss", lambda *a: next(val_losses))
    weight = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    stopper = EarlyStopping("validation", patience=3)
    history = fit(None, None, {"validation": None}, optimizer, 10, QUANTILES, "cpu",
                  stopper=stopper, scheduler=scheduler)
    assert [row["epoca"] for row in history] == [1, 2, 3, 4]
    assert [row["lr"] for row in history] == pytest.approx([0.1, 0.1, 0.1, 0.05])
    assert stopper.best_epoch == 1

def test_scheduler_senza_stopper_si_ferma():
    weight = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    with pytest.raises(ValueError, match="stopper"):
        fit(None, None, {}, optimizer, 1, QUANTILES, "cpu", scheduler=scheduler)


def test_run_training_salva_checkpoint_migliore_e_curve(monkeypatch, tmp_path, area, scaler):
    """Comando train su 2 finestre finte (al posto di DATA/): salva checkpoint, curve e
    riepilogo; il checkpoint è quello dell'epoca migliore e si ricarica con load_checkpoint."""
    import json

    import src.training.full_run as training
    from src.models.checkpoint import load_checkpoint
    from src.data import window_sample

    arrays, meta = area
    samples = [window_sample(arrays, meta, i, "id", scaler=scaler) for i in range(2)]
    monkeypatch.setattr(training, "WindowDataset", lambda *args, **kwargs: samples)
    cfg = {"seed": 0, "quantiles": QUANTILES,
           "model": {"cell": "gru", "hidden_size": 8, "num_layers": 1, "dropout": 0.0,
                     "bidirectional_future": False, "horizon_scale_days": 30},
           "train": {"epochs": 4, "patience": 2, "lr_patience": 1, "lr_factor": 0.5, "max_grad_norm": 1.0,
                     "batch_size": 2, "lr": 0.01}}
    summary = training.run_training(None, scaler, None, cfg, "prova", "cpu", tmp_path / "ckpt", tmp_path / "res")

    out_dir = tmp_path / "res" / training.TRAINING_DIR / "prova"
    assert (out_dir / "curve.csv").exists() and (out_dir / "curve.png").exists()
    assert json.loads((out_dir / "riepilogo.json").read_text(encoding="utf-8"))["best_epoch"] == summary["best_epoch"]
    _, info = load_checkpoint(tmp_path / "ckpt" / "prova.pt", scaler)
    assert info["epoch"] == summary["best_epoch"]
    assert info["val_loss"] == pytest.approx(summary["best_val_loss"], abs=1e-6)
