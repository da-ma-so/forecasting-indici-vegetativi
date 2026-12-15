"""Training completo (comando `train`).

Allena il modello della config su TUTTA la parte train di train e sceglie l'epoca sulla
validation ricavata da train (mai id, ood-s, ood-t: regola del progetto). Passi:
1. una epoca alla volta, con la loss sulla validation dopo ognuna (src/training/train.py, fit);
2. a ogni nuovo minimo della validation salva il checkpoint (src/models/checkpoint.py): alla fine
   sul disco ci sono i pesi dell'epoca migliore, non quelli dell'ultima;
3. se la validation non migliora da `train.lr_patience` epoche, il learning rate si
   moltiplica per `train.lr_factor`; se non migliora da `train.patience` epoche, si ferma;
4. curve di loss in results/training/<nome>/ (CSV e PNG) e riepilogo in riepilogo.json.
Le metriche ufficiali si calcolano dopo, sul checkpoint migliore, con `evaluate`.
`run_training` restituisce il riepilogo, così il tuning può chiamarla per ogni run.
"""

import json
from pathlib import Path

import torch

from src.reporting.curves import plot_history
from src.models.checkpoint import save_checkpoint
from src.data import TRAIN, VALIDATION, WindowDataset, fill_table_for, make_loader
from src.models.network import build_model
from src.training.train import EarlyStopping, fit, make_optimizer, save_history

TRAINING_DIR = "training"   # sottocartella di results/ con curve e riepiloghi delle run


def run_training(data_dir, scaler, labels, cfg, run_name, device, checkpoints_dir, results_dir):
    """Allena, salva il checkpoint migliore e le curve; restituisce il riepilogo della run (dict)."""
    train_cfg = cfg["train"]
    batch_size = train_cfg["batch_size"]
    fill_table = fill_table_for(cfg["model"], data_dir, labels, scaler)   # None = media unica (default)
    train_ds = WindowDataset(data_dir, TRAIN, scaler, part=TRAIN, labels=labels, fill_table=fill_table)
    val_loader = make_loader(WindowDataset(data_dir, TRAIN, scaler, part=VALIDATION, labels=labels,
                                           fill_table=fill_table), batch_size, shuffle=False)
    model = build_model(cfg, scaler).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=train_cfg["lr_factor"], patience=train_cfg["lr_patience"])
    checkpoint_path = Path(checkpoints_dir) / f"{run_name}.pt"

    def save_best(epoch, loss):
        save_checkpoint(checkpoint_path, model, cfg, epoch, loss)

    stopper = EarlyStopping(VALIDATION, train_cfg["patience"], on_best=save_best)
    print(f"Training {run_name!r}: {len(train_ds)} finestre di train, al massimo {train_cfg['epochs']} epoche, "
          f"batch {batch_size}, lr {train_cfg['lr']}, arresto dopo {train_cfg['patience']} epoche senza "
          f"miglioramento, gradient clipping {train_cfg['max_grad_norm']}, device {device}")
    print(f"Modello: {cfg['model']}\n")
    history = fit(model, make_loader(train_ds, batch_size, shuffle=True, seed=cfg["seed"]),
                  {VALIDATION: val_loader}, optimizer, train_cfg["epochs"], cfg["quantiles"], device,
                  stopper=stopper, scheduler=scheduler, max_grad_norm=train_cfg["max_grad_norm"])

    summary = {"run": run_name, "best_epoch": stopper.best_epoch, "best_val_loss": round(stopper.best_loss, 6),
               "epochs_run": len(history), "seconds": round(sum(row["secondi"] for row in history)),
               "checkpoint": str(checkpoint_path), "seed": cfg["seed"], "model": dict(cfg["model"]),
               "train": dict(train_cfg)}
    _save_outputs(history, summary, Path(results_dir) / TRAINING_DIR / run_name, len(train_ds))
    return summary


def _save_outputs(history, summary, out_dir, n_train):
    """Curve (CSV e PNG) e riepilogo JSON della run in out_dir."""
    save_history(history, out_dir / "curve.csv")
    plot_history(history, out_dir / "curve.png", f"Training {summary['run']}: loss di train e di validation",
                 f"{n_train} finestre di train. La loss di train è la media durante l'epoca, con dropout.",
                 best_epoch=summary["best_epoch"])
    (out_dir / "riepilogo.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMigliore: epoca {summary['best_epoch']}, loss di validation {summary['best_val_loss']:.4f} "
          f"({summary['epochs_run']} epoche, {summary['seconds']} s)")
    print(f"Checkpoint in {summary['checkpoint']}, curve e riepilogo in {out_dir}/")
    print(f"Metriche in scala originale: python -m src.main evaluate --checkpoint {summary['checkpoint']}")
