"""Sanity check: overfit su pochi campioni (comando `overfit`).

Un modello che non riesce a imparare a memoria 100 finestre ha un errore nel codice
(loss, maschere, forme, gradiente che non arriva), non un problema di generalizzazione.
Il controllo:
1. prende N finestre a caso (seed della config) dalla parte train di train;
2. le mette in un solo batch e ripete train_step per S passi, con dropout 0
   (il dropout impedirebbe di arrivare a zero e non è quello che si vuole provare);
3. passa se la loss finale è sotto MAX_FINAL_RATIO volte quella iniziale.
La loss iniziale è quella del modello non allenato: persistenza con q0.1 e q0.9 a ∓ln 2.
"""

import torch

from src.data import TRAIN, WindowDataset, collate_windows
from src.models.network import build_model
from src.training.train import make_optimizer, train_step

MAX_FINAL_RATIO = 0.05   # "quasi a zero": la loss finale è sotto il 5% di quella iniziale
REPORT_EVERY = 100       # ogni quanti passi stampare la loss


def run_overfit(data_dir, scaler, labels, cfg, n_windows, steps, device):
    """Lancia il controllo e restituisce la lista delle loss; AssertionError se non passa."""
    batch = _random_batch(data_dir, scaler, labels, n_windows, cfg["seed"]).to(device)
    model_cfg = {**cfg, "model": {**cfg["model"], "dropout": 0.0}}
    model = build_model(model_cfg, scaler).to(device)
    optimizer = make_optimizer(model, cfg)
    print(f"Overfit su {n_windows} finestre della parte train, {steps} passi, lr {cfg['train']['lr']}, "
          f"dropout 0, device {device}")
    losses = []
    for step in range(steps):
        losses.append(train_step(model, batch, optimizer, cfg["quantiles"], cfg["train"]["max_grad_norm"]))
        if step % REPORT_EVERY == 0 or step == steps - 1:
            print(f"  passo {step + 1:5d}: loss {losses[-1]:.4f}")
    ratio = losses[-1] / losses[0]
    print(f"\nLoss da {losses[0]:.4f} a {losses[-1]:.4f}: {ratio:.1%} di quella iniziale "
          f"(soglia {MAX_FINAL_RATIO:.0%})")
    assert ratio < MAX_FINAL_RATIO, "la loss non scende quasi a zero: errore nel modello o nella loss"
    print("controlli ok")
    return losses


def _random_batch(data_dir, scaler, labels, n_windows, seed):
    """Batch con n_windows finestre a caso della parte train (sempre le stesse con lo stesso seed)."""
    dataset = WindowDataset(data_dir, TRAIN, scaler, part=TRAIN, labels=labels)
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(len(dataset), generator=generator)[:n_windows]
    return collate_windows([dataset[int(k)] for k in chosen])
