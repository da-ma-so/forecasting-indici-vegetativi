"""Controllo del modello sui dati veri (comando `modello`).

Costruisce il modello dalla configurazione (sezione model), con il seed della config, e
lo passa sui primi batch di uno split. Per ogni batch controlla che:
1. la previsione abbia forma (B, 3, 3, Q), nessun NaN e i quantili in ordine;
2. il modello non allenato preveda come mediana esattamente la persistenza
   (ultimo strato a zero, src/models/network.py);
3. una finestra dia la stessa previsione da sola e dentro il batch (il padding non conta);
4. la loss si possa derivare: gradiente finito su tutti i parametri.
Stampa anche i parametri delle varianti di cella e il tempo di un passo avanti e indietro.
"""

import time

import torch

from src.data import Batch, WindowDataset, last_observed_targets, make_loader
from src.training.losses import pinball_loss
from src.models.network import RNN_CELLS, build_model

TOLERANCE = 1e-5   # float32


def check_model(data_dir, scaler, cfg, split, n_batches, device):
    """Lancia i controlli; solleva AssertionError al primo che fallisce."""
    _report_parameters(cfg, scaler)
    dataset = WindowDataset(data_dir, split, scaler)
    loader = make_loader(dataset, cfg["train"]["batch_size"], shuffle=False)
    model = build_model(cfg, scaler).to(device)
    for k, batch in zip(range(n_batches), loader):
        batch = batch.to(device)
        seconds = _check_batch(model, batch, cfg["quantiles"])
        print(f"batch {k + 1}/{n_batches} ({len(batch.y)} finestre, storia fino a "
              f"{batch.x_hist.shape[1]} giorni, futuro fino a {batch.x_fut.shape[1]}): ok, "
              f"passo avanti e indietro {seconds:.2f} s su {device}")
    print("\ncontrolli ok")


def _report_parameters(cfg, scaler):
    """Numero di parametri del modello configurato e delle altre celle, a parità del resto."""
    print(f"Modello: {cfg['model']}")
    if "cell_pair" in cfg["model"]:
        n = sum(p.numel() for p in build_model(cfg, scaler).parameters())
        print(f"  {cfg['model']['cell_pair']}: {n:7d} parametri  <- configurato\n")
        return
    for cell in RNN_CELLS:
        variant = {**cfg, "model": {**cfg["model"], "cell": cell}}
        n = sum(p.numel() for p in build_model(variant, scaler).parameters())
        mark = "  <- configurato" if cell == cfg["model"]["cell"] else ""
        print(f"  {cell:4s}: {n:7d} parametri{mark}")
    print()


def _check_batch(model, batch, quantiles):
    """Controlli 1-4 su un batch; restituisce i secondi di un passo avanti e indietro."""
    model.eval()
    with torch.no_grad():
        pred = model(batch)
        expected_shape = (len(batch.y), 3, 3, len(quantiles))
        assert pred.shape == expected_shape, f"forma {tuple(pred.shape)}, attesa {expected_shape}"
        assert torch.isfinite(pred).all(), "previsione con NaN o infiniti"
        assert (pred.diff(dim=-1) >= 0).all(), "quantili incrociati"
        last = last_observed_targets(batch, model.scaler)[:, None, :].expand(-1, 3, -1)
        gap = (pred[..., model.center] - last).abs().max().item()
        assert gap < TOLERANCE, f"modello non allenato: mediana lontana dalla persistenza di {gap:.2e}"
        _check_padding(model, batch, pred)
    model.train()
    start = time.perf_counter()
    pinball_loss(model(batch), batch.y, batch.y_mask, quantiles).backward()
    seconds = time.perf_counter() - start
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"gradiente non finito in {name}"
    model.zero_grad()
    return seconds


def _check_padding(model, batch, pred):
    """La finestra con la storia più corta, da sola, dà la stessa previsione che nel batch."""
    b = int(batch.hist_len.argmin())
    alone = _select(batch, b)
    gap = (model(alone)[0] - pred[b]).abs().max().item()
    assert gap < TOLERANCE, f"finestra {b}: da sola e nel batch differisce di {gap:.2e} (padding)"


def _select(batch, b):
    """Batch con la sola finestra b, senza il padding dovuto alle altre."""
    hist, fut = int(batch.hist_len[b]), int(batch.fut_len[b])
    one = slice(b, b + 1)
    return Batch(
        x_hist=batch.x_hist[one, :hist], hist_mask=batch.hist_mask[one, :hist],
        hist_len=batch.hist_len[one], x_fut=batch.x_fut[one, :fut], fut_mask=batch.fut_mask[one, :fut],
        fut_len=batch.fut_len[one], target_pos=batch.target_pos[one], y=batch.y[one],
        y_mask=batch.y_mask[one], meta={k: v[one] for k, v in batch.meta.items()},
        normalized=batch.normalized)
