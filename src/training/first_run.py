"""Prima run sul sottoinsieme di train con il dataloader vero (comando `prima-run`).

Serve a vedere che tutta la catena funziona sui dati veri (dataloader, modello, loss,
ottimizzazione, previsioni in scala originale, metriche) e a leggere le prime curve,
prima del training completo. Non serve a scegliere iperparametri.

Passi:
1. un sottoinsieme a caso (seed della config) della parte train di train;
2. `epochs` epoche; dopo ognuna, loss su val-zone e val-cubi separate;
3. curve di loss salvate in results/prima-run/ (CSV e PNG);
4. previsioni sulla validation in predictions/prima-run/validation.npz (formato comune delle previsioni) e
   metriche in scala originale accanto alle baseline, per validation, val-zone e val-cubi.
id, ood-s e ood-t non si toccano: si guardano solo a modello finale (regola del progetto).
"""

from pathlib import Path

import torch
from torch.utils.data import Subset

from src.data import (TRAIN, VAL_CUBI, VAL_ZONE, VALIDATION, WindowDataset,
                      make_loader)
from src.evaluation.metrics import window_metric_rows, write_table_markdown
from src.models.network import build_model
from src.evaluation.predictions import load_predictions, save_predictions
from src.reporting.curves import plot_history
from src.training.train import fit, make_optimizer, predict, save_history

RUN_NAME = "prima-run"
VALIDATION_PARTS = (VAL_ZONE, VAL_CUBI)
BASELINES_TO_COMPARE = ("persistence", "quantreg")   # previsioni già salvate da `baseline <nome>`
METRIC_SETS = (VALIDATION, *VALIDATION_PARTS)        # righe della tabella: tutta la validation e le due parti


def run_first_run(data_dir, scaler, labels, cfg, fraction, epochs, device, results_dir, predictions_dir):
    """Lancia la prima run; salva curve, previsioni e tabella; restituisce la storia delle loss."""
    batch_size = cfg["train"]["batch_size"]
    train_ds = _train_subset(data_dir, scaler, labels, fraction, cfg["seed"])
    val_loaders = {part: make_loader(WindowDataset(data_dir, TRAIN, scaler, part=part, labels=labels),
                                     batch_size, shuffle=False) for part in VALIDATION_PARTS}
    model = build_model(cfg, scaler).to(device)
    print(f"Prima run: {len(train_ds)} finestre di train ({fraction:.0%} della parte train), "
          f"{epochs} epoche, batch {batch_size}, lr {cfg['train']['lr']}, device {device}")
    print(f"Modello: {cfg['model']}\n")
    history = fit(model, make_loader(train_ds, batch_size, shuffle=True, seed=cfg["seed"]), val_loaders,
                  make_optimizer(model, cfg), epochs, cfg["quantiles"], device,
                  max_grad_norm=cfg["train"]["max_grad_norm"])

    out_dir = Path(results_dir) / RUN_NAME
    save_history(history, out_dir / "curve.csv")
    plot_history(history, out_dir / "curve.png", "Prima run: loss di train e di validation",
                 f"{len(train_ds)} finestre di train; validation intera (val-zone e val-cubi). "
                 "La loss di train è la media durante l'epoca, con dropout.")
    _save_validation_predictions(model, data_dir, scaler, labels, cfg, device, Path(predictions_dir))
    _write_metrics(Path(predictions_dir), out_dir)
    print(f"\nCurve in {out_dir}/curve.csv e curve.png, tabella in {out_dir}/metriche-validation.md")
    return history


def _train_subset(data_dir, scaler, labels, fraction, seed):
    """Sottoinsieme a caso della parte train: sempre le stesse finestre con lo stesso seed."""
    if not 0 < fraction <= 1:
        raise ValueError(f"frazione {fraction}: deve stare in (0, 1]")
    full = WindowDataset(data_dir, TRAIN, scaler, part=TRAIN, labels=labels)
    order = torch.randperm(len(full), generator=torch.Generator().manual_seed(seed))
    return Subset(full, order[:round(fraction * len(full))].tolist())


def _save_validation_predictions(model, data_dir, scaler, labels, cfg, device, predictions_dir):
    """Previsioni sulla validation intera nel formato comune, con i campioni grezzi nello stesso ordine."""
    normalized = WindowDataset(data_dir, TRAIN, scaler, part=VALIDATION, labels=labels)
    raw = WindowDataset(data_dir, TRAIN, None, part=VALIDATION, labels=labels)
    if normalized.windows != raw.windows:
        raise RuntimeError("i due dataset della validation non hanno le finestre nello stesso ordine")
    pred = predict(model, make_loader(normalized, cfg["train"]["batch_size"], shuffle=False), scaler, device)
    save_predictions(predictions_dir / RUN_NAME / f"{VALIDATION}.npz", pred,
                     [raw[k] for k in range(len(raw))], cfg["quantiles"])


def _write_metrics(predictions_dir, out_dir):
    """Metriche in scala originale della prima run e delle baseline salvate, per parte."""
    rows = []
    for set_name in METRIC_SETS:
        for model_name in (*BASELINES_TO_COMPARE, RUN_NAME):
            path = predictions_dir / model_name / f"{VALIDATION}.npz"
            if not path.exists():
                print(f"  {model_name}: previsioni mancanti ({path}), lancia `python -m src.main baseline "
                      f"{model_name}` per averla in tabella")
                continue
            rows.extend(window_metric_rows(load_predictions(path), model_name, set_name))
    note = ("Metriche in scala originale per indice sulla validation (mai id, ood-s, ood-t), "
            "calcolate con `python -m src.main prima-run` (src/evaluation/metrics.py). Non servono a scegliere "
            "iperparametri: la prima run usa solo una parte di train.")
    write_table_markdown(rows, out_dir / "metriche-validation.md", "Prima run: metriche sulla validation", note)
    print("\n" + (out_dir / "metriche-validation.md").read_text(encoding="utf-8"))
