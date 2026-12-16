"""Ciclo di training.

Regola: si allena solo su train; gli iperparametri si scelgono sulla
validation ricavata da train. id, ood-s e ood-t solo per la valutazione.

Mattoni riusati da tutti i comandi che allenano (overfit, prima run, training completo):
- train_step:  un passo di ottimizzazione su un batch, con il gradient clipping;
- train_epoch: un'epoca su un DataLoader, restituisce la loss media;
- eval_loss:   la loss media su un DataLoader, senza gradiente e con il modello in eval;
- fit:         più epoche, con la loss di validation dopo ognuna (la storia per le curve);
               con EarlyStopping si ferma quando la validation non migliora più;
- predict:     previsioni in scala originale, per salvarle e calcolare le metriche;
- save_history: la storia delle loss in CSV, una riga per epoca.
La loss è sempre la pinball sui target normalizzati (src/training/losses.py, docs/modello.md).
"""

import csv
import math
import time
from pathlib import Path

import torch

from src.training.losses import pinball_loss


def make_optimizer(model, cfg):
    """Adam con il learning rate della configurazione (train.lr)."""
    return torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])


def train_step(model, batch, optimizer, quantiles, max_grad_norm=None):
    """Un passo: previsione, pinball loss, gradiente, aggiornamento. Restituisce la loss (float).

    max_grad_norm: se non è None, gradient clipping. Prima dell'aggiornamento il gradiente di
        tutti i pesi, visto come un unico vettore, si riscala se la sua norma supera questo
        valore: la direzione resta la stessa, cambia solo la lunghezza del passo. È il rimedio
        all'exploding gradient delle reti ricorrenti, dove il gradiente che torna indietro nel
        tempo si moltiplica a ogni giorno e può diventare enorme in un solo batch.
    Ferma tutto se la loss non è finita: un NaN qui renderebbe NaN tutti i pesi senza
    errori, e le epoche successive continuerebbero a girare su un modello rotto. Con il
    clipping si ferma anche se è il gradiente a non essere finito (error_if_nonfinite),
    prima di aggiornare i pesi: una loss finita non lo garantisce.
    """
    if max_grad_norm is not None and max_grad_norm <= 0:
        raise ValueError(f"train.max_grad_norm = {max_grad_norm}: deve essere positivo "
                         "(oppure null per non usare il gradient clipping)")
    model.train()
    optimizer.zero_grad()
    loss = pinball_loss(model(batch), batch.y, batch.y_mask, quantiles)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss non finita ({loss.item()}): controllare input e learning rate")
    loss.backward()
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def train_epoch(model, loader, optimizer, quantiles, device, max_grad_norm=None):
    """Un'epoca su tutti i batch del loader: media delle loss pesata per numero di finestre.
    max_grad_norm: gradient clipping di ogni passo (train_step)."""
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        n = len(batch.y)
        total += train_step(model, batch, optimizer, quantiles, max_grad_norm) * n
        count += n
    return total / count


@torch.no_grad()
def eval_loss(model, loader, quantiles, device):
    """Pinball loss media su tutto il loader, con il modello in eval (niente dropout)."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        n = len(batch.y)
        total += pinball_loss(model(batch), batch.y, batch.y_mask, quantiles).item() * n
        count += n
    return total / count


class EarlyStopping:
    """Arresto anticipato sulla validation: tiene l'epoca migliore e dice quando fermarsi.

    monitor: nome della colonna della storia da guardare (una loss di validation, più bassa = meglio).
    patience: quante epoche di fila senza miglioramento prima di fermarsi.
    on_best: funzione (epoca, loss) chiamata a ogni nuovo minimo, per salvare il checkpoint:
        così sul disco restano sempre i pesi dell'epoca migliore, non quelli dell'ultima.
    """

    def __init__(self, monitor, patience, on_best=None):
        if patience < 1:
            raise ValueError(f"patience {patience}: deve essere almeno 1 epoca")
        self.monitor, self.patience, self.on_best = monitor, patience, on_best
        self.best_loss, self.best_epoch = math.inf, None

    def step(self, epoch, row):
        """Aggiorna con la riga dell'epoca appena finita; True se bisogna fermarsi."""
        if self.monitor not in row:
            raise KeyError(f"la storia non ha la colonna {self.monitor!r} (colonne: {list(row)}): "
                           "monitor deve essere il nome di uno dei loader di validation")
        loss = row[self.monitor]
        if not math.isfinite(loss):    # un NaN non è mai "migliore": senza controllo si andrebbe avanti alla cieca
            raise FloatingPointError(f"{self.monitor} non finita all'epoca {epoch} ({loss}): "
                                     "il modello o i dati di validation producono NaN/inf")
        if loss < self.best_loss:     # a parità non è un miglioramento
            self.best_loss, self.best_epoch = loss, epoch
            if self.on_best is not None:
                self.on_best(epoch, loss)
        return epoch - self.best_epoch >= self.patience


def fit(model, train_loader, val_loaders, optimizer, epochs, quantiles, device, stopper=None, scheduler=None,
        max_grad_norm=None):
    """Allena per al massimo `epochs` epoche e misura la loss sulla validation dopo ognuna.

    val_loaders: {nome: DataLoader}, per esempio {"validation": ...}; ogni nome diventa una
        colonna della storia.
    stopper: EarlyStopping opzionale; se c'è, il ciclo si ferma quando la sua colonna non
        migliora da `patience` epoche.
    scheduler: ReduceLROnPlateau opzionale, aggiornato con la stessa loss dello stopper
        (quindi richiede lo stopper): abbassa il learning rate quando la validation si ferma.
    max_grad_norm: gradient clipping di ogni passo (train_step), train.max_grad_norm della config.
    Restituisce la storia: una riga per epoca con "epoca", "train", una colonna per ogni
    loader di validation, "lr" (il learning rate usato nell'epoca) e "secondi". La loss di
    "train" è la media durante l'epoca (con dropout e pesi che cambiano), quella di
    validation è a fine epoca in eval.
    """
    if scheduler is not None and stopper is None:
        raise ValueError("scheduler senza stopper: il learning rate si abbassa guardando la loss "
                         "dello stopper (EarlyStopping), passa anche quello")
    history = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        row = {"epoca": epoch, "train": train_epoch(model, train_loader, optimizer, quantiles, device,
                                                       max_grad_norm)}
        for name, loader in val_loaders.items():
            row[name] = eval_loss(model, loader, quantiles, device)
        row["lr"] = lr
        row["secondi"] = time.perf_counter() - start
        history.append(row)
        losses = "  ".join(f"{k} {v:.4f}" for k, v in row.items() if k not in ("epoca", "lr", "secondi"))
        print(f"epoca {epoch:3d}/{epochs}: {losses}  lr {lr:.2g}  ({row['secondi']:.0f} s)")
        if stopper is None:
            continue
        stop = stopper.step(epoch, row)
        if scheduler is not None:
            scheduler.step(row[stopper.monitor])
        if stop:
            print(f"arresto anticipato: {stopper.monitor} non migliora da {stopper.patience} epoche "
                  f"(migliore {stopper.best_loss:.4f} all'epoca {stopper.best_epoch})")
            break
    return history


def save_history(history, path):
    """Storia delle loss in CSV: una riga per epoca (le cartelle si creano)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
                         for row in history)


@torch.no_grad()
def predict(model, loader, scaler, device):
    """Previsioni del modello in SCALA ORIGINALE, nell'ordine del loader: (N, 3, 3, Q) NumPy.

    Il modello prevede nella scala dei target normalizzati; Scaler.predictions_inverse
    (asse dell'indice = penultimo) le riporta alla scala delle metriche. Il loader non deve
    mescolare (shuffle=False), così l'ordine coincide con quello del dataset.
    """
    model.eval()
    chunks = [scaler.predictions_inverse(model(batch.to(device))).cpu() for batch in loader]
    return torch.cat(chunks).numpy()
