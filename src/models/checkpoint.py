"""Checkpoint del modello: un solo file `.pt`.

Il file contiene tutto ciò che serve per rifare lo stesso modello senza `config.yaml`:
- state_dict: i pesi della rete;
- model: la sezione `model` della config usata per allenare (cella, hidden_size, ...);
- quantiles: i livelli dei quantili, nell'ordine delle uscite;
- epoch: l'epoca dei pesi salvati (la migliore sulla validation);
- val_loss: la loss di validation di quell'epoca (None se non nota).
Lo scrive il training con `save_checkpoint`; lo legge `load_checkpoint`. La config
del momento NON conta: durante il tuning cambia a ogni run, e con pesi e forma
della rete scollegati si caricherebbe un modello diverso da quello allenato.
"""

import hashlib
from pathlib import Path

import torch

from src.models.network import build_model

CHECKPOINT_FORMAT = 1
CHECKPOINT_KEYS = ("format", "state_dict", "model", "quantiles", "epoch", "val_loss")
HASH_CHUNK_BYTES = 1 << 20   # il file si legge a blocchi di 1 MB per calcolare l'impronta


def save_checkpoint(path, model, cfg, epoch, val_loss=None):
    """Salva pesi, config del modello, quantili ed epoca in `path` (le cartelle si creano).

    cfg: configurazione completa (serve cfg["model"] e cfg["quantiles"]).
    epoch: epoca (da 1) dei pesi salvati; val_loss: loss di validation di quell'epoca.
    """
    state = {"format": CHECKPOINT_FORMAT,
             "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
             "model": dict(cfg["model"]), "quantiles": list(cfg["quantiles"]),
             "epoch": int(epoch), "val_loss": None if val_loss is None else float(val_loss)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, scaler, device="cpu"):
    """Ricostruisce il modello di un checkpoint, in eval. Restituisce (modello, info).

    info = {"epoch", "val_loss", "quantiles", "model"}. Si ferma con un messaggio chiaro se
    il file non esiste, non è nel formato di save_checkpoint o i pesi non entrano nella rete.
    """
    state = read_checkpoint(path)
    model = build_model({"model": state["model"], "quantiles": state["quantiles"]}, scaler)
    try:
        model.load_state_dict(state["state_dict"])
    except RuntimeError as err:
        raise ValueError(f"{path}: i pesi non corrispondono alla rete descritta dal checkpoint "
                         f"(model={state['model']}): {err}") from err
    info = {k: state[k] for k in ("epoch", "val_loss", "quantiles", "model")}
    return model.to(device).eval(), info


def read_checkpoint(path):
    """Contenuto del checkpoint (dict con le chiavi CHECKPOINT_KEYS), senza costruire la rete.

    Si ferma con un messaggio chiaro se il file non esiste o non è nel formato di save_checkpoint.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: i checkpoint li salva `python -m src.main train`")
    state = torch.load(path, map_location="cpu", weights_only=True)   # solo tensori e tipi base
    _check_state(state, path)
    return state


def max_weight_difference(state_dict_a, state_dict_b):
    """Massima differenza assoluta tra i pesi di due state_dict con gli stessi nomi e forme.

    0 vuol dire pesi identici (run riprodotta in modo esatto). Si ferma se i nomi o le forme
    dei pesi non coincidono: le due reti non sono confrontabili.
    """
    if state_dict_a.keys() != state_dict_b.keys():
        raise ValueError(f"pesi con nomi diversi: solo nel primo {sorted(state_dict_a.keys() - state_dict_b.keys())}, "
                         f"solo nel secondo {sorted(state_dict_b.keys() - state_dict_a.keys())}")
    largest = 0.0
    for key, a in state_dict_a.items():
        b = state_dict_b[key]
        if a.shape != b.shape:
            raise ValueError(f"peso {key}: forma {tuple(a.shape)} contro {tuple(b.shape)}")
        if a.numel():
            largest = max(largest, (a.double() - b.double()).abs().max().item())
    return largest


def file_sha256(path):
    """Impronta SHA-256 (esadecimale) del file: chi scarica un checkpoint verifica che sia lo stesso."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_state(state, path):
    """Il dizionario letto ha le chiavi e la versione attese."""
    if not isinstance(state, dict) or any(k not in state for k in CHECKPOINT_KEYS):
        raise ValueError(f"{path}: non è un checkpoint di save_checkpoint (chiavi attese {CHECKPOINT_KEYS}). "
                         "Salva il modello con src.models.checkpoint.save_checkpoint, non con torch.save(model.state_dict())")
    if state["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: formato {state['format']}, atteso {CHECKPOINT_FORMAT}")
