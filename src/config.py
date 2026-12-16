"""Lettura della configurazione, override da riga di comando, seed e device."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path, overrides=()):
    """Legge il file YAML e applica gli override nella forma "chiave.sottochiave=valore".

    Il valore viene interpretato con YAML, così "0.001" diventa float,
    "true" diventa bool e "[0.1, 0.9]" diventa una lista.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override non valido '{item}': usa chiave=valore")
        key, value = item.split("=", 1)
        set_by_path(cfg, key, yaml.safe_load(value))

    return cfg


def get_by_path(cfg, key):
    """Valore della config alla chiave puntata "sezione.chiave" (es. "data.validation_file")."""
    node = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"la config non ha la chiave {key!r} (manca {part!r})")
        node = node[part]
    return node


def set_by_path(cfg, key, value):
    """Scrive `value` nella config alla chiave puntata "sezione.chiave" (es. "train.lr").

    Le sezioni che mancano si creano. Serve agli override da riga di comando e al tuning,
    che cambia a ogni run alcune chiavi della config.
    """
    node = cfg
    *parents, last = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def set_seed(seed):
    """Fissa i seed di Python, NumPy e PyTorch per rendere le run ripetibili."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # senza GPU NVIDIA non fa nulla


def get_device(name="auto"):
    """Restituisce il device torch.

    Con "auto": GPU NVIDIA (cuda) se c'è, altrimenti cpu. La GPU Apple (mps) si usa
    solo chiedendola (device: mps): con il modello ricorrente e pack_padded_sequence
    è circa 4 volte più lenta della cpu (docs/training.md).
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def project_path(p):
    """Percorso relativo alla radice della repo (la cartella che contiene config.yaml e src/)."""
    root = Path(__file__).resolve().parent.parent
    p = Path(p)
    return p if p.is_absolute() else root / p
