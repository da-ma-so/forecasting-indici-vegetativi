"""Maschera dei target: un solo modo di escludere i target mancanti da loss e metriche.

Convenzione (la stessa dei file e di tutte le altre maschere del Batch):
`y_mask` ha forma (B, 3, 3) = [finestra, step, indice] e vale **True dove il target
MANCA**. I target mancanti restano NaN in `y` (non si riempiono mai).

Chi calcola una quantità per target (errore della mediana, pinball per quantile,
indicatore di coverage, ...) ottiene un array `values` di forma (B, 3, 3) oppure
(B, 3, 3, Q) e poi fa la media con `masked_mean(values, y_mask, dim=...)`:
- la loss di Maria fa la media su tutto (dim=None) con empty=0;
- le metriche di Sofia fanno la media per indice e/o step (es. dim=(BATCH_AXIS, STEP_AXIS)).

Perché una funzione e non `values * ~y_mask`: dove il target manca `values` è NaN
(y - pred = NaN) e NaN * 0 è ancora NaN. Serve `where`, e il conteggio deve
contare solo i target validi. Funziona sia con tensori torch (loss, gradiente
compreso) sia con array NumPy (metriche), con la stessa logica.
"""

import numpy as np
import torch

from src.data.columns import N_INDICES, N_STEPS

# Assi di y / y_mask (B, 3, 3) e della previsione (B, 3, 3, Q).
BATCH_AXIS = 0
STEP_AXIS = 1
INDEX_AXIS = 2
QUANTILE_AXIS = 3   # solo nella previsione e in valori calcolati per quantile


def masked_mean(values, y_mask, dim=None, empty=float("nan")):
    """Media di `values` sui soli target validi (y_mask False).

    values: (B, 3, 3) oppure (B, 3, 3, Q), tensore torch o array NumPy; i valori nei
        target mancanti possono essere qualsiasi cosa (anche NaN): sono ignorati.
    y_mask: (B, 3, 3) bool, True = target mancante, dello stesso tipo (torch / NumPy).
        Con values (B, 3, 3, Q) la stessa maschera vale per tutti i quantili.
    dim: assi da ridurre (int o tupla, come in torch/NumPy); None = tutti -> scalare.
        Es. dim=(BATCH_AXIS, STEP_AXIS) su (B, 3, 3) dà una media per indice, forma (3,).
    empty: valore dei gruppi senza nessun target valido. NaN di default (la metrica
        non è definita); la loss passa 0.0 così un batch tutto mancante non dà NaN.

    Solleva ValueError se le forme non tornano o se `values` è NaN in un target
    valido (sarebbe un NaN che entra in silenzio nella media).
    """
    valid = _valid_like(values, y_mask)
    is_torch = torch.is_tensor(values)
    where, isnan = (torch.where, torch.isnan) if is_torch else (np.where, np.isnan)
    if bool((isnan(values) & valid).any()):
        raise ValueError("values è NaN in un target valido: la previsione o il target "
                         "contiene NaN non segnati da y_mask")
    zero = torch.zeros((), dtype=values.dtype, device=values.device) if is_torch else 0.0
    total = _sum(where(valid, values, zero), dim)
    count = _sum(valid.to(values.dtype) if is_torch else valid.astype(values.dtype), dim)
    mean = total / (count.clamp(min=1) if is_torch else np.maximum(count, 1))
    return where(count > 0, mean, torch.full_like(mean, empty) if is_torch else empty)


def _valid_like(values, y_mask):
    """Maschera dei target validi (~y_mask), allargata alla forma di values."""
    if torch.is_tensor(values) != torch.is_tensor(y_mask):
        raise ValueError("values e y_mask devono essere entrambi tensori torch o entrambi "
                         "array NumPy (usare torch.from_numpy o .numpy())")
    if y_mask.dtype not in (torch.bool, np.bool_):
        raise ValueError(f"y_mask deve essere bool (True = mancante), è {y_mask.dtype}")
    if tuple(y_mask.shape[1:]) != (N_STEPS, N_INDICES):
        raise ValueError(f"y_mask {tuple(y_mask.shape)}, attesa (B, {N_STEPS}, {N_INDICES})")
    if tuple(values.shape[:y_mask.ndim]) != tuple(y_mask.shape) or values.ndim > y_mask.ndim + 1:
        raise ValueError(f"values {tuple(values.shape)} non compatibile con y_mask "
                         f"{tuple(y_mask.shape)}: attesa (B, 3, 3) oppure (B, 3, 3, Q)")
    valid = ~y_mask
    if values.ndim == y_mask.ndim:
        return valid
    # Asse dei quantili: la maschera si allarga a TUTTA la forma di values (non solo
    # con un asse di lunghezza 1), così il conteggio conta target x Q quando la media
    # riduce anche l'asse Q.
    valid = valid[..., None]
    return valid.expand(values.shape) if torch.is_tensor(valid) else np.broadcast_to(valid, values.shape)


def _sum(x, dim):
    """Somma sugli assi dim (None = tutti) con la stessa sintassi per torch e NumPy."""
    if torch.is_tensor(x):
        return x.sum() if dim is None else x.sum(dim=dim)
    return x.sum(axis=dim)
