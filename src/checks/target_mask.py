"""Controllo della maschera dei target sui dati veri (comando `maschera`).

Verifica `masked_mean` (src/data/targets.py), la funzione con cui loss e metriche
escludono i target mancanti, sui file di ogni split: quanti target mancano e, togliendo
apposta una parte dei target di un'area, masked_mean coincide con la media calcolata a
parte sui soli validi.
I casi calcolati a mano (media totale, per indice, con l'asse dei quantili, gruppi vuoti,
torch contro NumPy, gradiente, errori d'uso) sono in tests/test_targets.py e
tests/test_losses.py: si lanciano senza dati con `python -m src.main test`.
"""

import numpy as np
import torch

from src.data import INDEX_NAMES, list_areas, load_area
from src.data.targets import BATCH_AXIS, STEP_AXIS, masked_mean

TOLERANCE = 1e-6        # differenza massima ammessa tra due calcoli della stessa media
INJECTED_FRACTION = 0.2  # quota di target tolti apposta nel controllo sui dati veri


def check_target_mask(data_dir, splits, seed):
    """Controlla ogni split e stampa l'esito; solleva AssertionError al primo che fallisce."""
    print("Maschera dei target sui dati veri (casi a mano: python -m src.main test):")
    for split in splits:
        _check_split(data_dir, split, seed)


# --- Dati veri ----------------------------------------------------------------------

def _check_split(data_dir, split, seed):
    """Conta i target mancanti dello split e confronta masked_mean con un calcolo a parte."""
    areas = list_areas(data_dir, split)
    n_targets, n_missing = 0, 0
    for area in areas:
        arrays, _ = load_area(data_dir, split, area)
        mask = np.asarray(arrays["target_mask"], dtype=bool)
        assert np.array_equal(mask, np.isnan(arrays["target"])), f"{area}: target_mask diversa da isnan"
        n_targets, n_missing = n_targets + mask.size, n_missing + int(mask.sum())
    print(f"   {split}: {n_missing} target mancanti su {n_targets} ({n_missing / n_targets:.2%})")

    # Prima area dello split: si tolgono apposta INJECTED_FRACTION dei target.
    arrays, _ = load_area(data_dir, split, areas[0])
    y = np.asarray(arrays["target"], dtype=np.float32).copy()
    rng = np.random.default_rng(seed)
    y[rng.random(y.shape) < INJECTED_FRACTION] = np.nan
    y_mask = np.isnan(y)
    errors = np.abs(y - np.nanmean(y, axis=0))                    # una "metrica" qualsiasi, NaN dove manca
    expected = [errors[:, :, k][~y_mask[:, :, k]].mean() for k in range(len(INDEX_NAMES))]
    got = masked_mean(errors, y_mask, dim=(BATCH_AXIS, STEP_AXIS))
    _assert_close(got, expected, f"{split}: media per indice con target tolti")
    got_t = masked_mean(torch.from_numpy(errors), torch.from_numpy(y_mask), dim=(BATCH_AXIS, STEP_AXIS))
    _assert_close(got_t.numpy(), expected, f"{split}: media per indice in torch")
    print(f"   {split}: area {areas[0]}, {int(y_mask.sum())} target tolti su {y.size}, "
          f"media per indice uguale al calcolo a parte: ok")


def _assert_close(got, expected, what):
    got, expected = np.asarray(got, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert got.shape == expected.shape, f"{what}: forma {got.shape}, attesa {expected.shape}"
    assert np.allclose(got, expected, atol=TOLERANCE, rtol=TOLERANCE, equal_nan=True), \
        f"{what}: {got}, atteso {expected}"
