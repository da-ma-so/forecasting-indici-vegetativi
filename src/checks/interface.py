"""Controllo dell'interfaccia dati su tutte le finestre (comando `interfaccia`).

Ogni area è divisa in batch; su ognuno gira check_batch. Per train la parte della
validation (train / val-zone / val-cubi) si legge dal file versionato.
"""

import torch

from src.data import TRAIN, check_batch, collate_windows, list_areas, load_area, window_sample


def check_interface(data_dir, splits, batch_size, fill=None, labels=None):
    """Costruisce tutti i batch degli split indicati e li controlla.

    fill: valori di riempimento (formato riempito) oppure None (formato grezzo);
    labels: etichette della validation per train (load_validation_labels), se train è tra gli split.
    Stampa le forme del primo batch di ogni split e un riepilogo per split.
    """
    for split in splits:
        n, n_batches, t_h, t_f = 0, 0, 0, 0
        for area in list_areas(data_dir, split):
            arrays, meta = load_area(data_dir, split, area)
            idx = range(len(arrays["target"]))
            for start in range(0, len(idx), batch_size):
                samples = [window_sample(arrays, meta, i, split,
                                         labels[area][i] if split == TRAIN else None, fill)
                           for i in idx[start:start + batch_size]]
                batch = collate_windows(samples)
                check_batch(batch)
                if n_batches == 0:
                    print_batch_shapes(batch, f"{split}, area {area}")
                n += len(samples)
                n_batches += 1
                t_h, t_f = max(t_h, int(batch.hist_len.max())), max(t_f, int(batch.fut_len.max()))
        print(f"{split}: {n} finestre in {n_batches} batch, controlli ok; "
              f"storia fino a {t_h} giorni, futuro fino a {t_f}\n")


def print_batch_shapes(batch, title):
    """Forma e tipo di ogni tensore di un batch di esempio, poi gli altri campi
    (normalized, chiavi di meta). Usata anche dal controllo del dataloader."""
    print(f"Esempio di batch ({title}):")
    for k, v in batch.__dict__.items():
        if torch.is_tensor(v):
            print(f"  {k:10s} {str(tuple(v.shape)):16s} {v.dtype}")
    print(f"  normalized {batch.normalized}")
    print(f"  meta       {list(batch.meta)}")
