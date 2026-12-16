"""Dataset PyTorch delle finestre e DataLoader.

`WindowDataset` dà al modello le finestre di uno split (o di una parte della
validation) nel formato riempito e normalizzato:
1. feature e target normalizzati con lo Scaler di scaler.json di TRAIN (src/data/scaler.py);
2. NaN in input riempiti con 0 (= media di train), solo le colonne del modello (senza
   wind e day_of_year), più le colonne di maschera.
Tutti i passi sono in `window_sample` (src/data/batch.py): qui si sceglie solo QUALI
finestre usare. I target mancanti restano NaN con y_mask.

Uso:

    scaler = Scaler.from_json(load_scaler(data_dir))
    labels = load_validation_labels(data_dir, "splits/validation.json")
    train_ds = WindowDataset(data_dir, "train", scaler, part="train", labels=labels)
    val_ds = WindowDataset(data_dir, "train", scaler, part=VALIDATION, labels=labels)
    loader = make_loader(train_ds, batch_size=256, shuffle=True)
    for batch in loader:      # Batch (src/data/batch.py), x_hist (B, T_h, 27), y (B, 3, 3)
        ...

Le aree si caricano tutte in memoria all'avvio (circa 1 GB per train, solo gli array
che servono); ogni finestra si prepara quando viene chiesta, quindi la memoria non
cresce e i worker del DataLoader possono lavorare in parallelo.
"""

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.batch import collate_windows, select_sample_arrays, window_sample
from src.data.files import DATASET_SPLITS, list_areas, load_area
from src.data.validation import PARTS, TRAIN, VAL_CUBI, VAL_ZONE

VALIDATION = "validation"   # val-zone + val-cubi: tutta la validation ricavata da train

# Parte richiesta -> etichette (load_validation_labels) delle finestre da tenere.
_PART_LABELS = {TRAIN: {TRAIN}, VAL_ZONE: {VAL_ZONE}, VAL_CUBI: {VAL_CUBI},
                VALIDATION: {VAL_ZONE, VAL_CUBI}}


class WindowDataset(Dataset):
    """Finestre di uno split, una per indice.

    split: uno di DATASET_SPLITS ("train", "id", "ood-s", "ood-t", "train-escluse", cioè
        le aree di train fuori dalla lista dei docenti, usate solo per la calibrazione, oppure
        "esterno", una cartella qualsiasi nello stesso formato: allora data_dir è la cartella).
    scaler: Scaler di train (Scaler.from_json(load_scaler(data_dir))), per TUTTI gli split:
        campioni normalizzati e riempiti, il formato del modello. Con None i campioni
        sono grezzi, in scala originale con i NaN (baseline e analisi).
    part: solo per train, quale parte tenere: "train" (per allenare), "val-zone",
        "val-cubi", "validation" (le due insieme) oppure None (tutto train, per analisi).
    labels: etichette della validation (load_validation_labels), obbligatorie per train,
        così ogni finestra sa a quale parte appartiene (meta["part"]).
    allow_missing_targets: se True (vietato su train), accetta aree senza target,
        target_mask e target_timestamps (per prevedere su test senza target).
    fill_table: solo con scaler, riempimento del meteo con la media del mese (fill_table_for di
        src/data/weather_fill.py). None = media unica di train, il default.
    """

    def __init__(self, data_dir, split, scaler, part=None, labels=None,
                 allow_missing_targets=False, fill_table=None):
        _check_args(split, part, labels, allow_missing_targets)
        if fill_table is not None and scaler is None:
            raise ValueError("fill_table vale solo per i campioni normalizzati: passare anche lo scaler di train")
        self.split, self.scaler, self.fill_table = split, scaler, fill_table
        self.allow_missing_targets = allow_missing_targets
        keep = _parts_to_keep(split, part)
        self._areas = {}    # area -> (array che servono, metadati)
        self._index = []    # finestra k -> (area, indice nell'area, parte)
        for area in list_areas(data_dir, split):
            arrays, meta = load_area(data_dir, split, area)
            selected = select_sample_arrays(arrays, area, split, allow_missing_targets)
            parts = _area_parts(split, area, labels, len(selected["future_target_positions"]))
            chosen = [(area, i, p) for i, p in enumerate(parts) if p in keep]
            if chosen:
                self._areas[area] = (selected, meta)
                self._index.extend(chosen)
        if not self._index:
            raise ValueError(f"nessuna finestra per split={split}, part={part}")

    @property
    def windows(self):
        """(area, indice nell'area, parte) di ogni finestra, nell'ordine del dataset.
        Serve per ritrovare una finestra nei file senza preparare il campione."""
        return list(self._index)

    def __len__(self):
        return len(self._index)

    def __getitem__(self, k):
        area, i, part = self._index[k]
        arrays, meta = self._areas[area]
        return window_sample(arrays, meta, i, self.split, part, scaler=self.scaler,
                             allow_missing_targets=self.allow_missing_targets, fill_table=self.fill_table)


def make_loader(dataset, batch_size, shuffle, num_workers=0, seed=None):
    """DataLoader che unisce i campioni in un Batch (collate_windows).

    shuffle=True per il training, False per validation e valutazione (ordine fisso).
    seed: se dato, l'ordine del mescolamento è ripetibile indipendentemente dal resto.
    """
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collate_windows, generator=generator)


def _check_args(split, part, labels, allow_missing_targets):
    """Errori d'uso con un messaggio che dice cosa passare."""
    if split not in DATASET_SPLITS:
        raise ValueError(f"split '{split}' sconosciuto, scegli tra {DATASET_SPLITS}")
    if split != TRAIN and part is not None:
        raise ValueError(f"part='{part}' vale solo per train: {split} si usa tutto")
    if split == TRAIN and labels is None:
        raise ValueError("per train servono le etichette della validation: "
                         "labels=load_validation_labels(data_dir, 'splits/validation.json')")
    if split == TRAIN and allow_missing_targets:
        raise ValueError("allow_missing_targets=True non è permesso su train: per allenare servono i target veri")
    if part is not None and part not in _PART_LABELS:
        raise ValueError(f"part '{part}' sconosciuta, scegli tra {list(_PART_LABELS)} o None")


def _parts_to_keep(split, part):
    """Etichette delle finestre da tenere: lo split stesso fuori da train, le parti richieste in train."""
    if split != TRAIN:
        return {split}
    return set(PARTS) if part is None else _PART_LABELS[part]


def _area_parts(split, area, labels, n_windows):
    """Parte di ogni finestra dell'area: etichette della validation per train, lo split altrimenti."""
    if split != TRAIN:
        return [split] * n_windows
    parts = labels[area]
    if len(parts) != n_windows:
        raise ValueError(f"{area}: {len(parts)} etichette della validation per {n_windows} finestre; "
                         "rigenera la validation con `valsplit --save`")
    return list(parts)
