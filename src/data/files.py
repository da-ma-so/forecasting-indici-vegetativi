"""Lettura dei file degli split.

Struttura dei dati (una coppia di file per area geografica, in ogni split):
- <area>.npz: array per finestra. history/future (e maschere, rumore, timestamp)
  sono array di oggetti perché la lunghezza in giorni varia da finestra a finestra;
  ogni elemento ha forma (giorni, 21). target e target_mask hanno forma (N, 3, 3).
- <area>.json: nomi delle 21 feature e dei 3 target, parametri delle finestre
  e metadata_records (una voce per finestra).
- scaler.json: statistiche per la normalizzazione. Si usa SEMPRE quello di train.

Train filtrato: di train si usano solo le aree della lista dei docenti
(TRAIN_AREAS_FILE, aree con almeno il 60% di terreno coltivabile). Il filtro sta in
`list_areas`, l'unico punto da cui passa ogni lettura di train: dataset, validation,
baseline e analisi vedono tutti lo stesso train. id, ood-s e ood-t non si filtrano.

Aree escluse (EXCLUDED_TRAIN): le aree di train che NON sono nella lista. Non servono mai
per allenare né per scegliere il modello: sono dati di train non filtrati, simili ai test
(che non sono filtrati), e servono solo a tarare e verificare la calibrazione degli
intervalli (src/evaluation/calibration.py).

Cartella esterna (EXTERNAL): una cartella qualsiasi con lo stesso formato degli split (un .npz e
un .json per area), per esempio il test nascosto dei docenti, che ha un nome di cartella che il
codice non conosce. Per questo "split" la cartella dei dati è la cartella stessa: si passa
`data_dir=<cartella>` e `split=EXTERNAL`, e tutto il resto (aree, lettura, dataset) resta uguale.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

# Nome usato nel codice -> cartella su disco. "id" su disco si chiama "val".
SPLIT_DIRS = {
    "train": "train_multi_output_clear_sky",
    "id": "val_chopped_multi_output_clear_sky",
    "ood-s": "ood-s_chopped_multi_output_clear_sky",
    "ood-t": "ood-t_chopped_multi_output_clear_sky",
}
SPLITS = list(SPLIT_DIRS)  # train, id, ood-s, ood-t
EXCLUDED_TRAIN = "train-escluse"   # aree di train fuori dalla lista dei docenti: solo per la calibrazione
EXTERNAL = "esterno"   # cartella qualsiasi nel formato degli split (es. il test nascosto): data_dir è la cartella
DATASET_SPLITS = SPLITS + [EXCLUDED_TRAIN, EXTERNAL]   # tutto ciò da cui si può costruire un dataset
TARGET_KEYS = ("target", "target_mask")   # chiavi dei target in ogni .npz (possono mancare in un test)


def split_dir(data_dir, split):
    """Cartella su disco di uno split. Le aree escluse stanno nella cartella di train; per
    EXTERNAL la cartella è data_dir stessa."""
    if split == EXTERNAL:
        return Path(data_dir)
    if split == EXCLUDED_TRAIN:
        split = "train"
    if split not in SPLIT_DIRS:
        raise ValueError(f"Split sconosciuto '{split}', scegli tra {DATASET_SPLITS}")
    return Path(data_dir) / SPLIT_DIRS[split]


# Lista delle aree di train dei docenti (allegato dell'email del 4 dicembre), versionata
# senza modifiche. Non sta in config.yaml di proposito: fa parte della definizione dei dati
# (come SPLIT_DIRS), non è un parametro da provare, e un override non deve poter riportare
# il training sulle 84 aree.
TRAIN_AREAS_FILE = Path(__file__).resolve().parents[2] / "splits" / "train_tiles_crop60.txt"
COMMENT = "#"   # nella lista, le righe che iniziano così sono commenti


def read_area_list(path):
    """Aree elencate in un file di testo, una per riga, nell'ordine del file.

    Le righe vuote e quelle che iniziano con "#" si ignorano. Si ferma se il file
    è vuoto o se un'area compare due volte (segno di un file copiato male).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: è la lista delle aree di train dei docenti")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    areas = [line for line in lines if line and not line.startswith(COMMENT)]
    if not areas:
        raise ValueError(f"{path}: nessuna area nella lista")
    repeated = sorted({a for a in areas if areas.count(a) > 1})
    if repeated:
        raise ValueError(f"{path}: aree ripetute {repeated}")
    return areas


@lru_cache(maxsize=None)
def train_areas():
    """Insieme delle aree di train da usare (lista dei docenti), letto una volta sola."""
    return frozenset(read_area_list(TRAIN_AREAS_FILE))


def filter_train_areas(found, keep):
    """Aree di train da usare: quelle di `found` (su disco) che stanno in `keep` (lista).

    Si ferma se un'area della lista non è su disco: vorrebbe dire dati incompleti o
    una lista sbagliata, e il train sarebbe più piccolo senza nessun avviso.
    """
    missing = sorted(set(keep) - set(found))
    if missing:
        raise ValueError(f"aree della lista di train non trovate nei dati: {missing}. "
                         f"Controlla la cartella di train o {TRAIN_AREAS_FILE.name}")
    return [area for area in found if area in keep]


def excluded_train_areas(found, keep):
    """Aree di train escluse dal filtro: quelle di `found` (su disco) che NON stanno in `keep`.

    Fa lo stesso controllo di filter_train_areas (ogni area della lista deve essere su disco),
    così le aree escluse sono sempre esattamente il complemento del train usato per allenare.
    """
    kept = set(filter_train_areas(found, keep))
    return [area for area in found if area not in kept]


def list_areas(data_dir, split):
    """Nomi delle aree di uno split (es. "36.25"), in ordine.

    Per train solo quelle della lista dei docenti (filter_train_areas); per
    EXCLUDED_TRAIN solo quelle fuori dalla lista (excluded_train_areas).
    """
    folder = split_dir(data_dir, split)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} non esiste o non è una cartella (split {split})")
    found = sorted(p.stem for p in folder.glob("*.npz"))
    if split == "train":
        return filter_train_areas(found, train_areas())
    if split == EXCLUDED_TRAIN:
        return excluded_train_areas(found, train_areas())
    return found


def load_area(data_dir, split, area):
    """Carica una singola area: restituisce (array dell'npz, metadati del json).

    allow_pickle=True serve per gli array di oggetti a lunghezza variabile.
    I file vengono dal materiale del corso, quindi sono considerati fidati.
    """
    d = split_dir(data_dir, split)
    with np.load(d / f"{area}.npz", allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    with open(d / f"{area}.json", encoding="utf-8") as f:
        meta = json.load(f)
    return arrays, meta


def has_targets(data_dir, split):
    """True se tutte le aree dello split hanno target e target_mask, False se nessuna li ha.

    Legge solo l'elenco delle chiavi di ogni .npz (veloce, senza caricare gli array). Si ferma
    se lo split è vuoto o se solo alcune aree hanno i target: in quel caso le metriche
    riguarderebbero una parte delle finestre senza nessun avviso.
    """
    areas = list_areas(data_dir, split)
    if not areas:
        raise FileNotFoundError(f"nessun file .npz in {split_dir(data_dir, split)}")
    with_targets = []
    for area in areas:
        with np.load(split_dir(data_dir, split) / f"{area}.npz", allow_pickle=True) as z:
            with_targets.append(all(k in z.files for k in TARGET_KEYS))
    if any(with_targets) and not all(with_targets):
        partial = [a for a, ok in zip(areas, with_targets) if not ok]
        raise ValueError(f"solo alcune aree hanno {list(TARGET_KEYS)}; mancano in {partial}")
    return all(with_targets)


def load_scaler(data_dir, split="train"):
    """Legge scaler.json (di default quello di train, l'unico da usare)."""
    with open(split_dir(data_dir, split) / "scaler.json", encoding="utf-8") as f:
        return json.load(f)


def load_train_records(data_dir):
    """Metadati delle finestre di train, area per area: {area: [record, ...]}.

    Legge solo i .json (veloce); l'ordine dei record è quello delle finestre nel .npz.
    """
    d = split_dir(data_dir, "train")
    out = {}
    for area in list_areas(data_dir, "train"):
        with open(d / f"{area}.json", encoding="utf-8") as f:
            out[area] = json.load(f)["metadata_records"]
    return out
