"""Ensemble di reti: media delle previsioni salvate di più modelli (comando `ensemble`).

Perché: reti uguali allenate con seed diversi sbagliano in modo in parte indipendente, quindi
la media delle loro previsioni ha di solito un errore più basso di ciascuna e quantili più
stabili. Il tuning allena già il vincitore con 3 seed: la media non richiede nessun training.

Come: per ogni insieme (validation, id, ood-s, ood-t) si leggono i file
predictions/<membro>/<insieme>.npz (formato di docs/formato-previsioni.md) e si fa la media
di `pred` elemento per elemento; tutto il resto del file (target, maschere, aree, date,
persistenza) deve essere identico in tutti i membri, altrimenti le previsioni non
riguarderebbero le stesse finestre nello stesso ordine.

I quantili restano ordinati: se in ogni membro q0.1 <= q0.5 <= q0.9, anche le medie lo sono
(la media di numeri più piccoli è più piccola). Il controllo del formato lo verifica comunque.
"""

from pathlib import Path

import numpy as np

from src.evaluation.predictions import PREDICTION_KEYS, check_predictions, load_predictions

PRED_KEY = "pred"
MIN_MEMBERS = 2


def average_predictions(members, names=None):
    """Media di `pred` su più file di previsioni già letti (load_predictions).

    members: lista di dizionari nel formato delle previsioni, sulle stesse finestre.
    names: nomi dei membri, solo per i messaggi di errore.
    Restituisce un nuovo dizionario: le chiavi del primo membro, con `pred` = media.
    """
    names = names or [f"membro {i + 1}" for i in range(len(members))]
    if len(members) < MIN_MEMBERS:
        raise ValueError(f"un ensemble vuole almeno {MIN_MEMBERS} modelli, ne sono dati {len(members)}")
    first = members[0]
    for name, member in zip(names[1:], members[1:]):
        for key in PREDICTION_KEYS:
            if key != PRED_KEY and not _same(first[key], member[key]):
                raise ValueError(f"{name}: '{key}' diverso da {names[0]}: i modelli non hanno le stesse "
                                 "finestre nello stesso ordine (rivaluta i checkpoint sugli stessi insiemi)")
    out = dict(first)
    out[PRED_KEY] = np.mean([m[PRED_KEY] for m in members], axis=0).astype(np.float32)
    check_predictions(out, name="ensemble")
    return out


def run_ensemble(members, name, predictions_dir):
    """Comando `ensemble`: salva predictions/<name>/<insieme>.npz per ogni insieme presente in
    tutti i membri. members: cartelle relative a predictions_dir (es. tuning/config-07-seed42).
    Restituisce la lista degli insiemi salvati."""
    predictions_dir = Path(predictions_dir)
    if name in members:
        raise ValueError(f"il nome dell'ensemble '{name}' coincide con un membro: scegline un altro")
    set_names = _common_sets([predictions_dir / m for m in members])
    if not set_names:
        raise FileNotFoundError(f"nessun insieme in comune tra {members}: valuta i checkpoint con "
                                "`python -m src.main evaluate` sugli stessi insiemi")
    for set_name in set_names:
        data = average_predictions([load_predictions(predictions_dir / m / f"{set_name}.npz") for m in members],
                                   members)
        out_path = predictions_dir / name / f"{set_name}.npz"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **data)
        print(f"{name} su {set_name}: media di {len(members)} modelli, {len(data[PRED_KEY])} finestre")
    return set_names


def _common_sets(member_dirs):
    """Insiemi (nomi dei file .npz) presenti in tutte le cartelle, in ordine alfabetico."""
    sets = [{p.stem for p in Path(d).glob("*.npz")} for d in member_dirs]
    return sorted(set.intersection(*sets)) if sets else []


def _same(a, b):
    """Uguaglianza esatta di due array, con NaN uguale a NaN (target mancanti)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)
