"""Validation ricavata da train e suo file versionato, comando `valsplit`.

Senza `save`: ricalcola la divisione e controlla che sia uguale al file salvato.
Con `save`: ricalcola la divisione e la scrive nel file. In entrambi i casi stampa
i conteggi per parte e per clima.
"""

from src.data import (VAL_ZONE, load_train_records, load_validation, save_validation,
                      validation_labels, validation_split, validation_summary)


def run_valsplit(data_dir, path, seed, params, save, shown_path=None):
    """Ricalcola la validation e la salva (save=True) o la confronta con il file.

    params: parametri della divisione (config.yaml, data.validation);
    shown_path: percorso da stampare (di default `path`).
    """
    shown_path = shown_path or path
    records = load_train_records(data_dir)
    labels = validation_split(records, seed=seed, **params)
    s = validation_summary(records, labels)  # controlla anche che i minicubi non si incrocino

    if save:
        save_validation(path, records, labels, seed, params)
        print(f"Validation salvata in {shown_path}\n")
    elif path.exists():
        saved = validation_labels(records, load_validation(path))  # controlla anche i conteggi
        same = all((saved[a] == labels[a]).all() for a in records)
        print(f"Confronto con {shown_path}: " + ("uguale al file salvato\n" if same else
              "DIVERSO dal file salvato: il codice usa il file; rigenera con --save solo se voluto\n"))
    else:
        print(f"{shown_path} non esiste ancora: crealo con --save\n")
    _report(s, seed)


def _report(s, seed):
    """Stampa finestre, minicubi e tile per parte, finestre per clima, tile di val-zone."""
    total = sum(p["n"] for p in s.values())
    print(f"Validation da train (seed {seed}); nessun minicubo in comune tra le parti")
    print(f"  {'parte':8s} {'finestre':>9s} {'quota':>6s} {'minicubi':>8s} {'tile':>4s}")
    for part, p in s.items():
        print(f"  {part:8s} {p['n']:9d} {p['n'] / total:6.1%} {len(p['cubes']):8d} {len(p['tiles']):4d}")

    print("\nFinestre per clima di Köppen")
    climates = sorted(set().union(*(p["climates"] for p in s.values())))
    print(f"  {'clima':8s} " + " ".join(f"{part:>9s}" for part in s))
    for c in climates:
        print(f"  {c:8s} " + " ".join(f"{s[part]['climates'][c]:9d}" for part in s))
    print(f"\nTile in val-zone: {', '.join(sorted(s[VAL_ZONE]['tiles']))}")
