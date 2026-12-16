"""Validation ricavata da train e suo file versionato."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.files import load_train_records

# --- Regola della divisione ------------------------------------------
#
# Regola (opzione C, confermata sul train filtrato alle 31
# aree dei docenti, che usano anche loro il 20%): circa 80% train, 20% validation,
# con la validation fatta di due parti, e ogni minicubo sempre tutto da una parte:
# - val-zone (~10%): tile intere (= aree, quadrati di ~110 km) mai viste in train,
#   come ood-s. Per ogni clima di Köppen con almeno `min_tiles_per_climate` tile si
#   estraggono a caso tile non troppo grandi (<= `max_tile_windows` finestre) e se ne
#   tiene una solo se avvicina il clima a `zone_frac` delle sue finestre. Ogni tile
#   ha un solo clima, quindi così la validation copre i climi in proporzione.
# - val-cubi (~10%): nelle tile rimaste, minicubi interi (campi di 2,56 km) mai visti
#   in train, come id/ood-t. In ogni tile si estraggono minicubi a caso finché la
#   tile ha in val-cubi circa `cubi_frac` delle finestre totali (in proporzione).
# Le finestre non si dividono a caso: quasi l'80% si sovrappone nel tempo a un'altra
# finestra dello stesso minicubo, quindi la validation sarebbe troppo ottimistica.
# Gli iperparametri (learning rate, dimensione, dropout, ...) si scelgono sui risultati
# di val-zone, perché conta soprattutto generalizzare a regioni nuove (slide 5);
# val-cubi si riporta come controllo.

TRAIN, VAL_ZONE, VAL_CUBI = "train", "val-zone", "val-cubi"
PARTS = (TRAIN, VAL_ZONE, VAL_CUBI)  # le tre parti di train, in quest'ordine
UNKNOWN_CLIMATE = "unknown"   # classe di Köppen mancante (sempre così in ood-s)


def _add_if_closer(rng, groups, sizes, target):
    """Scorre i gruppi in ordine casuale e tiene un gruppo solo se il totale
    tenuto si avvicina a `target` (in finestre). Restituisce i gruppi tenuti."""
    chosen, total = [], 0
    for g in rng.permutation(groups):
        if abs(total + sizes[g] - target) < abs(total - target):
            chosen.append(g)
            total += sizes[g]
    return chosen


def validation_split(records, seed=42, zone_frac=0.10, cubi_frac=0.10,
                     max_tile_windows=2000, min_tiles_per_climate=3):
    """Assegna ogni finestra di train a "train", "val-zone" o "val-cubi".

    records: output di load_train_records. Restituisce {area: array di etichette},
    una per finestra, nello stesso ordine delle finestre del .npz.
    Con lo stesso seed e gli stessi dati il risultato è sempre lo stesso.
    """
    rng = np.random.default_rng(seed)
    tile_size = {a: len(r) for a, r in records.items()}
    climate = {a: r[0]["climate"] for a, r in records.items()}
    total = sum(tile_size.values())

    # 1) val-zone: tile intere, clima per clima
    zone_tiles = set()
    for clim in sorted(set(climate.values())):
        tiles = sorted(a for a in records if climate[a] == clim)
        if clim == UNKNOWN_CLIMATE or len(tiles) < min_tiles_per_climate:
            continue  # troppe poche tile: tutte restano per train e val-cubi
        eligible = [a for a in tiles if tile_size[a] <= max_tile_windows]
        target = zone_frac * sum(tile_size[a] for a in tiles)
        zone_tiles.update(_add_if_closer(rng, eligible, tile_size, target))

    # 2) val-cubi: minicubi interi nelle tile rimaste. La quota per tile è scelta
    #    in modo che val-cubi sia circa cubi_frac di tutto train.
    rest = total - sum(tile_size[a] for a in zone_tiles)
    frac_in_rest = cubi_frac * total / rest
    labels = {}
    for area in sorted(records):
        recs = records[area]
        if area in zone_tiles:
            labels[area] = np.full(len(recs), VAL_ZONE, dtype=object)
            continue
        cube_size = Counter(r["csv"] for r in recs)
        cubes = sorted(cube_size)
        val_cubes = set(_add_if_closer(rng, cubes, cube_size, frac_in_rest * len(recs)))
        labels[area] = np.array([VAL_CUBI if r["csv"] in val_cubes else TRAIN for r in recs],
                                dtype=object)
    return labels


def validation_summary(records, labels):
    """Conteggi per parte (finestre, minicubi, tile, climi) e controlli di separazione.

    Solleva un errore se un minicubo sta in più parti o se una tile di val-zone
    compare anche in train o val-cubi.
    """
    s = {p: {"n": 0, "cubes": set(), "tiles": set(), "climates": Counter()} for p in PARTS}
    for area, recs in records.items():
        for r, lab in zip(recs, labels[area]):
            s[lab]["n"] += 1
            s[lab]["cubes"].add(r["csv"])
            s[lab]["tiles"].add(area)
            s[lab]["climates"][r["climate"]] += 1

    for i, a in enumerate(PARTS):
        for b in PARTS[i + 1:]:
            if s[a]["cubes"] & s[b]["cubes"]:
                raise AssertionError(f"Minicubi in comune tra {a} e {b}")
    if s[VAL_ZONE]["tiles"] & (s[TRAIN]["tiles"] | s[VAL_CUBI]["tiles"]):
        raise AssertionError("Una tile di val-zone compare anche in train o val-cubi")
    return s


# --- File versionato della validation ----------------------------
#
# La divisione calcolata da validation_split si salva UNA volta in un file JSON
# nella repo (splits/validation.json). Da lì in poi il codice legge il file, così
# tutto il gruppo usa la stessa validation anche se cambiano codice, seed o versioni
# delle librerie. Si rigenera solo con `python -m src.main valsplit --save`.
#
# Il file elenca le tile di val-zone e i minicubi di val-cubi; tutto il resto è train.
# La chiave è il nome del minicubo (campo "csv" dei metadati), non la posizione della
# finestra nel .npz: il file resta valido anche se l'ordine o il numero delle finestre
# cambia (per esempio se i docenti ci fanno togliere finestre da train).

VALIDATION_FORMAT = 1  # versione del formato del file


def save_validation(path, records, labels, seed, params):
    """Scrive la validation su file JSON (liste ordinate: stesso input -> stesso file)."""
    s = validation_summary(records, labels)  # controlla anche le sovrapposizioni
    data = {
        "format": VALIDATION_FORMAT,
        "descrizione": "Validation ricavata da train. "
                       "val-zone = tile intere; val-cubi = minicubi interi; il resto è train.",
        "seed": seed,
        "params": params,
        "counts": {part: {"finestre": p["n"], "minicubi": len(p["cubes"]), "tile": len(p["tiles"])}
                   for part, p in s.items()},
        "val_zone_tiles": sorted(s[VAL_ZONE]["tiles"]),
        "val_cubi_minicubes": sorted(s[VAL_CUBI]["cubes"]),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return data


def load_validation(path):
    """Legge il file della validation (output di save_validation)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: crealo con `python -m src.main valsplit --save`")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != VALIDATION_FORMAT:
        raise ValueError(f"{path}: formato {data.get('format')}, atteso {VALIDATION_FORMAT}")
    # insiemi per la ricerca veloce (non vengono salvati)
    data["_zone_set"] = set(data["val_zone_tiles"])
    data["_cubi_set"] = set(data["val_cubi_minicubes"])
    return data


def validation_part(area, csv, valfile):
    """Parte di una finestra di train ("train", "val-zone" o "val-cubi").

    area: nome dell'area (tile); csv: minicubo (record["csv"] o batch.meta["csv"]).
    valfile: output di load_validation.
    """
    if area in valfile["_zone_set"]:
        return VAL_ZONE
    return VAL_CUBI if csv in valfile["_cubi_set"] else TRAIN


def validation_labels(records, valfile):
    """Etichette per finestra ({area: array}, come validation_split) lette dal file.

    Controlla che il file corrisponda ai dati: ogni tile e minicubo del file esiste
    in train, i conteggi sono quelli salvati e nessun minicubo sta in due parti.
    Se un controllo fallisce solleva un errore invece di usare una validation diversa.
    """
    all_cubes = {r["csv"] for recs in records.values() for r in recs}
    missing_tiles = valfile["_zone_set"] - set(records)
    missing_cubes = valfile["_cubi_set"] - all_cubes
    if missing_tiles or missing_cubes:
        raise ValueError(f"Il file della validation non corrisponde ai dati: {len(missing_tiles)} tile "
                         f"e {len(missing_cubes)} minicubi non trovati in train")

    labels = {area: np.array([validation_part(area, r["csv"], valfile) for r in recs], dtype=object)
              for area, recs in records.items()}
    s = validation_summary(records, labels)  # sovrapposizioni
    for part, p in s.items():
        saved = valfile["counts"][part]
        now = {"finestre": p["n"], "minicubi": len(p["cubes"]), "tile": len(p["tiles"])}
        if now != saved:
            raise ValueError(f"{part}: conteggi {now} diversi da quelli salvati {saved}. "
                             "I dati sono cambiati? Rigenera con `valsplit --save`.")
    return labels


def load_validation_labels(data_dir, path):
    """Etichette per finestra di train lette dal file versionato: {area: array}.

    Scorciatoia per il caso più comune (interfaccia, analisi, dataset).
    """
    return validation_labels(load_train_records(data_dir), load_validation(path))
