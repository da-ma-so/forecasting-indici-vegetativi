"""Regola 2: si possono calibrare gli intervalli su val-zone? (comando `calibrazione`).

La regola 2 di docs/baseline.md dice di non tarare gli intervalli su val-zone. In una prima versione era
stata controllata solo sulla persistenza, solo sull'NDVI e con un fattore unico per tutti gli
step (src/exploration/gap.py, punto 6). Con la validation a 31 aree, però, la quantile
regression su val-zone è sopra l'80% allo step 1 e sotto allo step 3: un fattore unico
nasconderebbe proprio questo squilibrio. Questo comando ripete il controllo per ogni modello
dato, per indice e per step:

1. coverage 0.1-0.9 e fattore che la porta all'80%, per step e indice (e un fattore unico per
   indice, come nella prima versione), su val-zone, val-cubi, validation e, solo per descrivere, sui test;
2. calibrazione per step tarata su val-zone (un fattore per step e indice) applicata agli altri
   insiemi: val-cubi decide, i test descrivono.

Criterio fissato prima dei numeri (deciso con Sofia): la calibrazione per step si
accetta per un indice solo se migliora il CRPS su val-cubi, che non è servito a tararla, con la
differenza appaiata e l'intervallo bootstrap al 95% sulle tile tutto sotto lo 0. Altrimenti la
regola 2 resta confermata. id, ood-s e ood-t non entrano nella decisione: servono solo a vedere
se un fattore tarato su val-zone si trasferisce (lo stesso uso della prima versione).

"Allargare l'intervallo di un fattore f" vuol dire spostare ogni quantile attorno alla mediana:
q' = mediana + f x (q - mediana). La mediana, e quindi MAE e MASE, non cambia; con f > 0
l'ordine dei quantili resta lo stesso. Vale per qualsiasi modello salvato nel formato di docs/formato-previsioni.md.

Metriche di metrics.py dei docenti (src/evaluation/metrics.py). Non servono DATA/: bastano i file delle
previsioni in predictions/<modello>/<insieme>.npz.
"""

import json
from pathlib import Path

import numpy as np

from src.reporting.errors import markdown_table
from src.exploration.extra_features import paired_comparison
from src.exploration.gap import TEST_SPLITS, paired_tile_bootstrap
from src.models.baselines import EXCLUDED_SET
from src.data import INDEX_NAMES, N_INDICES, N_STEPS, VAL_CUBI, VAL_ZONE, VALIDATION
from src.evaluation.metrics import (crps_per_item, evaluate_predictions, excluded_targets, median_forecast,
                         nominal_coverage, write_table_csv)
from src.evaluation.predictions import check_predictions, load_predictions

FILE_SETS = (VALIDATION,) + TEST_SPLITS                     # file da leggere per ogni modello
REPORT_SETS = (VAL_ZONE, VAL_CUBI, VALIDATION) + TEST_SPLITS
TRANSFER_SETS = (VAL_CUBI,) + TEST_SPLITS                   # dove si applica il fattore di val-zone
DEFAULT_MODELS = ("persistence", "quantreg")
# Estremi della ricerca del fattore: 0.2 stringe l'intervallo a un quinto, 5 lo allarga di 5 volte.
FACTOR_LOW, FACTOR_HIGH = 0.2, 5.0
BISECTION_STEPS = 30      # (5 - 0.2) / 2^30: precisione molto sotto il millesimo


# --- Allargare l'intervallo -------------------------------------------------------------

def scale_interval(pred, quantiles, factor):
    """Sposta ogni quantile attorno alla mediana: q' = mediana + factor x (q - mediana).

    pred: (N, 3, 3, Q) = [finestra, step, indice, quantile], scala originale.
    factor: numero, oppure array che si espande a (3, 3) = [step, indice] (es. (3,) = un
    fattore per indice uguale per tutti gli step). Deve essere > 0, così l'ordine dei
    quantili resta lo stesso; factor = 1 restituisce pred invariato.
    Restituisce un array della stessa forma e tipo di pred.
    """
    factor = np.asarray(factor, dtype=np.float64)
    try:
        factor = np.broadcast_to(factor, (N_STEPS, N_INDICES))
    except ValueError:
        raise ValueError(f"factor {factor.shape}: atteso un numero o un array che si espande a "
                         f"({N_STEPS}, {N_INDICES}) = [step, indice]") from None
    if not np.all(np.isfinite(factor)) or (factor <= 0).any():
        raise ValueError(f"factor {factor.tolist()}: deve essere finito e > 0 (con 0 o meno l'intervallo "
                         "sparisce o si capovolge)")
    median = median_forecast(pred, quantiles)[..., None]
    return (median + factor[..., None] * (pred - median)).astype(pred.dtype)


def _coverage(data, factor, by_step):
    """Coverage dei docenti (3, 3) per step e indice, o (3,) per indice, con l'intervallo scalato."""
    pred = scale_interval(data["pred"], data["quantiles"], factor)
    return evaluate_predictions(pred, data["y"], data["y_mask"], None, data["quantiles"], by_step)["COVERAGE"]


def factor_for_coverage(data, target, by_step=True):
    """Fattore che porta la coverage 0.1-0.9 a `target`, cercato per bisezione.

    data: previsioni nel formato di docs/formato-previsioni.md (pred, quantiles, y, y_mask), già ristrette all'insieme.
    by_step=True: un fattore per step e indice, forma (3, 3); False: uno per indice, forma (3,),
    uguale per i 3 step. La coverage di ogni cella cresce con il suo fattore e non dipende da
    quello delle altre, quindi le celle si cercano tutte insieme.
    Si ferma se il target non si raggiunge tra FACTOR_LOW e FACTOR_HIGH.
    """
    shape = (N_STEPS, N_INDICES) if by_step else (N_INDICES,)
    low, high = np.full(shape, FACTOR_LOW), np.full(shape, FACTOR_HIGH)
    if (_coverage(data, high, by_step) < target).any() or (_coverage(data, low, by_step) > target).any():
        raise ValueError(f"coverage {target:.0%} non raggiungibile con fattori tra {FACTOR_LOW} e {FACTOR_HIGH}: "
                         "intervallo degenere (es. tutti i quantili uguali) o troppi pochi target")
    for _ in range(BISECTION_STEPS):
        mid = (low + high) / 2
        below = _coverage(data, mid, by_step) < target
        low, high = np.where(below, mid, low), np.where(below, high, mid)
    return (low + high) / 2


# --- Dati -------------------------------------------------------------------------------

def load_sets(predictions_dir, model):
    """{insieme: previsioni} per REPORT_SETS; val-zone e val-cubi si ritagliano da validation.npz."""
    files = {}
    for name in FILE_SETS:
        path = Path(predictions_dir) / model / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} non esiste: per una baseline lancia `python -m src.main baseline "
                                    f"{model}`, per un checkpoint `python -m src.main evaluate --checkpoint ... "
                                    f"--splits {' '.join(FILE_SETS)}`")
        files[name] = load_predictions(path)
    sets = {part: subset(files[VALIDATION], files[VALIDATION]["part"] == part) for part in (VAL_ZONE, VAL_CUBI)}
    return {name: sets.get(name, files.get(name)) for name in REPORT_SETS}


def subset(data, keep):
    """Le sole finestre con keep True (N,) di un file delle previsioni."""
    if not keep.any():
        raise ValueError("nessuna finestra selezionata: controlla la colonna 'part' del file")
    return {k: (v if k == "quantiles" else v[keep]) for k, v in data.items()}


# --- Tabelle ----------------------------------------------------------------------------

def factor_rows(model, sets, target):
    """Tabella 1: per insieme e indice, coverage per step e fattore per `target` (per step e unico)."""
    rows = []
    for name, data in sets.items():
        coverage = _coverage(data, 1.0, by_step=True)
        per_step = factor_for_coverage(data, target, by_step=True)
        single = factor_for_coverage(data, target, by_step=False)
        for k, index in enumerate(INDEX_NAMES):
            row = {"modello": model, "insieme": name, "indice": index}
            row.update({f"COVERAGE step {s + 1}": float(coverage[s, k]) for s in range(N_STEPS)})
            row.update({f"fattore step {s + 1}": float(per_step[s, k]) for s in range(N_STEPS)})
            row["fattore unico"] = float(single[k])
            rows.append(row)
    return rows


def transfer_rows(model, sets, validation, factor, seed):
    """Tabella 2: il fattore per step di val-zone (3, 3) applicato agli altri insiemi.

    Per ogni insieme e indice: coverage e CRPS prima e dopo. Su val-cubi anche la differenza
    appaiata del CRPS (dopo - prima) con l'intervallo bootstrap sulle tile e la decisione del
    criterio: "sì" solo se l'intervallo è tutto sotto lo 0.
    """
    calibrated = dict(validation, pred=scale_interval(validation["pred"], validation["quantiles"], factor))
    paired = paired_comparison(validation["pred"], calibrated["pred"], validation["y"], validation["y_mask"],
                               validation["quantiles"], validation["area"], validation["part"],
                               np.random.default_rng(seed))[VAL_CUBI]
    rows = []
    for name in TRANSFER_SETS:
        data = sets[name]
        before = evaluate_predictions(data["pred"], data["y"], data["y_mask"], None, data["quantiles"])
        after = evaluate_predictions(scale_interval(data["pred"], data["quantiles"], factor), data["y"],
                                     data["y_mask"], None, data["quantiles"])
        for k, index in enumerate(INDEX_NAMES):
            boot = paired["boot_crps"][k] if name == VAL_CUBI else None
            rows.append({
                "modello": model, "insieme": name, "indice": index,
                "COVERAGE prima": float(before["COVERAGE"][k]), "COVERAGE dopo": float(after["COVERAGE"][k]),
                "CRPS prima": float(before["CRPS"][k]), "CRPS dopo": float(after["CRPS"][k]),
                "diff CRPS": float(after["CRPS"][k] - before["CRPS"][k]),
                "CRPS da": boot["ci_diff"][0] if boot else np.nan,
                "CRPS a": boot["ci_diff"][1] if boot else np.nan,
                "calibrare": ("sì" if boot["ci_diff"][1] < 0 else "no") if boot else "-",
            })
    return rows


def write_report(factor_table, transfer_table, target, results_dir):
    """Scrive results/calibrazione/calibrazione.md e i due CSV accanto."""
    out_dir = Path(results_dir) / "calibrazione"
    factor_columns = (["modello", "insieme", "indice"] + [f"COVERAGE step {s}" for s in (1, 2, 3)]
                      + [f"fattore step {s}" for s in (1, 2, 3)] + ["fattore unico"])
    transfer_columns = ["modello", "insieme", "indice", "COVERAGE prima", "COVERAGE dopo", "CRPS prima",
                        "CRPS dopo", "diff CRPS", "CRPS da", "CRPS a", "calibrare"]
    lines = [
        "# Regola 2: calibrare gli intervalli su val-zone?", "",
        "Calcolato con `python -m src.main calibrazione` (src/evaluation/calibration.py) con metrics.py dei "
        f"docenti, in scala originale. Coverage attesa dell'intervallo 0.1-0.9: {target:.0%}. \"Fattore\" = f "
        "che porta la coverage al target spostando i quantili attorno alla mediana, q' = mediana + f x "
        "(q - mediana): f > 1 allarga, f < 1 stringe. id, ood-s e ood-t sono solo descrittivi: non "
        "entrano nella scelta.", "",
        "## 1. Coverage e fattore per l'80%, per step e indice", "",
    ]
    lines += markdown_table(factor_table, factor_columns) + [""]
    lines += [
        "## 2. Fattore per step tarato su val-zone, applicato agli altri insiemi", "",
        "\"diff CRPS\" = dopo - prima (negativa = la calibrazione aiuta). Su val-cubi, che non è servito a "
        "tarare il fattore, intervallo al 95% del bootstrap sulle tile; \"calibrare\" = sì solo se tutto "
        "l'intervallo è sotto lo 0 (criterio fissato prima dei numeri).", "",
    ]
    lines += markdown_table(transfer_table, transfer_columns) + [""]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibrazione.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    write_table_csv(factor_table, out_dir / "calibrazione-fattori.csv")
    write_table_csv(transfer_table, out_dir / "calibrazione-applicata.csv")
    return path


def run_calibration(models, predictions_dir, results_dir, seed):
    """Comando `calibrazione`: tabelle 1 e 2 per ogni modello (nessun modello = DEFAULT_MODELS)."""
    models = models or DEFAULT_MODELS
    factor_table, transfer_table = [], []
    for model in models:
        sets = load_sets(predictions_dir, model)
        validation = load_predictions(Path(predictions_dir) / model / f"{VALIDATION}.npz")
        target = nominal_coverage(validation["quantiles"])
        factor_table += factor_rows(model, sets, target)
        zone_factor = factor_for_coverage(sets[VAL_ZONE], target, by_step=True)
        transfer_table += transfer_rows(model, sets, validation, zone_factor, seed)
    path = write_report(factor_table, transfer_table, target, results_dir)
    print(path.read_text(encoding="utf-8"))
    print(f"\nTabelle in {path} e nei CSV accanto")


# --- Calibrazione tarata sulle aree escluse dal filtro (comando `calibrazione-escluse`) -----
#
# Perché: la validation viene dal train filtrato (solo aree molto coltivate), i test no, e sui
# test gli intervalli coprono meno che sulla validation. Le aree di train escluse dal filtro non
# servono né ad allenare né a scegliere il modello e, come i test, non sono filtrate: sono il
# posto giusto per tarare gli intervalli senza guardare i test.
#
# Criterio fissato prima dei numeri:
# 1. le aree escluse, in ordine alfabetico, si dividono a pettine: metà A = posizioni 0, 2, 4...,
#    metà B = 1, 3, 5... I nomi delle tile seguono la griglia UTM, quindi le due metà coprono
#    le stesse zone d'Europa;
# 2. su A si cerca il fattore per step e indice che porta la coverage all'80% (factor_for_coverage);
# 3. per ogni indice il fattore si adotta solo se su B, che non è servito a tararlo, il CRPS
#    migliora: differenza appaiata (dopo - prima) con l'intervallo bootstrap al 95% sulle tile
#    tutto sotto lo 0. Dove non passa, il fattore resta 1 (nessuna calibrazione);
# 4. validation, id, ood-s e ood-t sono solo descrittivi: non entrano nella decisione.
# Se almeno un indice passa, le previsioni calibrate di tutti gli insiemi del modello si
# salvano in predictions/<modello>-calibrato/, nello stesso formato.

HALF_A, HALF_B = "escluse-A", "escluse-B"
CALIBRATED_SUFFIX = "-calibrato"
DESCRIPTIVE_SETS = (VALIDATION, VAL_ZONE, VAL_CUBI) + TEST_SPLITS
EXCLUDED_REPORT = "escluse"          # results/calibrazione/escluse.md e i CSV accanto
# Fattori adottati a precisione piena, letti dal comando `predict`: il CSV del report li
# arrotonda a 4 cifre, e con quelli le previsioni calibrate non sarebbero identiche.
FACTORS_FILE = "escluse-fattori.json"


def half_a_mask(areas):
    """(N,) bool: True per le finestre delle aree della metà A.

    areas: (N,) nome dell'area di ogni finestra. Le aree distinte si ordinano alfabeticamente;
    sono della metà A quelle in posizione 0, 2, 4, ..., della metà B le altre.
    """
    areas = np.asarray(areas)
    ordered = sorted(set(areas.tolist()))
    if len(ordered) < 2:
        raise ValueError(f"servono almeno 2 aree escluse per dividerle in due metà, trovate {ordered}")
    half_a = set(ordered[0::2])
    return np.array([area in half_a for area in areas.tolist()])


def paired_crps(pred_before, pred_after, data, rng):
    """Per ogni indice, confronto appaiato del CRPS (dopo - prima) con bootstrap sulle tile.

    pred_before, pred_after: (N, 3, 3, Q) previsioni delle stesse finestre di `data` (formato
    delle previsioni: y, y_mask, quantiles, area). Gli item sono quelli di metrics() dei docenti
    (excluded_targets): così le medie coincidono con il CRPS ufficiale.
    Restituisce una lista di N_INDICES dizionari di paired_tile_bootstrap (ci_diff, diff, ...).
    """
    excluded = excluded_targets(data["y"], data["y_mask"])
    before = crps_per_item(pred_before, data["y"], data["quantiles"])
    after = crps_per_item(pred_after, data["y"], data["quantiles"])
    return [paired_tile_bootstrap(data["area"], np.where(excluded[..., k], np.nan, before[..., k]),
                                  np.where(excluded[..., k], np.nan, after[..., k]), rng)
            for k in range(N_INDICES)]


def excluded_decision(data, seed):
    """Passi 1-3 del criterio sulle previsioni delle aree escluse (formato delle previsioni).

    Restituisce un dizionario con:
    - "halves": {HALF_A: previsioni di A, HALF_B: previsioni di B};
    - "factor": (3, 3) fattore per step e indice tarato su A;
    - "boots": confronto appaiato su B per indice (paired_crps);
    - "accepted": (3,) bool, True per gli indici dove il CRPS di B migliora con certezza;
    - "adopted": (3, 3) fattore da usare, 1 negli indici non accettati.
    """
    in_a = half_a_mask(data["area"])
    halves = {HALF_A: subset(data, in_a), HALF_B: subset(data, ~in_a)}
    factor = factor_for_coverage(halves[HALF_A], nominal_coverage(data["quantiles"]), by_step=True)
    half_b = halves[HALF_B]
    boots = paired_crps(half_b["pred"], scale_interval(half_b["pred"], half_b["quantiles"], factor), half_b,
                        np.random.default_rng(seed))
    accepted = np.array([boot["ci_diff"][1] < 0 for boot in boots])
    adopted = np.where(accepted[None, :], factor, 1.0)
    return {"halves": halves, "factor": factor, "boots": boots, "accepted": accepted, "adopted": adopted}


def excluded_factor_rows(model, decision):
    """Tabella 1: per indice il fattore tarato su A (per step), il confronto su B e la decisione."""
    rows = []
    for k, index in enumerate(INDEX_NAMES):
        boot = decision["boots"][k]
        row = {"modello": model, "indice": index}
        row.update({f"fattore step {s + 1}": float(decision["factor"][s, k]) for s in range(N_STEPS)})
        row.update({"diff CRPS su B": boot["diff"], "CRPS da": boot["ci_diff"][0], "CRPS a": boot["ci_diff"][1],
                    "calibrare": "sì" if decision["accepted"][k] else "no"})
        rows.append(row)
    return rows


def excluded_effect_rows(model, sets, factor):
    """Tabella 2: coverage e CRPS prima e dopo il fattore tarato su A, per insieme e indice.

    sets: {insieme: previsioni}. Solo descrittiva: la decisione è nella tabella 1.
    """
    rows = []
    for name, data in sets.items():
        before = evaluate_predictions(data["pred"], data["y"], data["y_mask"], None, data["quantiles"])
        after = evaluate_predictions(scale_interval(data["pred"], data["quantiles"], factor), data["y"],
                                     data["y_mask"], None, data["quantiles"])
        for k, index in enumerate(INDEX_NAMES):
            rows.append({
                "modello": model, "insieme": name, "indice": index,
                "COVERAGE prima": float(before["COVERAGE"][k]), "COVERAGE dopo": float(after["COVERAGE"][k]),
                "CRPS prima": float(before["CRPS"][k]), "CRPS dopo": float(after["CRPS"][k]),
                "diff CRPS": float(after["CRPS"][k] - before["CRPS"][k]),
            })
    return rows


def save_calibrated(model, predictions_dir, factor):
    """Salva predictions/<model>-calibrato/<insieme>.npz per ogni file del modello, con il fattore.

    factor: (3, 3) fattore adottato (1 = indice non calibrato). La mediana non cambia e i
    quantili restano in ordine (scale_interval); il formato si controlla prima di salvare.
    Restituisce la cartella scritta.
    """
    source = Path(predictions_dir) / model
    out_dir = Path(predictions_dir) / f"{model}{CALIBRATED_SUFFIX}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*.npz")):
        data = load_predictions(path)
        data["pred"] = scale_interval(data["pred"], data["quantiles"], factor)
        check_predictions(data, name=str(out_dir / path.name))
        np.savez_compressed(out_dir / path.name, **data)
    return out_dir


def write_excluded_report(factor_table, effect_table, results_dir):
    """Scrive results/calibrazione/escluse.md e i due CSV accanto."""
    out_dir = Path(results_dir) / "calibrazione"
    factor_columns = (["modello", "indice"] + [f"fattore step {s}" for s in (1, 2, 3)]
                      + ["diff CRPS su B", "CRPS da", "CRPS a", "calibrare"])
    effect_columns = ["modello", "insieme", "indice", "COVERAGE prima", "COVERAGE dopo", "CRPS prima",
                      "CRPS dopo", "diff CRPS"]
    lines = [
        "# Calibrazione degli intervalli tarata sulle aree escluse dal filtro", "",
        "Calcolato con `python -m src.main calibrazione-escluse` (src/evaluation/calibration.py) con "
        "metrics.py dei docenti, in scala originale. Aree di train escluse dal filtro crop >= 60%, in "
        "ordine alfabetico, divise a pettine: metà A (posizioni pari) per tarare, metà B (dispari) per "
        "verificare. Fattore f per step e indice che porta la coverage 0.1-0.9 all'80% su A, applicato "
        "come q' = mediana + f x (q - mediana).", "",
        "## 1. Fattore tarato su A e verifica su B", "",
        "\"diff CRPS su B\" = dopo - prima (negativa = la calibrazione aiuta), con l'intervallo al 95% del "
        "bootstrap sulle tile di B. \"calibrare\" = sì solo se tutto l'intervallo è sotto lo 0 (criterio "
        "fissato prima dei numeri).", "",
    ]
    lines += markdown_table(factor_table, factor_columns) + [""]
    lines += [
        "## 2. Effetto del fattore tarato su A, per insieme", "",
        "Solo descrittivo: validation, id, ood-s e ood-t non entrano nella decisione.", "",
    ]
    lines += markdown_table(effect_table, effect_columns) + [""]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{EXCLUDED_REPORT}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    write_table_csv(factor_table, out_dir / f"{EXCLUDED_REPORT}-fattori.csv")
    write_table_csv(effect_table, out_dir / f"{EXCLUDED_REPORT}-effetto.csv")
    return path


def factors_path(results_dir):
    """File dei fattori adottati: results/calibrazione/escluse-fattori.json."""
    return Path(results_dir) / "calibrazione" / FACTORS_FILE


def save_adopted_factors(factors, results_dir):
    """Scrive i fattori adottati di ogni modello, {modello: (3, 3) [step, indice]}, in JSON.

    I float si scrivono con tutte le cifre (json usa la rappresentazione più corta che si rilegge
    identica), così load_adopted_factor ridà esattamente il fattore usato per le previsioni calibrate.
    """
    content = {"assi": ["step", "indice"], "indici": list(INDEX_NAMES),
               "fattori": {model: np.asarray(f, dtype=np.float64).tolist() for model, f in factors.items()}}
    path = factors_path(results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    return path


def load_adopted_factor(results_dir, model):
    """Fattore adottato (3, 3) = [step, indice] di un modello, letto da escluse-fattori.json.

    Si ferma se il file o il modello mancano (con il comando da lanciare) o se l'ordine degli
    indici non è quello del codice: un fattore applicato all'indice sbagliato non darebbe errori.
    """
    path = factors_path(results_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: lancia `python -m src.main calibrazione-escluse {model}`")
    content = json.loads(path.read_text(encoding="utf-8"))
    if content["indici"] != list(INDEX_NAMES):
        raise ValueError(f"{path}: indici {content['indici']}, attesi {list(INDEX_NAMES)}")
    if model not in content["fattori"]:
        raise KeyError(f"{path}: nessun fattore per '{model}' (ci sono {sorted(content['fattori'])})")
    factor = np.asarray(content["fattori"][model], dtype=np.float64)
    if factor.shape != (N_STEPS, N_INDICES):
        raise ValueError(f"{path}: fattore di '{model}' con forma {factor.shape}, attesa ({N_STEPS}, {N_INDICES})")
    return factor


def load_excluded(predictions_dir, model):
    """Previsioni del modello sulle aree escluse; si ferma con il comando da lanciare se mancano."""
    path = Path(predictions_dir) / model / f"{EXCLUDED_SET}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: valuta i checkpoint con `python -m src.main evaluate "
                                f"--checkpoint ... --splits {EXCLUDED_SET}` (e rifai l'ensemble)")
    return load_predictions(path)


def run_excluded_calibration(models, predictions_dir, results_dir, seed):
    """Comando `calibrazione-escluse`: criterio sulle aree escluse e, se passa, previsioni calibrate."""
    factor_table, effect_table, adopted = [], [], {}
    for model in models:
        decision = excluded_decision(load_excluded(predictions_dir, model), seed)
        adopted[model] = decision["adopted"]
        factor_table += excluded_factor_rows(model, decision)
        sets = {**decision["halves"], **{name: data for name, data in load_sets(predictions_dir, model).items()
                                         if name in DESCRIPTIVE_SETS}}
        effect_table += excluded_effect_rows(model, sets, decision["factor"])
        if decision["accepted"].any():
            out_dir = save_calibrated(model, predictions_dir, decision["adopted"])
            kept = [i for i, ok in zip(INDEX_NAMES, decision["accepted"]) if ok]
            print(f"{model}: calibrazione adottata per {', '.join(kept)}; previsioni calibrate in {out_dir}")
        else:
            print(f"{model}: calibrazione non adottata per nessun indice (il CRPS su B non migliora)")
    path = write_excluded_report(factor_table, effect_table, results_dir)
    save_adopted_factors(adopted, results_dir)
    print(path.read_text(encoding="utf-8"))
    print(f"\nTabelle in {path} e nei CSV accanto")
