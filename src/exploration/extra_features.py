"""Analisi delle feature extra (comando `feature-extra`, Dario).

Verifica sui dati e sulla sola validation (val-zone e val-cubi separate, senza mai
guardare id, ood-s e ood-t per scegliere) se Köppen (`climate`) e tipo di coltura /
uso del suolo sono disponibili nei file e quanto aggiungono rispetto alle baseline:

1. Disponibilità per split (classi di Köppen, quota di `unknown`, chiavi di .json /
   metadata_records / .npz, esempi di `csv` per mostrare l'assenza del tipo di coltura);
2. Valore informativo del Köppen sulla validation:
   (a) `climatology-koppen` contro `climatology` (CRPS e MAE per indice, bootstrap appaiato);
   (b) quantile regression (19 feature + one-hot del Köppen) contro `quantreg`;
3. Ablation su `unknown` (il caso ood-s): lo stesso modello (b) valutato dando `unknown`
   a tutte le finestre della validation, contro `quantreg`;
4. Se il Köppen viene scartato o vale poco, terzo fit della QR con un proxy climatico
   dal meteo E-OBS della storia (disponibile in tutti gli split) contro `quantreg`.

Non modifica `src/evaluation/metrics.py` e non aggiunge esperimenti a `BASELINES`.
"""

import json
from collections import Counter

import numpy as np

from src.exploration.gap import paired_tile_bootstrap
from src.models.baselines import QuantileRegression, nan_column_mean
from src.data import (EOBS, FEATURE_NAMES, INDEX_NAMES, N_INDICES, N_STEPS, PARTS,
                      SPLITS, TRAIN, UNKNOWN_CLIMATE, VAL_CUBI, VAL_ZONE, VALIDATION,
                      WindowDataset, list_areas, load_validation_labels, split_dir)
from src.evaluation.metrics import crps_per_item, evaluate_predictions, excluded_targets, median_forecast
from src.evaluation.predictions import load_predictions

VALIDATION_PARTS = (VAL_ZONE, VAL_CUBI)
EOBS_HISTORY_NAMES = [f"{FEATURE_NAMES[j]}_media_storia" for j in range(EOBS.start, EOBS.stop)]


# --- Feature extra per la quantile regression -----------------------------------------

def koppen_classes(samples):
    """Classi di Köppen distinte nei campioni, ordinate, con `unknown` sempre in fondo.

    samples: lista di campioni con `sample["meta"]["climate"]`.
    `unknown` ha sempre una colonna dedicata anche se non comparisse nei campioni.
    """
    if not samples:
        raise ValueError("koppen_classes: nessun campione fornito")
    known = sorted({s["meta"]["climate"] for s in samples} - {UNKNOWN_CLIMATE})
    return known + [UNKNOWN_CLIMATE]


def koppen_one_hot(climate, classes):
    """Vettore one-hot (K,) float64 per una classe di Köppen nell'ordine di `classes`."""
    if climate not in classes:
        raise ValueError(f"classe di Köppen '{climate}' sconosciuta; attese {classes}")
    vec = np.zeros(len(classes), dtype=np.float64)
    vec[classes.index(climate)] = 1.0
    return vec


def koppen_extra_features(sample, classes):
    """One-hot del Köppen ripetuto sui 3 step del target -> (3, K) float64."""
    vec = koppen_one_hot(sample["meta"]["climate"], classes)
    return np.broadcast_to(vec, (N_STEPS, len(classes))).copy()


def eobs_history_features(sample):
    """Media delle 7 variabili meteo E-OBS sulla storia, ripetuta sui 3 step -> (3, 7) float64.

    Usa gli stessi indici `EOBS` e la stessa media con NaN ignorati di `window_features`.
    """
    mean = nan_column_mean(sample["x_hist"][:, EOBS].astype(np.float64))
    return np.broadcast_to(mean, (N_STEPS, len(mean))).copy()


def with_climate(sample, climate):
    """Copia leggera di `sample` con `meta['climate']` sostituito (per ablation su `unknown`)."""
    meta = dict(sample["meta"])
    meta["climate"] = climate
    out = dict(sample)
    out["meta"] = meta
    return out


# --- 1. Disponibilità per split e struttura dei file ----------------------------------

def collect_availability(data_dir, validation_file=None):
    """Raccoglie conteggi di Köppen e schema dei file `.json` / `.npz` per tutti gli split.

    Legge solo i metadati `.json` e le intestazioni dei `.npz` (veloce). Se viene dato
    `validation_file`, calcola anche i conteggi per le parti di train (`parte train`,
    `val-zone`, `val-cubi`).
    """
    labels = load_validation_labels(data_dir, validation_file) if validation_file else None
    split_counts = {}
    part_counts = {p: Counter() for p in PARTS} if labels is not None else None
    json_schemas, record_schemas, npz_schemas = set(), set(), set()
    csv_examples = {}

    for split in SPLITS:
        counts = Counter()
        sdir = split_dir(data_dir, split)
        for area in list_areas(data_dir, split):
            with open(sdir / f"{area}.json", encoding="utf-8") as f:
                meta = json.load(f)
            json_schemas.add(tuple(meta.keys()))
            recs = meta["metadata_records"]
            for i, rec in enumerate(recs):
                counts[rec["climate"]] += 1
                record_schemas.add(tuple(rec.keys()))
                csv_examples.setdefault(split, rec["csv"])
                if labels is not None and split == TRAIN:
                    part_counts[labels[area][i]][rec["climate"]] += 1
            with np.load(sdir / f"{area}.npz", allow_pickle=True) as z:
                npz_schemas.add(tuple(z.files))
        split_counts[split] = counts

    for name, schemas in ((".json top-level", json_schemas), ("metadata_records", record_schemas),
                          (".npz", npz_schemas)):
        if len(schemas) != 1:
            raise ValueError(f"schema non uniforme in {name}: trovate {len(schemas)} varianti: {schemas}")

    return {
        "split_counts": split_counts,
        "part_counts": part_counts,
        "json_keys": list(next(iter(json_schemas))),
        "record_keys": list(next(iter(record_schemas))),
        "npz_keys": list(next(iter(npz_schemas))),
        "csv_examples": csv_examples,
    }


def _print_climate_table(title, row_counts, classes):
    header = f"  {'insieme':12s} {'totale':>8s} " + " ".join(f"{c:>7s}" for c in classes) + "  %unknown"
    print(title)
    print(header)
    for name, counts in row_counts.items():
        total = sum(counts.values())
        unk_pct = counts.get(UNKNOWN_CLIMATE, 0) / total if total else 0.0
        cells = " ".join(f"{counts.get(c, 0):7d}" for c in classes)
        print(f"  {name:12s} {total:8d} {cells}  {unk_pct:7.2%}")


def report_availability(avail):
    """Stampa disponibilità del Köppen per split/parte e chiavi dei file."""
    all_known = sorted({c for counts in avail["split_counts"].values() for c in counts} - {UNKNOWN_CLIMATE})
    classes = all_known + [UNKNOWN_CLIMATE]
    _print_climate_table("1) Disponibilità di Köppen (`climate`) per split", avail["split_counts"], classes)
    if avail["part_counts"] is not None:
        print()
        part_rows = {("parte train" if p == TRAIN else p): avail["part_counts"][p] for p in PARTS}
        _print_climate_table("   Dettaglio delle parti di train", part_rows, classes)

    print("\n   Schema verificato uguale su tutti i file di tutti gli split (nessun campo su coltura / uso del suolo):")
    print(f"   - .json top-level:    {avail['json_keys']}")
    print(f"   - metadata_records:   {avail['record_keys']}")
    print(f"   - .npz array:         {avail['npz_keys']}")
    print("   - esempi di `csv` per split:")
    for split, example in avail["csv_examples"].items():
        print(f"     {split:6s} -> {example}")


# --- 2-4. Confronti appaiati sulla validation -----------------------------------------

def _load_validation_preds(predictions_dir, name):
    path = predictions_dir / name / "validation.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: lancia prima `python -m src.main baseline {name}`")
    return load_predictions(path)


def _align_validation_samples(val_samples, ref):
    """Riordina `val_samples` nello stesso ordine (area, idx) delle previsioni salvate `ref`."""
    pos = {(s["meta"]["area"], int(s["meta"]["idx"])): k for k, s in enumerate(val_samples)}
    ordered = [val_samples[pos[(a, int(i))]] for a, i in zip(ref["area"], ref["idx"])]
    y_samples = np.stack([s["y"] for s in ordered]).astype(np.float32)
    if not np.allclose(y_samples, ref["y"], equal_nan=True):
        raise ValueError("campioni della validation non allineati alle previsioni salvate")
    return ordered


def paired_comparison(pred_a, pred_b, y, y_mask, quantiles, areas, parts, rng):
    """Confronto appaiato tra due previsioni su ciascuna parte della validation.

    Restituisce {parte: {"n_windows": N, "n_tiles": T, "mae_a": ..., "mae_b": ...,
    "crps_a": ..., "crps_b": ..., "cov_a": ..., "cov_b": ...,
    "boot_mae": [dict per indice], "boot_crps": [dict per indice]}}.

    Il bootstrap usa gli stessi item di metrics() dei docenti (excluded_targets di
    src/evaluation/metrics.py): esclude i target mancanti e quelli con |y| > 1. Così le
    medie del bootstrap coincidono con MAE e CRPS ufficiali, e lo si controlla per ogni indice.
    """
    med_a = median_forecast(pred_a, quantiles)
    med_b = median_forecast(pred_b, quantiles)
    out = {}
    for part in VALIDATION_PARTS:
        sel = parts == part
        pa, pb, yy, ym, ar = pred_a[sel], pred_b[sel], y[sel], y_mask[sel], areas[sel]
        excluded = excluded_targets(yy, ym)   # item fuori da metrics(): mancanti o |y| > soglia
        ma, mb = med_a[sel], med_b[sel]
        # Metriche dei docenti; la MASE non serve (naive=None).
        val_a = evaluate_predictions(pa, yy, ym, None, quantiles)
        val_b = evaluate_predictions(pb, yy, ym, None, quantiles)
        mae_a, crps_a, cov_a = (val_a[m] for m in ("MAE", "CRPS", "COVERAGE"))
        mae_b, crps_b, cov_b = (val_b[m] for m in ("MAE", "CRPS", "COVERAGE"))

        pv_a = crps_per_item(pa, yy, quantiles)
        pv_b = crps_per_item(pb, yy, quantiles)

        boot_mae, boot_crps = [], []
        for k in range(N_INDICES):
            err_a_k = np.where(excluded[..., k], np.nan, np.abs(yy[..., k] - ma[..., k]).astype(np.float64))
            err_b_k = np.where(excluded[..., k], np.nan, np.abs(yy[..., k] - mb[..., k]).astype(np.float64))
            crps_a_k = np.where(excluded[..., k], np.nan, pv_a[..., k])
            crps_b_k = np.where(excluded[..., k], np.nan, pv_b[..., k])
            bm = paired_tile_bootstrap(ar, err_a_k, err_b_k, rng)
            bc = paired_tile_bootstrap(ar, crps_a_k, crps_b_k, rng)
            assert np.isclose(bm["mean_a"], mae_a[k], atol=1e-6) and np.isclose(bm["mean_b"], mae_b[k], atol=1e-6)
            assert np.isclose(bc["mean_a"], crps_a[k], atol=1e-6) and np.isclose(bc["mean_b"], crps_b[k], atol=1e-6)
            boot_mae.append(bm)
            boot_crps.append(bc)

        out[part] = {
            "n_windows": int(sel.sum()),
            "n_tiles": boot_mae[0]["n_tiles"],
            "mae_a": mae_a, "mae_b": mae_b,
            "crps_a": crps_a, "crps_b": crps_b,
            "cov_a": cov_a, "cov_b": cov_b,
            "boot_mae": boot_mae,
            "boot_crps": boot_crps,
        }
    return out


def _print_comparison(title, label_a, label_b, comp):
    print(f"\n{title}")
    for part in VALIDATION_PARTS:
        r = comp[part]
        print(f"  [{part}] {r['n_windows']} finestre, {r['n_tiles']} tile ({label_b} - {label_a}, bootstrap 95% sulle tile):")
        print(f"    {'indice':6s} {'CRPS A':>7s} {'CRPS B':>7s} {'diff CRPS [IC 95%]':>26s}  "
              f"{'MAE A':>7s} {'MAE B':>7s} {'diff MAE [IC 95%]':>26s}  {'cov A -> B':>13s}")
        for k, idx_name in enumerate(INDEX_NAMES):
            bc, bm = r["boot_crps"][k], r["boot_mae"][k]
            dc = f"{bc['diff']:+.4f} [{bc['ci_diff'][0]:+.4f}, {bc['ci_diff'][1]:+.4f}]"
            dm = f"{bm['diff']:+.4f} [{bm['ci_diff'][0]:+.4f}, {bm['ci_diff'][1]:+.4f}]"
            cov = f"{r['cov_a'][k]:5.1%}->{r['cov_b'][k]:5.1%}"
            print(f"    {idx_name:6s} {r['crps_a'][k]:7.4f} {r['crps_b'][k]:7.4f} {dc:>26s}  "
                  f"{r['mae_a'][k]:7.4f} {r['mae_b'][k]:7.4f} {dm:>26s}  {cov:>13s}")


def _print_fit_convergence(name, model):
    print(f"\n  Fit {name}: pinball finale su parte train = {model.train_loss:.5f}")
    for k, index in enumerate(INDEX_NAMES):
        cells = "  ".join(f"q={q:.1f}: {b:.1%}" for q, b in zip(model.quantiles, model.train_below[k]))
        print(f"    {index:5s} target sotto il quantile previsto: {cells}")


def _koppen_should_be_discarded(comp_koppen, comp_unknown):
    """Vero se su `val-zone` l'ablation `unknown` peggiora la QR base o se il Köppen non migliora."""
    vz_unk = comp_unknown[VAL_ZONE]
    vz_kop = comp_koppen[VAL_ZONE]
    unknown_degrades = (vz_unk["boot_crps"][0]["diff"] > 0) or (vz_unk["boot_mae"][0]["diff"] > 0)
    # Se l'intervallo 95% su val-zone contiene 0 (o peggiora), il guadagno è nullo o rumore.
    ci_crps = vz_kop["boot_crps"][0]["ci_diff"]
    koppen_helps = ci_crps[1] < 0
    return unknown_degrades or not koppen_helps


# --- Punto di ingresso del comando ----------------------------------------------------

def run_extra_features(data_dir, validation_file, predictions_dir, quantiles, seed):
    """Esegue le analisi delle feature extra e stampa tutte le tabelle."""
    rng = np.random.default_rng(seed)

    # 1. Disponibilità e schema dei file
    avail = collect_availability(data_dir, validation_file)
    report_availability(avail)

    # 2a. climatology-koppen vs climatology (dalle previsioni salvate)
    clim_base = _load_validation_preds(predictions_dir, "climatology")
    clim_kopp = _load_validation_preds(predictions_dir, "climatology-koppen")
    for key in ("area", "idx", "part", "quantiles"):
        if not np.array_equal(clim_base[key], clim_kopp[key]):
            raise ValueError(f"climatology e climatology-koppen non allineate su '{key}'")
    comp_clim = paired_comparison(clim_base["pred"], clim_kopp["pred"], clim_base["y"], clim_base["y_mask"],
                                  clim_base["quantiles"], clim_base["area"], clim_base["part"], rng)
    _print_comparison("2a) Climatologia per Köppen vs Climatologia globale (previsioni salvate)",
                      "clim", "clim-koppen", comp_clim)

    # Caricamento di parte train e validation per i fit della QR
    labels = load_validation_labels(data_dir, validation_file)
    train_ds = WindowDataset(data_dir, TRAIN, None, part=TRAIN, labels=labels)
    train_samples = [train_ds[k] for k in range(len(train_ds))]
    val_ds = WindowDataset(data_dir, TRAIN, None, part=VALIDATION, labels=labels)
    qr_ref = _load_validation_preds(predictions_dir, "quantreg")
    val_samples = _align_validation_samples(
        [val_ds[k] for k in range(len(val_ds))], qr_ref
    )

    # 2b. Quantile regression + one-hot Köppen vs quantreg attuale (19 feature)
    classes = koppen_classes(train_samples)
    print(f"\n2b) Fit Quantile regression + one-hot Köppen ({len(classes)} classi di train: {classes})")
    qr_koppen = QuantileRegression(
        quantiles, extra_features=lambda s: koppen_extra_features(s, classes)
    ).fit(train_samples)
    _print_fit_convergence("QR+Köppen", qr_koppen)

    pred_koppen = np.stack([qr_koppen.predict(s) for s in val_samples]).astype(np.float32)
    comp_qr_koppen = paired_comparison(
        qr_ref["pred"], pred_koppen, qr_ref["y"], qr_ref["y_mask"],
        qr_ref["quantiles"], qr_ref["area"], qr_ref["part"], rng,
    )
    _print_comparison("    QR + one-hot Köppen vs QR base (19 feature)",
                      "QR", "QR+Köppen", comp_qr_koppen)

    # 3. Ablation: stesso modello (2b) con `climate = unknown` su tutta la validation
    pred_unknown = np.stack(
        [qr_koppen.predict(with_climate(s, UNKNOWN_CLIMATE)) for s in val_samples]
    ).astype(np.float32)
    comp_qr_unknown = paired_comparison(
        qr_ref["pred"], pred_unknown, qr_ref["y"], qr_ref["y_mask"],
        qr_ref["quantiles"], qr_ref["area"], qr_ref["part"], rng,
    )
    _print_comparison("3) Ablation ood-s: stesso modello QR+Köppen con `unknown` ovunque vs QR base",
                      "QR", "QR+K(unk)", comp_qr_unknown)

    # 4. (ii) Proxy dal meteo E-OBS della storia, solo se (i) è scartata o vale poco
    if _koppen_should_be_discarded(comp_qr_koppen, comp_qr_unknown):
        print("\n4) Köppen scartato o non migliorativo su val-zone: prova (ii) proxy E-OBS storia "
              f"({len(EOBS_HISTORY_NAMES)} feature)")
        qr_eobs = QuantileRegression(quantiles, extra_features=eobs_history_features).fit(train_samples)
        _print_fit_convergence("QR+EOBS-storia", qr_eobs)
        pred_eobs = np.stack([qr_eobs.predict(s) for s in val_samples]).astype(np.float32)
        comp_qr_eobs = paired_comparison(
            qr_ref["pred"], pred_eobs, qr_ref["y"], qr_ref["y_mask"],
            qr_ref["quantiles"], qr_ref["area"], qr_ref["part"], rng,
        )
        _print_comparison("   QR + media E-OBS storia vs QR base (19 feature)",
                          "QR", "QR+EOBS", comp_qr_eobs)
    else:
        print("\n4) Köppen non scartato: il terzo fit (proxy E-OBS storia) non viene eseguito.")
