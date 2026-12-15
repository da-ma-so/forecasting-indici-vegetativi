"""Divario tra validation e test (comando `divario`).

La persistenza (src/models/baselines.py) è più precisa sulla validation che sui test
(MAE NDVI 0,066 su val-zone, 0,074-0,095 su id, ood-s, ood-t). Questo comando misura
da dove viene il divario e ne ricava le regole per confrontare i modelli
(risultati commentati in docs/baseline.md, sezione "Divario tra validation e test"):

1. MAE e coverage per fascia di giorni dall'ultimo passaggio al target, per insieme;
2. scomposizione del divario tra val-zone e ood-t: orizzonte, stagione, resto;
3. val-zone "fortunata"? MAE per tile ed estrazioni a caso di tile piccole come quelle
   della regola della validation; una validation "nel tempo" sarebbe più vicina ai test?
4. persistenza con offset per fascia di giorni: quanto della coverage persa spiega l'orizzonte;
5. regola 1, confronti appaiati: bootstrap sulle tile di val-zone, quantile regression
   contro persistenza (servono le previsioni salvate da `baseline quantreg`);
6. regola 2, non calibrare gli intervalli su val-zone: cosa succede ai test.

Tutto sull'NDVI (l'indice principale), in scala originale, con le funzioni del progetto:
Persistence, evaluate_predictions (metrics.py dei docenti), median_forecast, days_to_targets.
Train si legge un'area alla volta.
"""

import numpy as np

from src.models.baselines import MEDIAN, Persistence
from src.data import (INDEX_NAMES, NDVI, TRAIN, VAL_CUBI, VAL_ZONE, days_to_targets, last_clear_sky,
                      list_areas, load_area, load_validation_labels, window_sample)
from src.evaluation.metrics import evaluate_predictions, median_forecast
from src.evaluation.predictions import load_predictions, naive_forecast

TEST_SPLITS = ("id", "ood-s", "ood-t")
SETS = ("parte train", VAL_ZONE, VAL_CUBI) + TEST_SPLITS       # righe delle tabelle
# Fasce di giorni dall'ultimo passaggio osservato al target: (nome, minimo, massimo compresi).
DAY_BINS = (("<=10", 0, 10), ("11-20", 11, 20), ("21-30", 21, 30), (">30", 31, 10_000))
DAY_CAP = 60              # nella scomposizione i giorni oltre 60 stanno in un'unica cella
N_DRAWS = 10_000          # estrazioni a caso di tile e campioni bootstrap
TARGET_COVERAGE = 0.8     # coverage attesa dell'intervallo 0.1-0.9
VAL_TIME_START = np.datetime64("2019-09-01")   # "val-tempo": storia che finisce da qui in poi


def report_gap(data_dir, validation_file, quantiles, max_tile_windows, seed, qr_path):
    """Stampa le 6 analisi. max_tile_windows: soglia delle tile "grandi" della regola della
    validation (config.yaml); qr_path: previsioni della quantile regression sulla validation."""
    rng = np.random.default_rng(seed)
    data, train_all = _collect(data_dir, validation_file)
    model = Persistence(quantiles).fit_arrays(*(data["parte train"][k] for k in ("last", "y", "y_mask")))
    preds = {name: model.predict_arrays(d["last"]) for name, d in data.items()}
    _report_by_days(data, preds, quantiles)
    _report_decomposition(data[VAL_ZONE], data["ood-t"])
    _report_tiles(train_all, data[VAL_ZONE], max_tile_windows, rng)
    _report_day_offsets(data, preds, quantiles)
    _report_paired(data[VAL_ZONE], preds[VAL_ZONE], quantiles, qr_path, rng)
    _report_calibration(data, model, quantiles)


# --- Raccolta dei dati -----------------------------------------------------------------

def _collect(data_dir, validation_file):
    """Per ogni insieme di SETS, array per finestra: tile, idx, last (N, 3), y e y_mask
    (N, 3, 3), days e month (N, 3) del target, hist_end (N,). In più tutto train (ogni
    parte) per le analisi per tile e nel tempo."""
    labels = load_validation_labels(data_dir, validation_file)
    rows = {name: [] for name in SETS}
    train_all = []
    for split in (TRAIN,) + TEST_SPLITS:
        for area in list_areas(data_dir, split):
            arrays, meta = load_area(data_dir, split, area)
            for i in range(len(arrays["target"])):
                part = labels[area][i] if split == TRAIN else split
                sample = window_sample(arrays, meta, i, split, part if split == TRAIN else None)
                row = _window_row(sample, arrays["history_timestamps"][i][-1])
                if split == TRAIN:
                    train_all.append(row)
                rows["parte train" if part == TRAIN else part].append(row)
    return {name: _stack(r) for name, r in rows.items()}, _stack(train_all)


def _window_row(sample, hist_end):
    return {
        "tile": sample["meta"]["area"], "idx": sample["meta"]["idx"],
        "last": last_clear_sky(sample["x_hist"]), "naive": naive_forecast([sample])[0],
        "y": sample["y"], "y_mask": sample["y_mask"],
        "days": days_to_targets(sample),
        "month": np.array([int(d[5:7]) for d in sample["meta"]["target_dates"]]),
        "hist_end": np.datetime64(str(hist_end)[:10], "D"),
    }


def _stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


# --- Metriche sull'NDVI (con le funzioni del progetto) --------------------------------

def _ndvi_mask(d, select=None):
    """y_mask che tiene solo l'NDVI e, se dato, solo gli elementi (finestra, step) di select."""
    mask = d["y_mask"].copy()
    mask[..., np.arange(len(INDEX_NAMES)) != NDVI] = True
    if select is not None:
        mask[..., NDVI] |= ~select
    return mask


def _metrics(d, pred, quantiles, select=None):
    """MAE della mediana, coverage 0.1-0.9 e CRPS dell'NDVI, con metrics.py dei docenti."""
    values = evaluate_predictions(pred, d["y"], _ndvi_mask(d, select), d["naive"], quantiles)
    return {name.lower(): float(values[name][NDVI]) for name in ("MAE", "COVERAGE", "CRPS")}


def _abs_errors(d, pred_median):
    """Errore assoluto dell'NDVI per (finestra, step): (N, 3); i target mancanti valgono NaN."""
    err = np.abs(d["y"][..., NDVI] - pred_median[..., NDVI])
    err[d["y_mask"][..., NDVI]] = np.nan
    return err


def _persistence_errors(d):
    """Errori assoluti NDVI (N, 3) della mediana della persistenza, cioè dell'ultimo valore
    osservato (uguale per i 3 step, offset 0 in Persistence): non dipende dalla stima."""
    return _abs_errors(d, d["last"][:, None, :])


# --- 1. Per fascia di giorni ----------------------------------------------------------

def in_day_bin(days, low, high):
    """True dove i giorni al target cadono nella fascia [low, high] (estremi compresi)."""
    return (days >= low) & (days <= high)


def _report_by_days(data, preds, quantiles):
    print("1) Persistenza, NDVI su tutti gli step: MAE (coverage 0.1-0.9) e MAE per fascia di giorni")
    print(f"   {'insieme':12s} {'tutti':>16s} " + " ".join(f"{b[0]:>7s}" for b in DAY_BINS)
          + f" {'quota <=10':>10s} {'coverage <=10':>13s}")
    for name, d in data.items():
        m = _metrics(d, preds[name], quantiles)
        bins = [_metrics(d, preds[name], quantiles, in_day_bin(d["days"], lo, hi))["mae"] for _, lo, hi in DAY_BINS]
        short = in_day_bin(d["days"], *DAY_BINS[0][1:])
        cov_short = _metrics(d, preds[name], quantiles, short)["coverage"]
        print(f"   {name:12s} {m['mae']:7.4f} ({m['coverage']:5.1%}) " + " ".join(f"{v:7.4f}" for v in bins)
              + f" {short.mean():10.0%} {cov_short:13.1%}")


# --- 2. Scomposizione del divario tra val-zone e ood-t ---------------------------------

def _reweighted_mae(source, target, keys):
    """MAE di source pesato con la distribuzione di target sulle celle `keys` (es. giorni, mese).

    Ogni cella di target pesa quanto la sua quota; le celle che source non ha si escludono
    e i pesi si rinormalizzano. Risponde a: "quanto varrebbe il MAE di source se avesse
    gli stessi orizzonti (e mesi) di target?".
    """
    def cells(d):
        err = _persistence_errors(d)
        valid = ~np.isnan(err)
        key = np.stack([k(d)[valid] for k in keys], axis=-1)
        return key, err[valid]

    src_key, src_err = cells(source)
    tgt_key, _ = cells(target)
    src_cells = {}
    for k, e in zip(map(tuple, src_key), src_err):
        src_cells.setdefault(k, []).append(e)
    tgt_cells, counts = np.unique(tgt_key, axis=0, return_counts=True)
    present = [(tuple(k), c) for k, c in zip(tgt_cells, counts) if tuple(k) in src_cells]
    weight = np.array([c for _, c in present], dtype=np.float64)
    mae = np.array([np.mean(src_cells[k]) for k, _ in present])
    return float((weight * mae).sum() / weight.sum()), weight.sum() / counts.sum()


def _report_decomposition(val_zone, ood_t):
    days = lambda d: np.minimum(d["days"], DAY_CAP)     # noqa: E731 (chiavi delle celle)
    month = lambda d: d["month"]                          # noqa: E731
    base = _reweighted_mae(val_zone, val_zone, [days])[0]
    by_days, cov_d = _reweighted_mae(val_zone, ood_t, [days])
    by_days_month, cov_dm = _reweighted_mae(val_zone, ood_t, [days, month])
    target = _reweighted_mae(ood_t, ood_t, [days])[0]
    print("\n2) Divario val-zone -> ood-t (MAE NDVI della persistenza)")
    print(f"   val-zone {base:.4f} -> con i giorni di ood-t {by_days:.4f} -> con giorni e mesi di ood-t "
          f"{by_days_month:.4f} -> ood-t {target:.4f}")
    print(f"   quota di ood-t coperta dalle celle di val-zone: {cov_d:.0%} (giorni), {cov_dm:.0%} (giorni e mese)")
    print(f"   parti del divario: orizzonte {by_days - base:+.4f}, stagione {by_days_month - by_days:+.4f}, "
          f"anno e regione {target - by_days_month:+.4f}")


# --- 3. Tile di val-zone ed estrazioni a caso -----------------------------------------

def _tile_sums(d):
    """Per tile: (somma degli errori assoluti NDVI della persistenza, numero di target, finestre)."""
    err = _persistence_errors(d)
    out = {}
    for tile in np.unique(d["tile"]):
        e = err[d["tile"] == tile]
        out[tile] = (np.nansum(e), np.sum(~np.isnan(e)), len(e))
    return out


def _pooled(sums, tiles):
    return sum(sums[t][0] for t in tiles) / sum(sums[t][1] for t in tiles)


def _report_tiles(train_all, val_zone, max_tile_windows, rng):
    sums = _tile_sums(train_all)
    big = [t for t, s in sums.items() if s[2] > max_tile_windows]
    small = [t for t, s in sums.items() if s[2] <= max_tile_windows]
    zone_tiles = list(np.unique(val_zone["tile"]))
    zone_mae = _pooled(sums, zone_tiles)
    per_tile = lambda tiles: np.mean([sums[t][0] / sums[t][1] for t in tiles])   # noqa: E731
    draws = np.array([_pooled(sums, rng.choice(small, len(zone_tiles), replace=False)) for _ in range(N_DRAWS)])
    print(f"\n3) Tile di train (persistenza, MAE NDVI): {len(big)} grandi (> {max_tile_windows} finestre), "
          f"{len(small)} piccole")
    print(f"   MAE medio per tile: grandi {per_tile(big):.4f}, piccole {per_tile(small):.4f}")
    print(f"   val-zone ({len(zone_tiles)} tile piccole): {zone_mae:.4f}; {N_DRAWS} estrazioni a caso di "
          f"{len(zone_tiles)} tile piccole: media {draws.mean():.4f}, 95% tra {np.percentile(draws, 2.5):.4f} e "
          f"{np.percentile(draws, 97.5):.4f}, <= val-zone nel {np.mean(draws <= zone_mae):.1%} dei casi")
    err = _persistence_errors(train_all)
    late = train_all["hist_end"] >= VAL_TIME_START
    year_2020 = train_all["hist_end"] >= np.datetime64("2020-01-01")
    for name, sel in ((f"storia che finisce dal {VAL_TIME_START}", late), ("storia che finisce nel 2020", year_2020)):
        months = sorted({int(str(m)[5:7]) for m in train_all["hist_end"][sel].astype("datetime64[M]")})
        print(f"   val-tempo, {name}: {sel.sum()} finestre, MAE {np.nanmean(err[sel]):.4f} (mesi {months})")


# --- 4. Persistenza con offset per fascia di giorni ------------------------------------

def _bin_index(days):
    out = np.full(days.shape, -1)
    for b, (_, lo, hi) in enumerate(DAY_BINS):
        out[in_day_bin(days, lo, hi)] = b
    return out


def _day_offset_predictions(data, quantiles):
    """Come la persistenza, ma gli offset dipendono dalla fascia di giorni invece che dallo step:
    quantili dei residui della parte train per (fascia, indice)."""
    train = data["parte train"]
    residuals = (train["y"] - train["last"][:, None, :]).astype(np.float64)
    residuals[train["y_mask"]] = np.nan
    bins = _bin_index(train["days"])
    offsets = np.stack([np.nanquantile(residuals[bins == b], quantiles, axis=0).T     # (3 indici, Q)
                        for b in range(len(DAY_BINS))])
    offsets[..., list(quantiles).index(MEDIAN)] = 0.0
    return {name: (d["last"][:, None, :, None] + offsets[_bin_index(d["days"])]).astype(np.float32)
            for name, d in data.items()}


def _report_day_offsets(data, preds, quantiles):
    by_days = _day_offset_predictions(data, quantiles)
    print("\n4) Persistenza con offset per fascia di giorni invece che per step (NDVI): coverage e CRPS")
    for name, d in data.items():
        a, b = _metrics(d, preds[name], quantiles), _metrics(d, by_days[name], quantiles)
        print(f"   {name:12s} coverage {a['coverage']:5.1%} -> {b['coverage']:5.1%}   "
              f"CRPS {a['crps']:.4f} -> {b['crps']:.4f} ({b['crps'] / a['crps'] - 1:+.1%})")


# --- 5. Regola 1: confronti appaiati ---------------------------------------------------

def _load_qr(val_zone, qr_path):
    """Mediana NDVI della quantile regression per le finestre di val-zone, nello stesso ordine."""
    try:
        saved = load_predictions(qr_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"{qr_path} non esiste: lancia prima `python -m src.main baseline quantreg`") from None
    position = {(a, int(i)): k for k, (a, i) in enumerate(zip(saved["area"], saved["idx"]))}
    order = [position[(a, int(i))] for a, i in zip(val_zone["tile"], val_zone["idx"])]
    assert np.allclose(saved["y"][order], val_zone["y"], equal_nan=True), "previsioni salvate non allineate ai dati"
    return median_forecast(saved["pred"][order], saved["quantiles"])


def paired_tile_bootstrap(tile_ids, values_a, values_b, rng, n_draws=N_DRAWS):
    """Confronto appaiato (b - a) su valori per target con bootstrap sulle tile.

    tile_ids: (N,) nome della tile di ogni finestra;
    values_a, values_b: array con prima dimensione N e stesse posizioni NaN (target mancanti);
    rng: generatore NumPy per il campionamento delle tile con reinserimento.
    Restituisce un dizionario con `n_tiles`, `mean_a`, `mean_b`, `diff` (b - a),
    `per_tile_a`, `ci_a` e `ci_diff` (intervalli al 95%: 2.5 e 97.5 percentile).
    """
    tile_ids = np.asarray(tile_ids)
    values_a = np.asarray(values_a)
    values_b = np.asarray(values_b)
    if values_a.shape != values_b.shape or len(tile_ids) != len(values_a):
        raise ValueError(f"forme incompatibili: tile_ids {tile_ids.shape}, a {values_a.shape}, b {values_b.shape}")
    if not np.array_equal(np.isnan(values_a), np.isnan(values_b)):
        raise ValueError("values_a e values_b devono avere NaN esattamente nelle stesse posizioni")
    tiles = np.unique(tile_ids)
    sums = {t: (np.nansum(values_a[tile_ids == t]), np.nansum(values_b[tile_ids == t]),
                np.sum(~np.isnan(values_a[tile_ids == t]))) for t in tiles}
    per_tile_a = [s[0] / s[2] for s in sums.values()]
    boot_a, boot_diff = [], []
    for _ in range(n_draws):
        draw = rng.choice(tiles, len(tiles), replace=True)
        n = sum(sums[t][2] for t in draw)
        a, b = sum(sums[t][0] for t in draw) / n, sum(sums[t][1] for t in draw) / n
        boot_a.append(a)
        boot_diff.append(b - a)
    total_a, total_b = float(np.nanmean(values_a)), float(np.nanmean(values_b))
    return {
        "n_tiles": len(tiles),
        "mean_a": total_a,
        "mean_b": total_b,
        "diff": total_b - total_a,
        "per_tile_a": per_tile_a,
        "ci_a": (float(np.percentile(boot_a, 2.5)), float(np.percentile(boot_a, 97.5))),
        "ci_diff": (float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))),
    }


def _report_paired(val_zone, pred, quantiles, qr_path, rng):
    err_p = _abs_errors(val_zone, median_forecast(pred, quantiles))
    err_q = _abs_errors(val_zone, _load_qr(val_zone, qr_path))
    res = paired_tile_bootstrap(val_zone["tile"], err_p, err_q, rng)
    print(f"\n5) Regola 1, val-zone ({res['n_tiles']} tile), MAE NDVI: "
          f"per tile da {min(res['per_tile_a']):.3f} a {max(res['per_tile_a']):.3f}")
    print(f"   persistenza {res['mean_a']:.4f}, bootstrap sulle tile 95% tra {res['ci_a'][0]:.4f} e "
          f"{res['ci_a'][1]:.4f}")
    print(f"   quantile regression - persistenza (appaiato): {res['diff']:+.4f}, 95% tra "
          f"{res['ci_diff'][0]:+.4f} e {res['ci_diff'][1]:+.4f}")


# --- 6. Regola 2: non calibrare gli intervalli su val-zone -----------------------------

def _scaled(model, d, factor):
    """Persistenza con gli offset (cioè l'intervallo) moltiplicati per factor."""
    return (d["last"][:, None, :, None] + factor * model.offsets).astype(np.float32)


def _factor_for_coverage(model, d, quantiles, coverage=TARGET_COVERAGE, low=0.2, high=4.0, steps=40):
    """Fattore che dà la coverage richiesta (la coverage cresce con il fattore): bisezione."""
    for _ in range(steps):
        mid = (low + high) / 2
        low, high = (mid, high) if _metrics(d, _scaled(model, d, mid), quantiles)["coverage"] < coverage else (low, mid)
    return (low + high) / 2


def _report_calibration(data, model, quantiles):
    factor = _factor_for_coverage(model, data[VAL_ZONE], quantiles)
    print(f"\n6) Regola 2: per avere {TARGET_COVERAGE:.0%} di coverage NDVI su val-zone gli intervalli della "
          f"persistenza vanno moltiplicati per {factor:.2f}. Sui test:")
    for name in TEST_SPLITS:
        d = data[name]
        a, b = _metrics(d, _scaled(model, d, 1.0), quantiles), _metrics(d, _scaled(model, d, factor), quantiles)
        print(f"   {name:6s} coverage {a['coverage']:5.1%} -> {b['coverage']:5.1%}, CRPS {a['crps']:.4f} -> "
              f"{b['crps']:.4f} ({b['crps'] / a['crps'] - 1:+.1%}); fattore per {TARGET_COVERAGE:.0%} su "
              f"{name}: {_factor_for_coverage(model, d, quantiles):.2f}")
