"""Controlli e riepilogo delle previsioni di una baseline (comando `baseline`).

Sulle previsioni salvate da src/models/baselines.py controlla il formato concordato con
`check_predictions` (src/evaluation/predictions.py: chiavi, tipi, forme, quantili non incrociati,
nessun NaN in pred, coerenza di y_mask e days_to_target)
e stampa, per ogni insieme di valutazione, due numeri di controllo in scala originale
calcolati con le funzioni di `src/evaluation/metrics.py`: MAE della mediana per step e indice,
coverage dell'intervallo tra il primo e l'ultimo quantile per indice. Le metriche
ufficiali complete sono stampate dal comando `metriche`.
`metriche` e `baseline` usano lo stesso codice di `src/evaluation/metrics.py`, quindi il
confronto tra la coverage dei due comandi non è più indipendente. Resta invece
indipendente, per la persistenza, il controllo del MAE dell'NDVI contro l'analisi
esplorativa (`EDA_PERSISTENCE_MAE_NDVI`, docs/analisi-dataset.md, sezione 4).
"""

from src.data import INDEX_NAMES, N_STEPS, NDVI, PARTS, TRAIN
from src.evaluation.metrics import evaluate_predictions, nominal_coverage
from src.evaluation.predictions import check_predictions

# MAE della persistenza sull'NDVI per step 1-3, da docs/analisi-dataset.md (sezione 4).
EDA_PERSISTENCE_MAE_NDVI = {
    "id": (0.060, 0.074, 0.088),
    "ood-s": (0.077, 0.096, 0.113),
    "ood-t": (0.062, 0.076, 0.093),
}
EDA_DECIMALS = 3   # l'analisi esplorativa riporta 3 decimali


def report_baseline(name, model, results):
    """Controlla le previsioni di ogni insieme e stampa il riepilogo."""
    if hasattr(model, "offsets"):
        _print_offsets(model)
    if hasattr(model, "tables"):
        _print_climatology(model)
    if hasattr(model, "train_below"):
        _print_quantile_regression(model)
    for set_name, out in results.items():
        check_predictions(out, set_name)
        print(f"\n{set_name}: {len(out['pred'])} finestre")
        for part in _parts(out):
            sel = out["part"] == part if part else slice(None)
            label = f"  [{part}]" if part else ""
            _print_metrics(out["pred"][sel], out["y"][sel], out["y_mask"][sel], out["naive"][sel], out["quantiles"], label)
        if name == "persistence" and set_name in EDA_PERSISTENCE_MAE_NDVI:
            _check_against_eda(set_name, out)


def _print_offsets(model):
    q = model.quantiles
    print(f"Offset stimati sulla parte {TRAIN} (target - ultimo valore), per step:")
    for k, index in enumerate(INDEX_NAMES):
        cells = ["  ".join(f"{model.offsets[s, k, j]:+.3f}" for j in range(len(q))) for s in range(N_STEPS)]
        print(f"  {index:5s} " + " | ".join(cells) + f"   (quantili {list(q)})")


def _print_climatology(model):
    """Osservazioni usate per ogni tabella e, per le classi di Köppen, quanta parte viene dalla globale."""
    print(f"Climatologia stimata sulla parte {TRAIN} (osservazioni uniche (minicubo, data)):")
    for key, n in model.n_observations.items():
        share = model.global_share.get(key)
        note = f", {share:.0%} delle celle (giorno, indice) dalla globale" if share is not None else ""
        print(f"  {key:8s} {n:7d} osservazioni{note}")


def _print_quantile_regression(model):
    """Controllo di convergenza: sulla parte train la quota di target sotto il quantile q
    previsto deve essere circa q (proprietà del minimo della pinball loss)."""
    print(f"Quantile regression: pinball finale sulla parte {TRAIN} {model.train_loss:.5f}")
    for k, index in enumerate(INDEX_NAMES):
        cells = "  ".join(f"q={q:.1f}: {b:.1%}" for q, b in zip(model.quantiles, model.train_below[k]))
        print(f"  {index:5s} target sotto il quantile previsto: {cells}")


def _parts(out):
    """Parti da riportare: per la validation anche val-zone e val-cubi separate."""
    parts = [p for p in PARTS if p in set(out["part"]) and p != TRAIN]
    return [None] + parts if len(parts) > 1 else [None]


def _print_metrics(pred, y, y_mask, naive, quantiles, label):
    pred_mae = evaluate_predictions(pred, y, y_mask, naive, quantiles, by_step=True)["MAE"]
    cov = evaluate_predictions(pred, y, y_mask, naive, quantiles)["COVERAGE"]
    nominal = nominal_coverage(quantiles)
    for k, index in enumerate(INDEX_NAMES):
        steps = " / ".join(f"{m:.3f}" for m in pred_mae[:, k])
        print(f"  {index:5s} MAE mediana step 1/2/3: {steps}   coverage {quantiles[0]:.1f}-{quantiles[-1]:.1f}: "
              f"{cov[k]:.1%} (attesa {nominal:.0%}){label}")


def _check_against_eda(set_name, out):
    """MAE dell'NDVI uguale a quello dell'analisi esplorativa, ai 3 decimali riportati."""
    per_step = evaluate_predictions(out["pred"], out["y"], out["y_mask"], out["naive"], out["quantiles"],
                                    by_step=True)["MAE"][:, NDVI]
    got = tuple(round(float(m), EDA_DECIMALS) for m in per_step)
    assert got == EDA_PERSISTENCE_MAE_NDVI[set_name], \
        f"{set_name}: MAE NDVI {got}, l'analisi esplorativa dà {EDA_PERSISTENCE_MAE_NDVI[set_name]}"
    print(f"  NDVI uguale all'analisi esplorativa {got}: ok")
