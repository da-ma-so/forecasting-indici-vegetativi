"""Valutazione dei checkpoint (comando `evaluate`).

Per un checkpoint (src/models/checkpoint.py):
1. ricostruisce il modello dalla config salvata nel file e lo porta in eval;
2. produce le previsioni in scala originale sugli insiemi chiesti (PREDICTION_SETS di
   src/models/baselines.py: validation, id, ood-s, ood-t e le aree escluse per la calibrazione) e le
   salva in predictions/<nome del file>/<insieme>.npz, formato di docs/formato-previsioni.md;
3. riscrive la tabella comparativa results/checkpoint.md e .csv: una riga per indice per ogni
   modello con previsioni sulla validation (baseline, prima run e tutti i checkpoint già
   valutati), su validation intera, val-zone e val-cubi, con metrics.py dei docenti (src/evaluation/metrics.py).

Regola del progetto: la tabella serve a scegliere, quindi sta solo sulla validation. id,
ood-s e ood-t si calcolano solo se chiesti (`--splits id ood-s ood-t`, per il modello
finale): le previsioni si salvano e le metriche si stampano, ma non entrano nella tabella.
"""

from pathlib import Path

from src.models.baselines import BASELINES, PREDICTION_SETS
from src.models.checkpoint import load_checkpoint
from src.data import TRAIN, VAL_CUBI, VAL_ZONE, VALIDATION, WindowDataset, fill_table_for, make_loader
from src.evaluation.metrics import window_metric_rows, write_table_csv, write_table_markdown
from src.evaluation.predictions import build_predictions, load_predictions, write_predictions
from src.training.train import predict

TABLE_NAME = "checkpoint"
TABLE_SETS = (VALIDATION, VAL_ZONE, VAL_CUBI)    # righe della tabella: validation intera e le sue parti


def evaluate_checkpoint(path, data_dir, scaler, labels, batch_size, device, predictions_dir, set_names):
    """Previsioni del checkpoint sugli insiemi `set_names`, salvate in predictions_dir/<nome>/.

    Il nome del modello è quello del file senza estensione (es. checkpoints/run3.pt -> run3).
    Restituisce (nome, info del checkpoint).
    """
    unknown = [s for s in set_names if s not in PREDICTION_SETS]
    if unknown:
        raise ValueError(f"insiemi sconosciuti {unknown}: scegli tra {list(PREDICTION_SETS)}")
    name = Path(path).stem
    if name in BASELINES:
        raise ValueError(f"il nome '{name}' è quello di una baseline: rinomina il file del checkpoint")
    model, info = load_checkpoint(path, scaler, device)
    fill_table = fill_table_for(info["model"], data_dir, labels, scaler)   # come in training
    for set_name in set_names:
        split, part = PREDICTION_SETS[set_name]
        use_labels = labels if split == TRAIN else None
        normalized = WindowDataset(data_dir, split, scaler, part=part, labels=use_labels, fill_table=fill_table)
        raw = WindowDataset(data_dir, split, None, part=part, labels=use_labels)
        data = dataset_predictions(model, info["quantiles"], normalized, raw, scaler, batch_size, device, set_name)
        write_predictions(Path(predictions_dir) / name / f"{set_name}.npz", data)
        print(f"  {name} su {set_name}: {len(raw)} finestre")
    return name, info


def dataset_predictions(model, quantiles, normalized, raw, scaler, batch_size, device, set_name):
    """Previsioni di una rete sulle finestre di un dataset, nel formato delle previsioni.

    normalized, raw: lo stesso WindowDataset con lo scaler di train (input del modello) e senza
    scaler (target e persistenza in scala originale, per il file). Devono avere le stesse
    finestre nello stesso ordine, altrimenti previsioni e target finirebbero su righe diverse.
    """
    if normalized.windows != raw.windows:
        raise RuntimeError(f"{set_name}: i due dataset non hanno le finestre nello stesso ordine")
    pred = predict(model, make_loader(normalized, batch_size, shuffle=False), scaler, device)
    return build_predictions(pred, [raw[k] for k in range(len(raw))], quantiles, name=set_name)


def models_with_validation(predictions_dir):
    """Modelli da mettere in tabella: baseline per prime, poi le altre cartelle con validation.npz."""
    found = {p.parent.name for p in Path(predictions_dir).glob(f"*/{VALIDATION}.npz")}
    return [*(b for b in BASELINES if b in found), *sorted(found - set(BASELINES))]


def comparison_rows(predictions_dir):
    """Righe della tabella comparativa: ogni modello con la validation salvata, per insieme e indice."""
    models = models_with_validation(predictions_dir)
    data = {m: load_predictions(Path(predictions_dir) / m / f"{VALIDATION}.npz") for m in models}
    return [row for set_name in TABLE_SETS for m in models
            for row in window_metric_rows(data[m], m, set_name)]


def write_comparison(predictions_dir, results_dir, shown_dir):
    """Riscrive results/checkpoint.md e .csv e li stampa."""
    rows = comparison_rows(predictions_dir)
    note = ("Metriche in scala originale per indice sulla sola validation (mai id, ood-s, ood-t), una "
            "riga per ogni modello con previsioni salvate. Calcolate con `python -m src.main evaluate` "
            "(src/evaluation/metrics.py). Per confrontare due modelli vale la regola sulle stesse finestre di "
            "docs/baseline.md, non la sola differenza dei numeri.")
    write_table_markdown(rows, Path(results_dir) / f"{TABLE_NAME}.md", "Checkpoint: metriche sulla validation", note)
    write_table_csv(rows, Path(results_dir) / f"{TABLE_NAME}.csv")
    print("\n" + (Path(results_dir) / f"{TABLE_NAME}.md").read_text(encoding="utf-8"))
    print(f"Tabella in {shown_dir}/{TABLE_NAME}.md e {TABLE_NAME}.csv")
    return rows


def print_test_metrics(name, predictions_dir, set_names):
    """Metriche dei soli insiemi di test chiesti, a schermo (non entrano nella tabella)."""
    for set_name in set_names:
        print_metrics(load_predictions(Path(predictions_dir) / name / f"{set_name}.npz"), name, set_name)


def print_metrics(data, name, set_name):
    """Stampa le metriche dei docenti per indice di un file di previsioni già letto."""
    for row in window_metric_rows(data, name, set_name):
        values = "  ".join(f"{k} {v:.4f}" for k, v in row.items() if k not in ("modello", "insieme", "indice", "finestre"))
        print(f"{set_name:6s} {row['indice']:5s} ({row['finestre']} finestre)  {values}")


def run_evaluate(path, data_dir, scaler, labels, cfg, device, set_names, predictions_dir, results_dir):
    """Comando `evaluate`: previsioni del checkpoint e tabella comparativa (sulla sola validation).

    Se `set_names` non contiene la validation, la tabella si riscrive comunque con i modelli già
    valutati; se contiene id, ood-s o ood-t, le loro metriche si stampano soltanto.
    """
    print(f"Checkpoint {path}")
    name, info = evaluate_checkpoint(path, data_dir, scaler, labels, cfg["train"]["batch_size"], device,
                                     predictions_dir, set_names)
    print(f"  epoca {info['epoch']}, loss di validation {info['val_loss']}, modello {info['model']}")
    tests = [s for s in set_names if s != VALIDATION]
    if tests:
        print("\nInsiemi di test (solo a schermo, fuori dalla tabella di scelta):")
        print_test_metrics(name, predictions_dir, tests)
    if VALIDATION in set_names:
        print()
        write_comparison(predictions_dir, results_dir, cfg["paths"]["results"])
