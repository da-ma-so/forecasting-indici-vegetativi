"""Tabella delle ablation: ensemble di ogni ablation contro l'ensemble base, sulla validation.

    python -m src.main ablazioni

Non allena niente: legge le previsioni già salvate (`predictions/<modello>/validation.npz`) delle
9 run delle ablation (3 per ablation, seed 42, 1, 2), dei loro ensemble e dell'ensemble base
(config-22, senza calibrazione degli intervalli), e scrive in results/ablazioni/:

- ablazioni.md e .csv: metriche dei docenti per indice sulla validation, un ensemble per riga;
- seed.csv: pinball media dei 3 indici di ogni seed, per vedere il rumore tra seed;
- appaiato.csv: differenza appaiata con l'ensemble base (MAE e CRPS, bootstrap sulle tile al 95%).

Solo validation: le ablation servono a capire cosa conta, non a scegliere il modello (scelta già
fatta), e id, ood-s e ood-t non si usano per decidere.
"""

from pathlib import Path

import numpy as np

from src.reporting.errors import align_to, load_validation, markdown_table, paired_rows
from src.data import VALIDATION
from src.evaluation.metrics import evaluate_file, index_mean_rows, metrics_table, write_table_csv, write_table_markdown

OUT_DIR = "ablazioni"             # sottocartella di results/
BASE = "ens-base"                 # ensemble dei 3 seed di config-22, non calibrato (come le ablation)
BASE_MEMBERS = tuple(f"tuning/config-22-seed{seed}" for seed in (42, 1, 2))
# ablation: nome dell'ensemble, opzione cambiata e domanda a cui risponde (docs/training.md)
ABLATIONS = (
    ("ens-abl-senza-residuo", "model.residual=false", "quanto vale il residuo sulla persistenza?"),
    ("ens-abl-senza-orizzonte", "model.horizon_input=false", "serve dire alla rete quanto è lontano il target?"),
    ("ens-abl-fusione-concat", "model.fusion=concat", "meglio passare lo stato o concatenare i due rami?"),
)
SEED_SUFFIXES = ("seed42", "seed1", "seed2")
PAIRED_COLUMNS = ["modello", "insieme", "indice", "tile", "diff MAE", "MAE da", "MAE a", "diff CRPS", "CRPS da",
                  "CRPS a"]


def ablation_members(ensemble):
    """Nomi delle 3 run (una per seed) di un ensemble delle ablation: 'ens-abl-x' -> 'abl-x-seed42', ..."""
    stem = ensemble.removeprefix("ens-")
    return tuple(f"{stem}-{suffix}" for suffix in SEED_SUFFIXES)


def seed_rows(models_members, predictions_dir):
    """Righe con la pinball media dei 3 indici di ogni run (validation), per misurare il rumore tra seed.

    models_members: {ensemble: (run, ...)}. Chiavi: modello (ensemble), run, pinball.
    """
    rows = []
    for ensemble, members in models_members.items():
        for member in members:
            values, _ = evaluate_file(Path(predictions_dir) / member / f"{VALIDATION}.npz")
            rows.append({"modello": ensemble, "run": member, "PINBALL": float(np.mean(values["PINBALL"]))})
    return rows


def seed_summary(rows):
    """Per ogni ensemble: pinball media dei seed e differenza tra il seed migliore e il peggiore."""
    summary = []
    for ensemble in dict.fromkeys(r["modello"] for r in rows):
        values = np.array([r["PINBALL"] for r in rows if r["modello"] == ensemble])
        summary.append({"modello": ensemble, "pinball media seed": float(values.mean()),
                        "spread seed": float(values.max() - values.min())})
    return summary


def run_ablations(predictions_dir, results_dir, seed):
    """Scrive in results/ablazioni/ la tabella, il rumore tra seed e il confronto appaiato con l'ensemble base."""
    predictions_dir, out_dir = Path(predictions_dir), Path(results_dir) / OUT_DIR
    ensembles = [BASE] + [name for name, _, _ in ABLATIONS]
    members = {BASE: BASE_MEMBERS, **{name: ablation_members(name) for name, _, _ in ABLATIONS}}

    metrics = metrics_table(predictions_dir, ensembles, [VALIDATION])
    metrics += index_mean_rows(metrics)
    seeds = seed_rows(members, predictions_dir)
    base_data = load_validation(predictions_dir, BASE)
    paired = []
    for name, _, _ in ABLATIONS:
        data = load_validation(predictions_dir, name)
        paired += [{"modello": name, **row} for row in paired_rows(data, align_to(data, base_data), seed)]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_table_csv(metrics, out_dir / "ablazioni.csv")
    write_table_csv(seeds, out_dir / "seed.csv")
    write_table_csv(paired, out_dir / "appaiato.csv")
    write_report(metrics, seed_summary(seeds), paired, out_dir / "ablazioni.md")
    print((out_dir / "ablazioni.md").read_text(encoding="utf-8"))
    print(f"Tabelle in {out_dir}/ (ablazioni.md, ablazioni.csv, seed.csv, appaiato.csv)")


def write_report(metrics, summary, paired, path):
    """Scrive ablazioni.md: metriche per indice, rumore tra seed e differenza appaiata con l'ensemble base."""
    lines = ["# Ablation sulla validation", "",
             f"Scritto da `python -m src.main ablazioni`, senza rifare le run. Riferimento: `{BASE}`, ensemble dei "
             "3 seed di config-22 (GRU, hidden 128, 2 strati, dropout 0,17, futuro bidirezionale, lr 0,001). Ogni "
             "ablation ha gli stessi iperparametri e gli stessi 3 seed, cambia una sola opzione; l'ensemble è la "
             "media dei 3 seed. Nessun modello è calibrato (la calibrazione sulle aree escluse è solo del modello "
             "finale), quindi la coverage è sotto l'80% per tutti. Metriche dei docenti in scala originale. Le "
             "ablation si valutano solo sulla validation.", "",
             "| ablation | opzione | domanda |", "|---|---|---|"]
    lines += [f"| {name} | `{option}` | {question} |" for name, option, question in ABLATIONS]
    metrics_path = Path(path).with_suffix(".tmp")
    write_table_markdown(metrics, metrics_path, "Metriche per indice")
    lines += ["", *metrics_path.read_text(encoding="utf-8").splitlines()[2:]]
    metrics_path.unlink()
    lines += ["## Rumore tra seed", "",
              "Pinball media dei 3 indici di ogni seed; lo spread è la differenza tra il seed migliore e il peggiore. "
              "Una differenza tra ensemble più piccola dello spread non è un miglioramento.", ""]
    lines += markdown_table(summary, ["modello", "pinball media seed", "spread seed"]) + [""]
    lines += ["## Differenza appaiata con l'ensemble base (bootstrap sulle tile, 95%)", "",
              f"Differenza = ablation - {BASE}: negativa = l'ablation sbaglia meno. Un intervallo che contiene 0 "
              "non è una differenza.", ""]
    lines += markdown_table(paired, PAIRED_COLUMNS) + [""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
