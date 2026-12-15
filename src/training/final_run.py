"""Run finale riproducibile (comando `finale`).

Rifà il modello finale dal piano finale.yaml, in quattro passi:
1. allena una rete per ogni seed con gli iperparametri del piano (lo stesso training di
   `train` e del tuning), oppure, con `--da-checkpoint`, usa i checkpoint già salvati dopo
   aver controllato che descrivano la stessa rete del piano;
2. valuta ogni rete su tutti gli insiemi (validation, aree escluse, id, ood-s, ood-t);
3. fa l'ensemble (media delle previsioni delle reti);
4. calibra gli intervalli dell'ensemble sulle aree escluse dal filtro.
Scrive results/finale/riepilogo.md con epoca, loss di validation e impronta SHA-256 di ogni
checkpoint e, con `--confronta`, la differenza massima dei pesi con altri checkpoint (0 =
run riprodotta in modo esatto), e results/finale/metriche.md (e .csv) con le metriche del
modello finale su validation, id, ood-s e ood-t accanto alle baseline di riferimento
(persistenza e quantile regression; le loro previsioni si calcolano se mancano) e all'ensemble
senza calibrazione, per leggere l'effetto della calibrazione. Ogni passo
chiama le funzioni dei comandi singoli: nessuna logica è copiata.
"""

from pathlib import Path

from src.evaluation.calibration import CALIBRATED_SUFFIX, run_excluded_calibration
from src.evaluation.evaluate import evaluate_checkpoint, print_test_metrics
from src.reporting.errors import markdown_table
from src.reporting.metric_tables import PERSISTENCE, check_persistence_mase
from src.training.full_run import run_training
from src.training.tuning_run import run_name
from src.models.baselines import EVAL_SETS, PREDICTION_SETS, run_baseline
from src.models.checkpoint import file_sha256, max_weight_difference, read_checkpoint
from src.config import project_path, set_seed
from src.evaluation.ensemble import run_ensemble
from src.training.final_plan import member_config
from src.evaluation.metrics import index_mean_rows, metrics_table, write_table_csv, write_table_markdown

FINAL_DIR = "finale"   # sottocartella di checkpoints/, predictions/ e results/ delle reti finali
SUMMARY_FILE = "riepilogo.md"
SUMMARY_COLUMNS = ["rete", "seed", "epoca", "loss di validation", "sha256", "diff. max pesi"]
METRICS_TABLE = "metriche"   # results/finale/metriche.md e .csv
# Baseline accanto al modello finale nella tabella: la persistenza (riferimento della MASE) e
# la quantile regression (la baseline migliore sulla validation, results/baseline.md).
REFERENCE_BASELINES = (PERSISTENCE, "quantreg")


def run_final(plan, data_dir, scaler, labels, cfg, device, dirs, from_checkpoints=None, compare_with=None):
    """Comando `finale`: reti, previsioni, ensemble e calibrazione. Restituisce il nome del modello finale.

    dirs: {"checkpoints", "predictions", "results"} (cartelle base della config).
    from_checkpoints: cartella con i checkpoint <config>-seed<seed>.pt da usare senza allenare.
    compare_with: cartella con checkpoint degli stessi nomi da confrontare peso per peso.
    """
    members_dir = Path(dirs["predictions"]) / FINAL_DIR
    rows = []
    for seed in plan["seeds"]:
        name = run_name(plan["config"], seed)
        member_cfg = member_config(plan, cfg, seed)
        if from_checkpoints is None:
            checkpoint = _train_member(name, seed, member_cfg, data_dir, scaler, labels, device, dirs)
        else:
            checkpoint = Path(from_checkpoints) / f"{name}.pt"
            check_same_network(checkpoint, member_cfg)
        evaluate_checkpoint(checkpoint, data_dir, scaler, labels, member_cfg["train"]["batch_size"], device,
                            members_dir, list(PREDICTION_SETS))
        rows.append(summary_row(name, seed, checkpoint, compare_with))

    members = [f"{FINAL_DIR}/{row['rete']}" for row in rows]
    run_ensemble(members, plan["ensemble"], dirs["predictions"])
    run_excluded_calibration([plan["ensemble"]], dirs["predictions"], dirs["results"], cfg["seed"])
    final_name = _final_model_name(plan["ensemble"], dirs["predictions"])
    path = write_summary(rows, plan, final_name, Path(dirs["results"]) / FINAL_DIR)
    print(f"\nModello finale: predictions/{final_name}/")
    print_test_metrics(final_name, dirs["predictions"], list(EVAL_SETS))
    ensure_baselines(REFERENCE_BASELINES, data_dir, cfg, dirs["predictions"])
    references = [*REFERENCE_BASELINES, *uncalibrated_reference(plan["ensemble"], final_name)]
    table = write_final_metrics(final_name, references, dirs["predictions"], Path(dirs["results"]) / FINAL_DIR)
    print(f"\nRiepilogo in {path}, metriche in {table}")
    return final_name


def ensure_baselines(names, data_dir, cfg, predictions_dir):
    """Calcola le previsioni delle baseline che mancano in predictions/ (come il comando `baseline`).

    Da un clone pulito predictions/ è vuota: senza questo passo la tabella del modello finale
    non avrebbe i riferimenti. Le baseline già salvate non si ricalcolano.
    """
    for name in names:
        if all((Path(predictions_dir) / name / f"{s}.npz").exists() for s in EVAL_SETS):
            continue
        print(f"Previsioni di {name} mancanti: le calcolo (come `python -m src.main baseline {name}`)")
        run_baseline(name, data_dir, project_path(cfg["data"]["validation_file"]), cfg["quantiles"], predictions_dir)


def uncalibrated_reference(ensemble, final_name):
    """L'ensemble senza calibrazione come riga in più della tabella, se il modello finale è calibrato.

    La calibrazione è stata decisa dopo aver visto la coverage dei test (docs/training.md,
    "Onestà"): per questo la tabella mostra il modello prima e dopo, così l'effetto della
    calibrazione si legge su ogni insieme. Lista vuota se la calibrazione non è stata adottata.
    """
    return [ensemble] if final_name != ensemble else []


def write_final_metrics(final_name, references, predictions_dir, out_dir):
    """Scrive results/finale/metriche.md e .csv: baseline e modello finale su ogni insieme di EVAL_SETS.

    Una tabella per insieme, con una riga per indice e la riga "media" dei 3 indici (index_mean_rows),
    che è il numero riassunto nel README. Metriche dei docenti in scala originale. Restituisce il
    percorso del Markdown.
    """
    rows = metrics_table(predictions_dir, [*references, final_name], list(EVAL_SETS))
    for row in rows:
        if row["modello"] == PERSISTENCE:
            check_persistence_mase([row["MASE"]], f"{row['insieme']} {row['indice']}")
    rows += index_mean_rows(rows)
    order = {name: k for k, name in enumerate(EVAL_SETS)}
    rows.sort(key=lambda r: order[r["insieme"]])   # stabile: dentro ogni insieme resta l'ordine dei modelli
    note = (f"Scritto da `python -m src.main finale`. Modello finale `{final_name}` (ensemble delle reti di "
            "finale.yaml con gli intervalli calibrati sulle aree escluse) accanto alle baseline e, se calibrato, "
            "all'ensemble senza calibrazione, con metrics.py "
            "dei docenti in scala originale (docs/metriche.md). \"media\" = media semplice dei 3 indici. "
            "Coverage attesa 80%. La validation è l'unico insieme usato per le scelte; id, ood-s e ood-t "
            "sono solo descrittivi.")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{METRICS_TABLE}.md"
    write_table_markdown(rows, path, "Modello finale: metriche", note)
    write_table_csv(rows, out_dir / f"{METRICS_TABLE}.csv")
    return path


def _train_member(name, seed, member_cfg, data_dir, scaler, labels, device, dirs):
    """Allena una rete dell'ensemble con il suo seed; restituisce il percorso del checkpoint."""
    set_seed(seed)
    summary = run_training(data_dir, scaler, labels, member_cfg, name, device,
                           Path(dirs["checkpoints"]) / FINAL_DIR, Path(dirs["results"]) / FINAL_DIR)
    return Path(summary["checkpoint"])


def check_same_network(checkpoint, member_cfg):
    """Si ferma se il checkpoint descrive una rete diversa da quella del piano.

    Il checkpoint salva la sezione `model` della config con cui è stato allenato: deve essere
    uguale a quella del piano, altrimenti l'ensemble mescolerebbe reti diverse senza avviso.
    """
    saved = read_checkpoint(checkpoint)["model"]
    expected = dict(member_cfg["model"])
    if saved != expected:
        diff = {k: (saved.get(k), expected.get(k)) for k in saved.keys() | expected.keys()
                if saved.get(k) != expected.get(k)}
        raise ValueError(f"{checkpoint}: la rete salvata non è quella di finale.yaml. Chiavi diverse "
                         f"(checkpoint, piano): {diff}")


def summary_row(name, seed, checkpoint, compare_with=None):
    """Riga del riepilogo di una rete: epoca, loss, impronta e (se chiesto) differenza dei pesi."""
    state = read_checkpoint(checkpoint)
    loss = "n.d." if state["val_loss"] is None else f"{state['val_loss']:.6f}"
    row = {"rete": name, "seed": seed, "epoca": state["epoch"], "loss di validation": loss,
           "sha256": file_sha256(checkpoint), "diff. max pesi": "-"}
    if compare_with is not None:
        other = read_checkpoint(Path(compare_with) / Path(checkpoint).name)
        # Formato con 3 cifre significative: una differenza di 1e-7 non deve apparire come 0.0000.
        row["diff. max pesi"] = f"{max_weight_difference(state['state_dict'], other['state_dict']):.3g}"
        print(f"{name}: differenza massima dei pesi con {compare_with} = {row['diff. max pesi']} "
              f"(epoca {state['epoch']} contro {other['epoch']})")
    return row


def _final_model_name(ensemble, predictions_dir):
    """Le previsioni calibrate se la calibrazione è stata adottata, altrimenti l'ensemble."""
    calibrated = f"{ensemble}{CALIBRATED_SUFFIX}"
    return calibrated if (Path(predictions_dir) / calibrated).is_dir() else ensemble


def write_summary(rows, plan, final_name, out_dir):
    """Scrive results/finale/riepilogo.md: piano, reti con impronta e cartella del modello finale."""
    params = ", ".join(f"{k} = {v}" for k, v in plan["params"].items())
    lines = ["# Modello finale", "",
             f"Scritto da `python -m src.main finale` (piano in finale.yaml). Configurazione {plan['config']}: "
             f"{params}. Ensemble `{plan['ensemble']}` delle {len(rows)} reti qui sotto, poi calibrazione degli "
             "intervalli sulle aree escluse (results/calibrazione/escluse.md).", "",
             "\"sha256\" è l'impronta del file del checkpoint: chi lo scarica controlla che sia lo stesso. "
             "\"diff. max pesi\" è la massima differenza assoluta con i checkpoint passati a `--confronta` "
             "(0 = run riprodotta in modo esatto).", ""]
    lines += markdown_table(rows, SUMMARY_COLUMNS) + ["", f"Previsioni del modello finale: `predictions/{final_name}/`.", ""]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SUMMARY_FILE
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
