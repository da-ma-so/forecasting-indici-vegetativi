"""Tuning degli iperparametri con la ricerca casuale (comando `tune`).

Legge il piano (tuning.yaml), estrae le configurazioni (src/training/tuning.py) e per ognuna:
1. allena con `run_training`, lo stesso training del comando `train` (arresto anticipato
   sulla validation, checkpoint dell'epoca migliore, curve);
2. calcola le metriche in scala originale sulla SOLA validation (src/evaluation/metrics.py);
3. salva il risultato in results/tuning/run/<run>.json.
Poi rilancia le configurazioni migliori con i seed extra e sceglie il vincitore sulla
media dei seed. id, ood-s e ood-t non si toccano mai.

Ripresa: se il comando si interrompe, rilanciandolo le run con il file .json già scritto
si saltano. Il piano e le parti della config che contano sono salvati con la loro
impronta in results/tuning/piano.json: se sono cambiati, il comando si ferma invece di
mescolare run non confrontabili.

Uscite in results/tuning/: configurazioni.md e .csv (tutte le run con il seed base, dalla
migliore), vincitore.md (le migliori con tutti i seed e il vincitore), le curve di ogni
run in training/<run>/. Checkpoint in checkpoints/tuning/, previsioni in predictions/tuning/.
"""

import json
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import evaluate_checkpoint
from src.training.full_run import run_training
from src.config import get_by_path, project_path, set_seed
from src.data import INDEX_NAMES, VALIDATION
from src.evaluation.metrics import (ALL_METRICS, format_metric, window_metric_rows,
                         write_table_csv)
from src.evaluation.predictions import load_predictions
from src.training.tuning import (apply_params, choose_winner, edge_warnings, plan_fingerprint,
                        rank_configurations, sample_configurations, seed_summary)

TUNING_DIR = "tuning"            # sottocartella di default di results/, checkpoints/ e predictions/
RUNS_DIR = "run"                 # un .json per run dentro results/tuning/
PLAN_FILE = "piano.json"
TABLE_METRICS = ("PINBALL", "CRPS", "MASE", "COVERAGE")   # colonne della tabella in Markdown
# File il cui contenuto cambia i risultati senza cambiare config.yaml (la validation)
DATA_FILE_KEYS = ("data.validation_file",)


def run_name(config, seed):
    """Nome di una run: configurazione e seed, es. "config-07-seed42"."""
    return f"{config}-seed{seed}"


def run_tuning(plan, data_dir, scaler, labels, cfg, device, dirs, name=TUNING_DIR, interval=None):
    """Tutto il tuning; restituisce il nome della configurazione vincitrice.

    dirs: {"checkpoints", "results", "predictions"}, le cartelle di base della config
    (le run vanno nella sottocartella `name` di ognuna). Un nome diverso per ogni piano
    tiene separati tuning diversi (per esempio quello di una variante del modello).
    interval: estremi inclusivi (a partire da 1) delle run iniziali da eseguire.
    Con un intervallo la selezione finale viene rimandata al lancio completo.
    """
    out_dir = Path(dirs["results"]) / name
    configurations = sample_configurations(plan)
    if interval is not None:
        first, last = interval
        if not 1 <= first <= last <= len(configurations):
            raise ValueError(f"intervallo {first}-{last}: usa indici inclusi tra 1 e {len(configurations)}")
    _check_or_save_plan(out_dir / PLAN_FILE, plan, cfg, configurations)
    runner = _Runner(data_dir, scaler, labels, cfg, device, dirs, name)
    metric = plan["selection"]["metric"]

    if interval is not None:
        print(f"Tuning parziale: configurazioni {first}-{last} con seed {cfg['seed']}")
        for configuration in configurations[first - 1:last]:
            runner.result(configuration, cfg["seed"])
        print(f"Intervallo {first}-{last} completato.")
        return None

    print(f"Tuning: {len(configurations)} configurazioni casuali con seed {cfg['seed']}, "
          f"scelta su {metric} (validation, scala originale)\n")
    base = [runner.result(c, cfg["seed"]) for c in configurations]
    top = rank_configurations(base, metric)[:plan["selection"]["top"]]
    print(f"\nLe {len(top)} migliori con seed {cfg['seed']}: {', '.join(top)}. "
          f"Ora si rilanciano con i seed {plan['selection']['extra_seeds']}\n")
    by_name = {c["name"]: c for c in configurations}
    extra = [runner.result(by_name[name], seed) for name in top for seed in plan["selection"]["extra_seeds"]]

    summary = seed_summary([r for r in base if r["config"] in top] + extra, metric)
    winner = choose_winner(summary)
    write_tables(out_dir, base, summary, winner, by_name, plan, cfg["seed"])
    return winner


class _Runner:
    """Allena e misura una run, oppure legge il risultato se la run è già stata fatta."""

    def __init__(self, data_dir, scaler, labels, cfg, device, dirs, name):
        self.data_dir, self.scaler, self.labels, self.cfg = data_dir, scaler, labels, cfg
        self.device = device
        self.checkpoints_dir = Path(dirs["checkpoints"]) / name
        self.predictions_dir = Path(dirs["predictions"]) / name
        self.results_dir = Path(dirs["results"]) / name

    def result(self, configuration, seed):
        """Risultato della run (dict): dal file se esiste già, altrimenti allena e misura."""
        name = run_name(configuration["name"], seed)
        path = self.results_dir / RUNS_DIR / f"{name}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            print(f"{name}: già fatta, {_format_means(result['mean'])}")
            return result
        result = self._train_and_measure(configuration, seed, name)
        _write_json_atomic(path, result)
        print(f"{name}: {_format_means(result['mean'])}\n")
        return result

    def _train_and_measure(self, configuration, seed, name):
        """Allena la configurazione con il seed dato e calcola le metriche sulla validation."""
        run_cfg = apply_params(self.cfg, configuration["params"], seed)
        set_seed(seed)
        summary = run_training(self.data_dir, self.scaler, self.labels, run_cfg, name, self.device,
                               self.checkpoints_dir, self.results_dir)
        evaluate_checkpoint(summary["checkpoint"], self.data_dir, self.scaler, self.labels,
                            run_cfg["train"]["batch_size"], self.device, self.predictions_dir, [VALIDATION])
        data = load_predictions(self.predictions_dir / name / f"{VALIDATION}.npz")
        rows = window_metric_rows(data, name, VALIDATION)
        per_index = {m: {row["indice"]: row[m] for row in rows} for m in ALL_METRICS}
        return {"run": name, "config": configuration["name"], "seed": seed, "params": configuration["params"],
                "best_epoch": summary["best_epoch"], "epochs_run": summary["epochs_run"],
                "seconds": summary["seconds"], "checkpoint": summary["checkpoint"], "windows": rows[0]["finestre"],
                "metrics": per_index, "mean": {m: float(np.mean(list(per_index[m].values()))) for m in ALL_METRICS}}


def _check_or_save_plan(path, plan, cfg, configurations):
    """Salva piano e impronta al primo lancio; ai lanci successivi controlla che non siano cambiati.

    Nell'impronta entra anche il contenuto dei file che decidono i dati (DATA_FILE_KEYS).
    """
    file_texts = {key: project_path(get_by_path(cfg, key)).read_text(encoding="utf-8")
                  for key in DATA_FILE_KEYS}
    fingerprint = plan_fingerprint(plan, cfg, file_texts)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["fingerprint"] != fingerprint:
            raise RuntimeError(
                f"{path}: il piano (tuning.yaml) o la config sono cambiati dopo le run già fatte "
                f"(impronta salvata {saved['fingerprint']}, ora {fingerprint}). Le run vecchie e nuove non "
                f"sarebbero confrontabili (anche un cambio di splits/validation.json conta): ripristina il piano, oppure sposta la cartella "
                f"{path.parent} (e checkpoints/{path.parent.name}/) per ripartire da zero, o usa un altro --nome.")
        print(f"Piano invariato ({fingerprint}): le run già fatte si riusano.")
        return
    _write_json_atomic(path, {"fingerprint": fingerprint, "plan": plan,
                              "config": {k: cfg.get(k) for k in ("seed", "model", "train")},
                              "configurations": configurations})


def _write_json_atomic(path, data):
    """Scrive il JSON in un file temporaneo e poi lo rinomina: se il Mac si spegne a metà
    scrittura non resta un file rotto che al lancio dopo sembrerebbe una run finita."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _format_means(means):
    """Metriche medie sugli indici, per le righe a schermo."""
    return "  ".join(f"{m} {format_metric(m, means[m])}" for m in TABLE_METRICS)


# --- Tabelle --------------------------------------------------------------------------------

def write_tables(out_dir, base, summary, winner, by_name, plan, base_seed):
    """configurazioni.md/.csv (tutte le run con il seed base) e vincitore.md."""
    metric = plan["selection"]["metric"]
    by_config = {r["config"]: r for r in base}
    ranked = [by_config[c] for c in rank_configurations(base, metric)]
    keys = list(by_name[ranked[0]["config"]]["params"])
    write_table_csv([_csv_row(r, keys) for r in ranked], out_dir / "configurazioni.csv")
    (out_dir / "configurazioni.md").write_text(_configurations_markdown(ranked, keys, metric, base_seed),
                                              encoding="utf-8")
    winner_text = _winner_markdown(summary, winner, by_name[winner]["params"], plan,
                                   by_config[winner]["checkpoint"])
    (out_dir / "vincitore.md").write_text(winner_text, encoding="utf-8")
    print("\n" + (out_dir / "vincitore.md").read_text(encoding="utf-8"))
    print(f"Tabelle in {out_dir}/: configurazioni.md, configurazioni.csv, vincitore.md")


def _csv_row(result, keys):
    """Riga del CSV: iperparametri, epoca, tempo e ogni metrica per indice e in media."""
    row = {"run": result["run"], "configurazione": result["config"], "seed": result["seed"]}
    row.update({k: str(result["params"][k]) for k in keys})   # testo: il CSV arrotonda i float a 4 cifre
    row.update({"epoca_migliore": result["best_epoch"], "epoche": result["epochs_run"],
                "secondi": result["seconds"], "finestre": result["windows"]})
    for m in ALL_METRICS:
        row.update({f"{m}_{index}": result["metrics"][m][index] for index in INDEX_NAMES})
        row[f"{m}_media"] = result["mean"][m]
    return row


def _configurations_markdown(ranked, keys, metric, base_seed):
    """Tabella Markdown di tutte le configurazioni con il seed base, dalla migliore."""
    short = [k.split(".")[-1] for k in keys]
    lines = [f"# Tuning: tutte le configurazioni (seed {base_seed})", "",
             f"Ricerca casuale, ordinate per {metric} medio sui 3 indici (validation, scala originale). "
             "Metriche medie sui 3 indici; per indice in configurazioni.csv.", "",
             "| # | Configurazione | " + " | ".join(short) + " | Epoca | " + " | ".join(TABLE_METRICS) + " |",
             "|---:|---|" + "---|" * len(keys) + "---:|" + "---:|" * len(TABLE_METRICS)]
    for position, r in enumerate(ranked, start=1):
        params = [str(r["params"][k]) for k in keys]
        metrics = [format_metric(m, r["mean"][m]) for m in TABLE_METRICS]
        lines.append(f"| {position} | {r['config']} | " + " | ".join(params) + f" | {r['best_epoch']} | "
                     + " | ".join(metrics) + " |")
    return "\n".join(lines) + "\n"


def _winner_markdown(summary, winner, params, plan, checkpoint):
    """Le migliori con la media sui seed, il vincitore e gli eventuali parametri sul bordo."""
    metric = plan["selection"]["metric"]
    lines = ["# Tuning: vincitore", "",
             f"Le {len(summary)} configurazioni migliori rilanciate con più seed: vince la media più bassa "
             f"di {metric}. Spread = massimo - minimo tra i seed della stessa configurazione (rumore).", "",
             f"| Configurazione | Seed | {metric} medio | min | max | spread |", "|---|---:|---:|---:|---:|---:|"]
    for config in sorted(summary, key=lambda c: summary[c]["mean"]):
        s = summary[config]
        mark = " ★" if config == winner else ""
        lines.append(f"| {config}{mark} | {s['n_seeds']} | {format_metric(metric, s['mean'])} | "
                     f"{format_metric(metric, s['min'])} | {format_metric(metric, s['max'])} | "
                     f"{format_metric(metric, s['spread'])} |")
    lines += ["", f"**Vincitore: {winner}** con " + ", ".join(f"{k} = {v}" for k, v in params.items()),
              "", f"Checkpoint (seed base): `{checkpoint}`", ""]
    warnings = edge_warnings(params, plan)
    lines += ["Parametri sul bordo dello spazio di ricerca (il migliore potrebbe essere oltre):"]
    lines += [f"- {w}" for w in warnings] if warnings else ["- nessuno"]
    return "\n".join(lines) + "\n"
