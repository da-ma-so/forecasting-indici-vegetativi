"""Previsioni su una cartella qualsiasi, per esempio il test nascosto (comando `predict`).

Il test nascosto ha lo stesso formato degli altri split (un .npz e un .json per area, aree =
celle di latitudine come in ood-s) ma una cartella con un nome che il codice non conosce. Il
comando la legge come split EXTERNAL (src/data/files.py) e fa le stesse operazioni del
modello finale, senza copiarne la logica:
1. previsioni di ogni rete del piano finale.yaml (dataset_predictions, la stessa funzione di
   `evaluate`), con i checkpoint controllati contro il piano (check_same_network);
2. media delle reti (average_predictions, la stessa di `ensemble`);
3. calibrazione degli intervalli con il fattore adottato in `calibrazione-escluse`
   (scale_interval, letto da results/calibrazione/escluse-fattori.json a precisione piena).
Con `--checkpoint` si usa invece una sola rete, senza ensemble né calibrazione.

Il file delle previsioni ha il formato di docs/formato-previsioni.md. Se la cartella ha i
target, si stampano anche le metriche dei docenti (metrics.py). Lo scaler è sempre quello di
train, ma si legge dalla cartella dei checkpoint (model_scaler): così il modello finale
(pesi e statistiche di normalizzazione) sta tutto in checkpoints/finale/ e la previsione su
un test esterno non richiede i dati di train. Nessuna feature dipende dal nome dell'area: le previsioni non cambiano se le aree
cambiano nome (tests/test_predict.py).
"""

import json
from pathlib import Path

from src.evaluation.calibration import CALIBRATED_SUFFIX, load_adopted_factor, scale_interval
from src.evaluation.evaluate import dataset_predictions, print_metrics
from src.training.final_run import check_same_network
from src.training.tuning_run import run_name
from src.models.baselines import PREDICTION_SETS
from src.models.checkpoint import load_checkpoint
from src.data import DEFAULT_WEATHER_FILL, EXTERNAL, WindowDataset, has_targets, weather_fill_option
from src.evaluation.ensemble import average_predictions
from src.training.final_plan import member_config
from src.evaluation.predictions import write_predictions
from src.data.scaler import Scaler

# scaler.json di train, copiato accanto ai checkpoint del modello finale
SCALER_FILE = "scaler.json"


def model_scaler(checkpoint_dir=None, checkpoint=None):
    """Scaler del modello letto da `scaler.json` accanto ai checkpoint.

    Con `checkpoint` (una sola rete) si cerca nella cartella del file .pt, altrimenti in
    `checkpoint_dir`. È lo scaler.json di train dei docenti, copiato senza modifiche: si ferma
    con un messaggio chiaro se manca, invece di usare statistiche diverse.
    """
    folder = Path(checkpoint).parent if checkpoint is not None else Path(checkpoint_dir)
    path = folder / SCALER_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: copia lì train_multi_output_clear_sky/{SCALER_FILE} "
                                "dei dati (lo scaler è sempre quello di train)")
    return Scaler.from_json(json.loads(path.read_text(encoding="utf-8")))


def final_checkpoints(plan, cfg, checkpoint_dir):
    """Checkpoint delle reti del modello finale: [(nome, percorso)], uno per seed del piano.

    Si ferma se un file manca (con dove prenderlo) o se descrive una rete diversa dal piano.
    """
    checkpoints = []
    for seed in plan["seeds"]:
        name = run_name(plan["config"], seed)
        path = Path(checkpoint_dir) / f"{name}.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} non esiste: i checkpoint del modello finale sono "
                                    "in checkpoints/finale/ della repo, oppure passa --checkpoint-dir")
        check_same_network(path, member_config(plan, cfg, seed))
        checkpoints.append((name, path))
    return checkpoints


def output_path(out, predictions_dir, model, set_name):
    """File delle previsioni: `out` se dato, altrimenti predictions/<modello>/<insieme>.npz.

    Il nome dell'insieme non può essere uno di quelli già usati (validation, id, ood-s, ...):
    sovrascriverebbe le previsioni ufficiali del modello con quelle della cartella nuova.
    """
    if out is not None:
        return Path(out)
    if set_name in PREDICTION_SETS:
        raise ValueError(f"il nome '{set_name}' è già un insieme del progetto ({list(PREDICTION_SETS)}): "
                         "usa --nome con un nome diverso")
    return Path(predictions_dir) / model / f"{set_name}.npz"


def folder_predictions(checkpoints, folder, scaler, batch_size, device):
    """Previsioni sulle finestre della cartella: una rete, oppure la media delle reti.

    checkpoints: [(nome, percorso)]. Restituisce (dizionario nel formato delle previsioni,
    True se la cartella ha i target). Senza target y è tutto NaN e y_mask tutto True.
    """
    with_targets = has_targets(folder, EXTERNAL)
    normalized = WindowDataset(folder, EXTERNAL, scaler, allow_missing_targets=not with_targets)
    raw = WindowDataset(folder, EXTERNAL, None, allow_missing_targets=not with_targets)
    members = []
    for name, path in checkpoints:
        model, info = load_checkpoint(path, scaler, device)
        if weather_fill_option(info["model"]) != DEFAULT_WEATHER_FILL:
            raise ValueError(f"{path}: rete allenata con model.weather_fill = {info['model']['weather_fill']}; "
                             "predict riempie il meteo solo con la media unica di train (il modello finale). "
                             "Per questa rete usa `evaluate`, che ha i dati di train per le medie per mese")
        members.append(dataset_predictions(model, info["quantiles"], normalized, raw, scaler, batch_size,
                                           device, name))
        print(f"  {name}: {len(raw)} finestre")
    if len(members) == 1:
        return members[0], with_targets
    return average_predictions(members, [name for name, _ in checkpoints]), with_targets


def calibrated(data, factor):
    """Copia delle previsioni con gli intervalli allargati del fattore (3, 3) [step, indice]."""
    out = dict(data)
    out["pred"] = scale_interval(data["pred"], data["quantiles"], factor)
    return out


def run_predict(folder, set_name, out, scaler, cfg, device, predictions_dir, results_dir,
                plan=None, checkpoint_dir=None, checkpoint=None):
    """Comando `predict`: previsioni sulla cartella `folder`, salvate e (se ci sono target) valutate.

    Con `checkpoint` una sola rete (nome del modello = nome del file); altrimenti il modello
    finale del piano `plan`: le reti di `checkpoint_dir`, la loro media e la calibrazione.
    Restituisce il percorso del file scritto.
    """
    if checkpoint is not None:
        checkpoints, model, factor = [(Path(checkpoint).stem, Path(checkpoint))], Path(checkpoint).stem, None
    else:
        checkpoints = final_checkpoints(plan, cfg, checkpoint_dir)
        factor = load_adopted_factor(results_dir, plan["ensemble"])
        model = f"{plan['ensemble']}{CALIBRATED_SUFFIX}"
    path = output_path(out, predictions_dir, model, set_name)
    print(f"Previsioni di {model} su {folder}")
    data, with_targets = folder_predictions(checkpoints, folder, scaler, cfg["train"]["batch_size"], device)
    if factor is not None:
        data = calibrated(data, factor)
    write_predictions(path, data)
    print(f"Previsioni salvate in {path} ({len(data['pred'])} finestre)")
    if with_targets:
        print("\nMetriche dei docenti (metrics.py), in scala originale:")
        print_metrics(data, model, set_name)
    else:
        print("La cartella non ha i target: nessuna metrica")
    return path
