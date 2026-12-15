"""Ricerca casuale degli iperparametri: piano, configurazioni estratte, scelta del vincitore.

Qui c'è solo la logica, senza dati e senza training, così ogni passo si verifica a mano
nei test. Il comando che allena e misura le configurazioni è in src/training/tuning_run.py.

Il piano (tuning.yaml) si scrive prima di lanciare e fissa:
- space: per ogni chiave della config (es. "train.lr") come si estrae il valore;
- balanced: una chiave (es. "model.cell") che prende ogni suo valore lo stesso numero di volte;
- sampling_seed: il seed dell'estrazione, così le configurazioni sono sempre le stesse;
- selection: la metrica di scelta, quante configurazioni migliori si rilanciano e con quali seed.

Come si sceglie (choose_winner):
1. si allenano tutte le configurazioni con il seed di config.yaml;
2. le `top` con la metrica più bassa si rilanciano con gli `extra_seeds`;
3. vince quella con la media più bassa sui seed: una configurazione che era prima solo
   per un seed fortunato non resta prima nella media.
"""

import copy
import hashlib
import json
import math

import numpy as np
import yaml

from src.config import set_by_path

SAMPLER_TYPES = ("log_uniform", "uniform", "choice")
# Metriche su cui si può scegliere: tutte "più bassa = meglio". La coverage no: il suo
# valore giusto è 80%, non il più basso.
SELECTION_METRICS = ("PINBALL", "CRPS", "MAE", "RMSE", "WMAPE", "MASE")
PLAN_KEYS = ("sampling_seed", "balanced", "space", "selection")
# Parti della config che cambiano il risultato di una run: se cambiano tra due lanci,
# le run già fatte non si possono riusare (plan_fingerprint). device e paths no.
RESULT_CONFIG_KEYS = ("seed", "data", "quantiles", "model", "train")
SIGNIFICANT_DIGITS = 3       # i valori continui estratti si arrotondano: 0.000731, non 0.00073148...
EDGE_FRACTION = 0.05         # "sul bordo" = nel primo o nell'ultimo 5% dell'intervallo
MIN_CHOICES_FOR_EDGE = 3     # con 2 valori ogni scelta è un bordo: non si segnala


# --- Piano ---------------------------------------------------------------------------------

def load_plan(path):
    """Legge il piano YAML e lo controlla (check_plan). Restituisce il dizionario."""
    with open(path, encoding="utf-8") as f:
        plan = yaml.safe_load(f)
    check_plan(plan)
    return plan


def check_plan(plan):
    """Si ferma con un messaggio chiaro se il piano è incompleto o incoerente.

    Un errore qui (un intervallo rovesciato, una metrica scritta male) renderebbe
    il tuning inutile dopo ore di run, quindi si controlla tutto prima di iniziare.
    """
    missing = [k for k in PLAN_KEYS if k not in plan]
    if missing:
        raise ValueError(f"piano del tuning senza {missing}: servono {list(PLAN_KEYS)} (vedi tuning.yaml)")
    balanced = plan["balanced"]
    if not balanced.get("key") or not balanced.get("values") or balanced.get("runs_per_value", 0) < 1:
        raise ValueError("balanced: servono 'key', 'values' (lista non vuota) e 'runs_per_value' >= 1")
    if not isinstance(balanced.get("shared_samples", False), bool):
        raise ValueError("balanced.shared_samples deve essere true o false")
    if balanced["key"] in plan["space"]:
        raise ValueError(f"{balanced['key']} è sia in balanced sia in space: deve stare in uno solo")
    for key, spec in plan["space"].items():
        _check_sampler(key, spec)
    _check_selection(plan["selection"], n_configurations(plan))


def _check_sampler(key, spec):
    """Controlla una voce di `space`: tipo noto, intervallo valido, lista non vuota."""
    kind = spec.get("type")
    if kind not in SAMPLER_TYPES:
        raise ValueError(f"space.{key}: type {kind!r} sconosciuto, usa uno tra {SAMPLER_TYPES}")
    if kind == "choice":
        if not spec.get("values"):
            raise ValueError(f"space.{key}: choice senza 'values'")
        return
    low, high = spec.get("low"), spec.get("high")
    if low is None or high is None or not low < high:
        raise ValueError(f"space.{key}: servono low < high, trovati low={low}, high={high}")
    if kind == "log_uniform" and low <= 0:
        raise ValueError(f"space.{key}: log_uniform richiede low > 0 (il logaritmo di {low} non esiste)")


def _check_selection(selection, n_configs):
    """Controlla metrica, numero di configurazioni da rilanciare e seed extra."""
    if selection.get("metric") not in SELECTION_METRICS:
        raise ValueError(f"selection.metric {selection.get('metric')!r}: usa una tra {SELECTION_METRICS}")
    top = selection.get("top", 0)
    if not 1 <= top <= n_configs:
        raise ValueError(f"selection.top = {top}: deve stare tra 1 e il numero di configurazioni ({n_configs})")
    seeds = selection.get("extra_seeds", [])
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"selection.extra_seeds {seeds}: ci sono seed ripetuti")


def n_configurations(plan):
    """Numero di configurazioni estratte: valori della chiave bilanciata x run per valore."""
    return len(plan["balanced"]["values"]) * plan["balanced"]["runs_per_value"]


def plan_fingerprint(plan, cfg, file_texts=None):
    """Impronta (sha256, 16 caratteri) del piano e delle parti della config che contano.

    file_texts: {nome: contenuto} dei file che decidono i dati (es. splits/validation.json).
    Servono perché un file può cambiare contenuto senza cambiare nome: con una validation
    nuova le run vecchie non sono confrontabili, anche se config.yaml è identico.
    Si salva con le run: se al lancio successivo è diversa, il piano, la config o quei
    file sono cambiati e le run già fatte non si possono mescolare con le nuove.
    """
    relevant = {"plan": plan, "config": {k: cfg.get(k) for k in RESULT_CONFIG_KEYS},
                "files": {name: hashlib.sha256(text.encode("utf-8")).hexdigest()
                          for name, text in sorted((file_texts or {}).items())}}
    text = json.dumps(relevant, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --- Estrazione delle configurazioni --------------------------------------------------------

def sample_configurations(plan):
    """Le configurazioni del piano, sempre le stesse a parità di sampling_seed.

    Restituisce una lista di {"name": "config-01", "params": {chiave: valore}}.
    I valori della chiave bilanciata si alternano (gru, lstm, rnn, gru, ...): così anche
    un tuning interrotto a metà ha le celle quasi bilanciate. Con shared_samples,
    a ogni giro tutti i valori bilanciati ricevono gli stessi iperparametri estratti.
    """
    rng = np.random.default_rng(plan["sampling_seed"])
    balanced = plan["balanced"]
    n_configs = n_configurations(plan)
    digits = len(str(n_configs))
    configurations = []
    shared = balanced.get("shared_samples", False)
    for _ in range(balanced["runs_per_value"]):
        for j, value in enumerate(balanced["values"]):
            if j == 0 or not shared:
                sampled = {key: sample_value(spec, rng) for key, spec in plan["space"].items()}
            params = {balanced["key"]: value, **sampled}
            number = len(configurations) + 1
            configurations.append({"name": f"config-{number:0{digits}d}", "params": params})
    return configurations


def sample_value(spec, rng):
    """Un valore estratto secondo `spec` (una voce di space), con il generatore `rng`."""
    if spec["type"] == "choice":
        return spec["values"][int(rng.integers(len(spec["values"])))]
    if spec["type"] == "uniform":
        value = rng.uniform(spec["low"], spec["high"])
    else:   # log_uniform: uniforme sul logaritmo, tanti valori tra 1e-4 e 1e-3 quanti tra 1e-3 e 1e-2
        value = math.exp(rng.uniform(math.log(spec["low"]), math.log(spec["high"])))
    return _round_significant(value)


def _round_significant(value):
    """Arrotonda a SIGNIFICANT_DIGITS cifre significative (0 resta 0)."""
    return 0.0 if value == 0 else float(f"{value:.{SIGNIFICANT_DIGITS}g}")


def apply_params(cfg, params, seed):
    """Copia della config con i parametri della configurazione e il seed della run.

    La config originale non cambia: ogni run parte dalla stessa base.
    """
    run_cfg = copy.deepcopy(cfg)
    for key, value in params.items():
        set_by_path(run_cfg, key, value)
    run_cfg["seed"] = seed
    return run_cfg


# --- Scelta del vincitore -------------------------------------------------------------------

def rank_configurations(results, metric):
    """Nomi delle configurazioni dal migliore al peggiore secondo `metric` (media sugli indici).

    results: lista di risultati di run con il seed base, ognuno con "config" e "mean".
    Un valore NaN (metrica non definita) va in fondo.
    """
    def score(result):
        value = result["mean"][metric]
        return math.inf if math.isnan(value) else value
    return [r["config"] for r in sorted(results, key=score)]


def seed_summary(results, metric):
    """Per ogni configurazione: media, minimo, massimo e numero di seed della metrica.

    results: tutti i risultati delle run (seed base e seed extra) di più configurazioni.
    Restituisce {configurazione: {"mean", "min", "max", "spread", "n_seeds"}}; spread =
    massimo - minimo, cioè quanto cambia la stessa configurazione al cambiare del seed.
    """
    values = {}
    for result in results:
        values.setdefault(result["config"], []).append(result["mean"][metric])
    return {config: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                     "spread": float(np.max(v) - np.min(v)), "n_seeds": len(v)}
            for config, v in values.items()}


def choose_winner(summary):
    """Nome della configurazione con la media più bassa sui seed (summary di seed_summary)."""
    if not summary:
        raise ValueError("nessuna configurazione da confrontare: il tuning non ha run finite")
    return min(summary, key=lambda config: summary[config]["mean"])


def edge_warnings(params, plan):
    """Parametri del vincitore che stanno sul bordo dello spazio di ricerca.

    Se il migliore è sul bordo, forse il migliore vero è oltre: va scritto come limite.
    Bordo = primo o ultimo EDGE_FRACTION dell'intervallo (sul logaritmo per log_uniform),
    oppure il valore più piccolo o più grande di una choice numerica con almeno
    MIN_CHOICES_FOR_EDGE valori. Restituisce una lista di frasi (vuota se nessun bordo).
    """
    warnings = []
    for key, spec in plan["space"].items():
        value = params[key]
        if spec["type"] == "choice":
            numeric = [v for v in spec["values"] if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(numeric) >= MIN_CHOICES_FOR_EDGE and value in (min(numeric), max(numeric)):
                warnings.append(f"{key} = {value} è il valore estremo di {spec['values']}")
            continue
        position = _position_in_range(value, spec)
        if position < EDGE_FRACTION or position > 1 - EDGE_FRACTION:
            warnings.append(f"{key} = {value} è sul bordo dell'intervallo [{spec['low']}, {spec['high']}]")
    return warnings


def _position_in_range(value, spec):
    """Posizione di value tra low (0) e high (1); sul logaritmo per log_uniform."""
    if spec["type"] == "log_uniform":
        low, high, value = math.log(spec["low"]), math.log(spec["high"]), math.log(value)
    else:
        low, high = spec["low"], spec["high"]
    return (value - low) / (high - low)
