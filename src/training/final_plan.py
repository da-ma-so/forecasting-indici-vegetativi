"""Piano del modello finale (file finale.yaml), letto dal comando `finale`.

Il piano dice quale configurazione del tuning è il modello finale, con quali iperparametri e
con quali seed si allenano le reti dell'ensemble. Qui ci sono solo la lettura e i controlli
del piano e la config di ogni rete; le run stanno in src/training/final_run.py.
"""

import yaml

from src.config import get_by_path
from src.training.tuning import apply_params

PLAN_KEYS = ("config", "params", "seeds", "ensemble")


def load_final_plan(path, cfg):
    """Legge finale.yaml e lo controlla contro la config (dict). Restituisce il piano."""
    with open(path, encoding="utf-8") as f:
        plan = yaml.safe_load(f)
    check_final_plan(plan, cfg)
    return plan


def check_final_plan(plan, cfg):
    """Si ferma con un messaggio chiaro se al piano manca qualcosa o se una chiave non esiste.

    Una chiave di `params` scritta male (es. "model.hiden_size") verrebbe aggiunta alla config
    senza effetto: la rete sarebbe diversa dal vincitore senza nessun avviso.
    """
    if not isinstance(plan, dict) or any(k not in plan for k in PLAN_KEYS):
        raise ValueError(f"piano del modello finale non valido: servono le chiavi {PLAN_KEYS}")
    if not plan["params"]:
        raise ValueError("params è vuoto: scrivi gli iperparametri della configurazione vincitrice")
    for key in plan["params"]:
        get_by_path(cfg, key)   # KeyError con il nome della chiave se non esiste in config.yaml
    seeds = plan["seeds"]
    if not seeds or any(not isinstance(s, int) or isinstance(s, bool) for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds {seeds}: servono interi tutti diversi (uno per rete dell'ensemble)")


def member_config(plan, cfg, seed):
    """Config completa di una rete: config.yaml con i parametri del piano e il seed della rete."""
    return apply_params(cfg, plan["params"], seed)
