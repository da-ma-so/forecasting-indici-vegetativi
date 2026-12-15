"""Punto di ingresso unico del progetto.

Esempi:
    python -m src.main info                         # conta i campioni per split
    python -m src.main valsplit --save              # (ri)scrive splits/validation.json
    python -m src.main nan --plot docs/figure/nan.png   # analisi dei mancanti
    python -m src.main eda                          # analisi esplorativa
    python -m src.main scaler                       # scaler.json e normalizzazione
    python -m src.main scaler --check               # andata e ritorno di src/data/scaler.py
    python -m src.main interfaccia --splits id      # forme del batch e controllo dell'interfaccia dati
    python -m src.main maschera                     # maschera dei target sui dati veri
    python -m src.main dataloader                   # controllo finale del dataloader
    python -m src.main dataloader --senza-target    # lettura senza target su copia di id
    python -m src.main storia --split id            # ultimo valore osservato e giorni ai target
    python -m src.main test                         # test su dati sintetici, senza DATA/
    python -m src.main divario                      # divario tra validation e test
    python -m src.main feature-extra                # verifica Köppen, tipo coltura e proxy E-OBS
    python -m src.main metriche persistence         # metriche dei docenti sulle previsioni salvate
    python -m src.main tabella                      # tabella delle baseline in results/
    python -m src.main --set train.lr=0.0005 train
    python -m src.main tune                         # ricerca casuale degli iperparametri (tuning.yaml)
    python -m src.main evaluate --checkpoint checkpoints/run1.pt   # tabella sulla validation
    python -m src.main evaluate --checkpoint checkpoints/final.pt --splits validation id ood-s ood-t
    python -m src.main errori quantreg               # errori per step, giorni e mese sulla validation
    python -m src.main ensemble --modelli tuning/config-07-seed42 tuning/config-07-seed1 --nome ens
    python -m src.main calibrazione                  # regola 2: calibrare gli intervalli su val-zone?
    python -m src.main calibrazione-escluse ens-finale   # calibrazione tarata e verificata sulle aree escluse
    python -m src.main finale                        # rifà il modello finale (finale.yaml): reti, ensemble, calibrazione
    python -m src.main finale --da-checkpoint checkpoints/finale   # stesso modello dai checkpoint salvati
    python -m src.main predict --dir <cartella>      # modello finale su una cartella qualsiasi (test nascosto)
    python -m src.main grafici ens-finale-calibrato  # coverage per insieme ed esempi di previsione
    python -m src.main ablazioni                     # tabella delle ablation sulla validation
    python -m src.main meteo-mese                    # meteo mancante: media per mese contro media unica
    python -m src.main slide                         # slide dei risultati nel template HTML
    python -m src.main baseline persistence
Si lancia dalla radice della repo. Funziona anche `python src/main.py ...`.

Ogni comando è una funzione `cmd_<nome>` di poche righe: legge la configurazione e
chiama il codice vero, che sta nei moduli, divisi per fase (data/, models/, training/,
evaluation/, reporting/, checks/, exploration/).
Le librerie pesanti (matplotlib, pandas) si importano solo nei comandi che le usano.
"""

import argparse
import sys
from pathlib import Path

# Con `python src/main.py` Python cerca i moduli solo in src/, quindi `import src...`
# fallirebbe: si aggiunge la radice della repo al percorso di ricerca.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.baselines import BASELINES, PREDICTION_SETS
from src.config import get_device, load_config, project_path, set_seed
from src.data import SPLITS, VALIDATION, fill_values_from_scaler, load_scaler, load_validation_labels


# --- Percorsi presi dalla configurazione ----------------------------------------------

def _data_dir(cfg):
    return project_path(cfg["data"]["dir"])


def _train_scaler(cfg):
    """scaler.json di train (data.scaler_split): l'unico da usare per tutti gli split."""
    return load_scaler(_data_dir(cfg), cfg["data"]["scaler_split"])


def _validation_labels(cfg):
    """Etichette della validation lette dal file versionato (data.validation_file)."""
    return load_validation_labels(_data_dir(cfg), project_path(cfg["data"]["validation_file"]))


# --- Comandi -------------------------------------------------------------------------

def cmd_info(cfg, args):
    """Controllo dei dati: conteggi, anni, doppioni e sovrapposizioni."""
    from src.checks.info import report_info
    report_info(_data_dir(cfg))


def cmd_valsplit(cfg, args):
    """Validation ricavata da train e suo file versionato."""
    from src.checks.validation import run_valsplit
    run_valsplit(_data_dir(cfg), project_path(cfg["data"]["validation_file"]), cfg["seed"],
                 cfg["data"]["validation"], args.save, shown_path=cfg["data"]["validation_file"])


def cmd_interfaccia(cfg, args):
    """Interfaccia dati: forme di un batch e controllo di tutte le finestre."""
    from src.checks.interface import check_interface
    fill = fill_values_from_scaler(_train_scaler(cfg)) if args.fill else None
    labels = _validation_labels(cfg) if "train" in args.splits else None
    check_interface(_data_dir(cfg), args.splits, args.batch_size, fill, labels)


def cmd_dataloader(cfg, args):
    """Controllo finale del dataloader o lettura senza target."""
    from src.checks.dataloader import check_dataloader, check_missing_targets
    from src.data.scaler import Scaler
    scaler = Scaler.from_json(_train_scaler(cfg))
    if args.senza_target:
        check_missing_targets(_data_dir(cfg), scaler, _validation_labels(cfg), cfg["train"]["batch_size"])
        return
    labels = _validation_labels(cfg) if "train" in args.splits else None
    check_dataloader(_data_dir(cfg), scaler, labels, args.splits, cfg["train"]["batch_size"])


def cmd_storia(cfg, args):
    """Ultimo valore osservato e giorni ai target: controlli su uno split."""
    from src.checks.history import check_history
    from src.data.scaler import Scaler
    check_history(_data_dir(cfg), Scaler.from_json(_train_scaler(cfg)), args.split, cfg["train"]["batch_size"])


def cmd_modello(cfg, args):
    """Modello: forme, quantili in ordine, persistenza all'inizio, padding, gradiente."""
    from src.checks.model import check_model
    from src.data.scaler import Scaler
    set_seed(cfg["seed"])
    check_model(_data_dir(cfg), Scaler.from_json(_train_scaler(cfg)), cfg, args.split, args.batches,
                get_device(cfg["device"]))


def cmd_overfit(cfg, args):
    """Sanity check: il modello impara a memoria poche finestre di train."""
    from src.checks.overfit import run_overfit
    from src.data.scaler import Scaler
    set_seed(cfg["seed"])
    run_overfit(_data_dir(cfg), Scaler.from_json(_train_scaler(cfg)), _validation_labels(cfg), cfg,
                args.finestre, args.passi, get_device(cfg["device"]))


def cmd_prima_run(cfg, args):
    """Prima run: sottoinsieme di train, curve di loss e metriche sulla validation."""
    from src.training.first_run import run_first_run
    from src.data.scaler import Scaler
    set_seed(cfg["seed"])
    run_first_run(_data_dir(cfg), Scaler.from_json(_train_scaler(cfg)), _validation_labels(cfg), cfg,
                  args.frazione, args.epoche, get_device(cfg["device"]),
                  project_path(cfg["paths"]["results"]), project_path(cfg["paths"]["predictions"]))


def cmd_test(cfg, args):
    """Test della cartella tests/: dati sintetici, nessun file di DATA/.
    Esce con il codice di pytest (0 = tutti passati), così si può usare in uno script."""
    import pytest
    sys.exit(pytest.main([str(project_path("tests"))]))


def cmd_divario(cfg, args):
    """Divario tra validation e test: persistenza per fascia di giorni, tile, regole.
    Usa le previsioni salvate della quantile regression (python -m src.main baseline quantreg)."""
    from src.exploration.gap import report_gap
    report_gap(_data_dir(cfg), project_path(cfg["data"]["validation_file"]), cfg["quantiles"],
               cfg["data"]["validation"]["max_tile_windows"], cfg["seed"],
               project_path(cfg["paths"]["predictions"]) / "quantreg" / "validation.npz")


def cmd_feature_extra(cfg, args):
    """Verifica disponibilità e valore di Köppen, tipo coltura e proxy E-OBS sulla validation."""
    from src.exploration.extra_features import run_extra_features
    run_extra_features(_data_dir(cfg), project_path(cfg["data"]["validation_file"]),
                       project_path(cfg["paths"]["predictions"]), cfg["quantiles"], cfg["seed"])


def cmd_maschera(cfg, args):
    """Maschera dei target: controlli di masked_mean, a mano e sui dati veri."""
    from src.checks.target_mask import check_target_mask
    check_target_mask(_data_dir(cfg), args.splits, cfg["seed"])


def cmd_nan(cfg, args):
    """Analisi dei mancanti: tabelle per split, heatmap e parti della validation."""
    from src.exploration.nan import report_nan
    labels = _validation_labels(cfg) if args.parti else None
    plot_path = project_path(args.plot) if args.plot else None
    report_nan(_data_dir(cfg), labels, plot_path)
    if args.plot:
        print(f"\nHeatmap salvata in {args.plot}")


def cmd_scaler(cfg, args):
    """scaler.json di train: statistiche o controllo di andata e ritorno."""
    from src.checks.normalization import check_scaler, report_scaler
    from src.data.scaler import Scaler
    sc = _train_scaler(cfg)
    if args.check:
        check_scaler(_data_dir(cfg), Scaler.from_json(sc), args.splits)
    else:
        report_scaler(_data_dir(cfg), sc, Scaler.from_json(sc), cfg["data"]["scaler_split"])


def cmd_eda(cfg, args):
    """Analisi esplorativa: tabelle a schermo e grafici in docs/figure/eda/."""
    from src.exploration.eda import run
    run(_data_dir(cfg), project_path(args.out))


def cmd_metriche(cfg, args):
    """Metriche dei docenti sulle previsioni salvate di un modello."""
    from src.reporting.metric_tables import report_metrics
    report_metrics(args.modello, project_path(cfg["paths"]["predictions"]))


def cmd_tabella(cfg, args):
    """Tabella delle metriche delle baseline in results/."""
    from src.reporting.metric_tables import write_tables
    write_tables(args.modelli, project_path(cfg["paths"]["predictions"]), project_path(cfg["paths"]["results"]),
                 shown_dir=cfg["paths"]["results"])


def cmd_train(cfg, args):
    """Training completo: arresto anticipato sulla validation e checkpoint migliore."""
    from src.training.full_run import run_training
    from src.data.scaler import Scaler
    set_seed(cfg["seed"])
    run_training(_data_dir(cfg), Scaler.from_json(_train_scaler(cfg)), _validation_labels(cfg), cfg,
                 args.nome, get_device(cfg["device"]), project_path(cfg["paths"]["checkpoints"]),
                 project_path(cfg["paths"]["results"]))


def cmd_tune(cfg, args):
    """Tuning con la ricerca casuale: piano in tuning.yaml, scelta sulla validation."""
    from src.training.tuning_run import run_tuning
    from src.data.scaler import Scaler
    from src.training.tuning import load_plan
    dirs = {name: project_path(cfg["paths"][name]) for name in ("checkpoints", "results", "predictions")}
    run_tuning(load_plan(project_path(args.piano)), _data_dir(cfg), Scaler.from_json(_train_scaler(cfg)),
               _validation_labels(cfg), cfg, get_device(cfg["device"]), dirs, args.nome,
               interval=args.intervallo)


def cmd_evaluate(cfg, args):
    """Valutazione di un checkpoint: previsioni salvate e tabella sulla validation."""
    from src.evaluation.evaluate import run_evaluate
    from src.data.scaler import Scaler
    run_evaluate(args.checkpoint, _data_dir(cfg), Scaler.from_json(_train_scaler(cfg)), _validation_labels(cfg),
                 cfg, get_device(cfg["device"]), args.splits, project_path(cfg["paths"]["predictions"]),
                 project_path(cfg["paths"]["results"]))


def cmd_errori(cfg, args):
    """Analisi degli errori di un modello sulla validation contro un riferimento."""
    from src.reporting.errors import run_errors
    run_errors(args.modello, args.riferimento, project_path(cfg["paths"]["predictions"]),
               project_path(cfg["paths"]["results"]), cfg["seed"])


def cmd_ensemble(cfg, args):
    """Ensemble: media delle previsioni salvate di più modelli (src/evaluation/ensemble.py)."""
    from src.evaluation.ensemble import run_ensemble
    run_ensemble(args.modelli, args.nome, project_path(cfg["paths"]["predictions"]))


def cmd_grafici(cfg, args):
    """Grafici finali: coverage per insieme ed esempi di previsione, in results/grafici/."""
    from src.reporting.figures import run_figures
    run_figures(args.modello, project_path(cfg["paths"]["predictions"]), project_path(cfg["paths"]["results"]),
                cfg["seed"])


def cmd_ablazioni(cfg, args):
    """Tabella delle ablation sulla validation, da previsioni già salvate."""
    from src.reporting.ablations import run_ablations
    run_ablations(project_path(cfg["paths"]["predictions"]), project_path(cfg["paths"]["results"]), cfg["seed"])


def cmd_meteo_mese(cfg, args):
    """Meteo mancante: medie per mese di train e confronto delle run sulla validation."""
    from src.reporting.weather_fill import run_weather_fill
    run_weather_fill(_data_dir(cfg), _validation_labels(cfg), project_path(cfg["paths"]["predictions"]),
                     project_path(cfg["paths"]["results"]), cfg["seed"])


def cmd_slide(cfg, args):
    """Slide dei risultati e delle conclusioni: genera il Blocco 3 nel template HTML."""
    from src.reporting.slides import run_slides
    run_slides(project_path(cfg["paths"]["results"]))


def cmd_calibrazione_escluse(cfg, args):
    """Calibrazione degli intervalli tarata su metà delle aree escluse e verificata sull'altra metà."""
    from src.evaluation.calibration import run_excluded_calibration
    run_excluded_calibration(args.modelli, project_path(cfg["paths"]["predictions"]),
                             project_path(cfg["paths"]["results"]), cfg["seed"])


def cmd_calibrazione(cfg, args):
    """Regola 2: fattore per l'80% di coverage per step e indice e sua tenuta fuori da val-zone."""
    from src.evaluation.calibration import run_calibration
    run_calibration(args.modelli, project_path(cfg["paths"]["predictions"]), project_path(cfg["paths"]["results"]),
                    cfg["seed"])


def cmd_finale(cfg, args):
    """Run finale riproducibile: reti del piano finale.yaml, previsioni, ensemble e calibrazione."""
    from src.training.final_run import run_final
    from src.training.final_plan import load_final_plan
    from src.data.scaler import Scaler
    dirs = {name: project_path(cfg["paths"][name]) for name in ("checkpoints", "results", "predictions")}
    optional = {key: None if value is None else project_path(value)
                for key, value in (("from_checkpoints", args.da_checkpoint), ("compare_with", args.confronta))}
    run_final(load_final_plan(project_path(args.piano), cfg), _data_dir(cfg), Scaler.from_json(_train_scaler(cfg)),
              _validation_labels(cfg), cfg, get_device(cfg["device"]), dirs, **optional)


def cmd_predict(cfg, args):
    """Previsioni del modello finale (o di un checkpoint) su una cartella qualsiasi nel formato degli split."""
    from src.evaluation.predict import model_scaler, run_predict
    from src.training.final_plan import load_final_plan
    folder = Path(args.dir).resolve()
    plan = None if args.checkpoint else load_final_plan(project_path(args.piano), cfg)
    checkpoint_dir = project_path(args.checkpoint_dir)
    scaler = model_scaler(checkpoint_dir, args.checkpoint)   # scaler.json accanto ai checkpoint, non i dati
    run_predict(folder, args.nome or folder.name, args.out, scaler, cfg,
                get_device(cfg["device"]), project_path(cfg["paths"]["predictions"]),
                project_path(cfg["paths"]["results"]), plan=plan,
                checkpoint_dir=checkpoint_dir, checkpoint=args.checkpoint)


def cmd_baseline(cfg, args):
    """Baseline: fit sulla parte train, previsioni salvate e controllate."""
    from src.checks.baselines import report_baseline
    from src.models.baselines import run_baseline
    out_dir = project_path(cfg["paths"]["predictions"])
    model, results = run_baseline(args.name, _data_dir(cfg), project_path(cfg["data"]["validation_file"]),
                                  cfg["quantiles"], out_dir)
    report_baseline(args.name, model, results)
    print(f"\nPrevisioni salvate in {cfg['paths']['predictions']}/{args.name}/")


# --- Riga di comando -----------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Forecasting probabilistico di NDVI, GNDVI, EVI")
    parser.add_argument("--config", default="config.yaml", help="file di configurazione YAML")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="CHIAVE=VALORE", help="sovrascrive un valore della config (ripetibile)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="conta i campioni di ogni split").set_defaults(func=cmd_info)
    p = sub.add_parser("valsplit", help="validation ricavata da train e suo file")
    p.add_argument("--save", action="store_true", help="scrive la validation nel file versionato")
    p.set_defaults(func=cmd_valsplit)
    p = sub.add_parser("interfaccia", help="controlla l'interfaccia dati su tutte le finestre")
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--fill", action="store_true", help="formato riempito: NaN riempiti e maschere")
    p.set_defaults(func=cmd_interfaccia)

    p = sub.add_parser("dataloader", help="controllo finale del dataloader su tutti i batch")
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    p.add_argument("--senza-target", action="store_true",
                   help="controlla lettura di una copia di id senza target/target_mask/target_timestamps")
    p.set_defaults(func=cmd_dataloader)

    p = sub.add_parser("storia", help="controlla ultimo valore osservato e giorni ai target")
    p.add_argument("--split", default="id", choices=[s for s in SPLITS if s != "train"],
                   help="split di valutazione su cui controllare (train richiede le etichette)")
    p.set_defaults(func=cmd_storia)

    p = sub.add_parser("modello", help="controlla il modello della config sui primi batch di uno split")
    p.add_argument("--split", default="id", choices=[s for s in SPLITS if s != "train"],
                   help="split su cui passare il modello (train richiede le etichette)")
    p.add_argument("--batches", type=int, default=3, help="quanti batch controllare")
    p.set_defaults(func=cmd_modello)

    p = sub.add_parser("overfit", help="sanity check: la loss scende quasi a zero su poche finestre")
    p.add_argument("--finestre", type=int, default=100, help="quante finestre della parte train")
    p.add_argument("--passi", type=int, default=2000, help="quanti passi di ottimizzazione")
    p.set_defaults(func=cmd_overfit)

    p = sub.add_parser("prima-run", help="prima run su una parte di train: curve di loss e metriche "
                       "sulla validation")
    p.add_argument("--frazione", type=float, default=0.2, help="frazione della parte train da usare")
    p.add_argument("--epoche", type=int, default=15, help="numero di epoche")
    p.set_defaults(func=cmd_prima_run)

    sub.add_parser("test", help="test su dati sintetici della cartella tests/, senza DATA/; "
                   "per filtrarli: python -m pytest -k <nome>").set_defaults(func=cmd_test)

    sub.add_parser("divario", help="divario tra validation e test e regole per confrontare i modelli "
                   "").set_defaults(func=cmd_divario)

    sub.add_parser("feature-extra",
                   help="verifica disponibilità e valore di Köppen, tipo coltura e proxy E-OBS sulla validation",
                   description="Verifica disponibilità e valore informativo di Köppen, tipo coltura e "
                               "proxy meteo E-OBS sulla sola validation."
                   ).set_defaults(func=cmd_feature_extra)

    p = sub.add_parser("maschera", help="controlla la maschera dei target sui dati veri")
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    p.set_defaults(func=cmd_maschera)

    p = sub.add_parser("nan", help="analisi dei mancanti per feature e per split")
    p.add_argument("--plot", metavar="FILE.png", help="salva anche la heatmap per la slide")
    p.add_argument("--parti", action="store_true", help="aggiunge le parti della validation dentro train")
    p.set_defaults(func=cmd_nan)

    p = sub.add_parser("scaler", help="statistiche di scaler.json e effetto della normalizzazione")
    p.add_argument("--check", action="store_true",
                   help="verifica inversa(diretta(x)) = x su tutte le finestre")
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS,
                   help="split da controllare con --check")
    p.set_defaults(func=cmd_scaler)

    p = sub.add_parser("eda", help="analisi esplorativa del dataset")
    p.add_argument("--out", default="docs/figure/eda", help="cartella dei grafici")
    p.set_defaults(func=cmd_eda)

    p = sub.add_parser("metriche", help="metriche dei docenti sulle previsioni salvate di un modello")
    p.add_argument("modello", nargs="?", default="persistence",
                   help="cartella in predictions/ (default: persistence)")
    p.set_defaults(func=cmd_metriche)

    p = sub.add_parser("tabella", help="tabella delle metriche delle baseline in results/")
    p.add_argument("--modelli", nargs="+", default=list(BASELINES),
                   help="cartelle in predictions/ da mettere in tabella (default: tutte le baseline)")
    p.set_defaults(func=cmd_tabella)

    p = sub.add_parser("train", help="training completo: arresto anticipato sulla validation e checkpoint "
                       "migliore")
    p.add_argument("--nome", default="gru-base", help="nome della run: checkpoints/<nome>.pt e "
                   "results/training/<nome>/")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("tune", help="tuning degli iperparametri con la ricerca casuale: piano in tuning.yaml, "
                       "scelta sulla validation; rilanciandolo riprende dalle run mancanti")
    p.add_argument("--piano", default="tuning.yaml", help="file YAML del piano del tuning")
    p.add_argument("--nome", default="tuning", help="sottocartella di results/, checkpoints/ e predictions/ "
                   "dove vanno le run: un nome diverso per ogni piano")
    p.add_argument("--intervallo", nargs=2, type=int, metavar=("PRIMA", "ULTIMA"),
                   help="esegue solo le configurazioni iniziali nell'intervallo inclusivo (da 1), "
                        "senza selezionare le finaliste")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("evaluate", help="valuta un checkpoint: previsioni e tabella sulla validation")
    p.add_argument("--checkpoint", required=True, help="file .pt salvato dal training (src/models/checkpoint.py)")
    p.add_argument("--splits", nargs="+", default=[VALIDATION], choices=list(PREDICTION_SETS),
                   help="insiemi da valutare; id, ood-s e ood-t solo per il modello finale (non entrano nella "
                        "tabella); escluse = aree di train fuori dal filtro, solo per la calibrazione")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("ensemble", help="media delle previsioni salvate di più modelli (es. i seed del vincitore)")
    p.add_argument("--modelli", nargs="+", required=True,
                   help="cartelle in predictions/ con le previsioni dei membri (es. tuning/config-07-seed42)")
    p.add_argument("--nome", required=True, help="cartella dell'ensemble in predictions/")
    p.set_defaults(func=cmd_ensemble)

    p = sub.add_parser("errori", help="errori di un modello per step, giorni e mese sulla validation")
    p.add_argument("modello", help="cartella in predictions/ con validation.npz (baseline o checkpoint valutato)")
    p.add_argument("--riferimento", default="persistence", help="modello di confronto (default: persistence)")
    p.set_defaults(func=cmd_errori)

    p = sub.add_parser("calibrazione", help="regola 2: calibrare gli intervalli su val-zone?")
    p.add_argument("modelli", nargs="*",
                   help="cartelle in predictions/ con validation, id, ood-s e ood-t (default: persistence quantreg)")
    p.set_defaults(func=cmd_calibrazione)

    p = sub.add_parser("grafici", help="grafici finali: coverage per insieme ed esempi di previsione")
    p.add_argument("modello", help="cartella in predictions/ con validation, id, ood-s e ood-t")
    p.set_defaults(func=cmd_grafici)

    p = sub.add_parser("ablazioni", help="tabella delle ablation sulla validation, da previsioni salvate")
    p.set_defaults(func=cmd_ablazioni)
    p = sub.add_parser("meteo-mese", help="meteo mancante: media per mese contro media unica sulla validation")
    p.set_defaults(func=cmd_meteo_mese)

    p = sub.add_parser("slide", help="genera le slide dei risultati (Blocco 3) nel template HTML")
    p.set_defaults(func=cmd_slide)

    p = sub.add_parser("calibrazione-escluse", help="calibrazione degli intervalli tarata su metà delle aree di "
                       "train escluse dal filtro e verificata sull'altra metà")
    p.add_argument("modelli", nargs="+", help="cartelle in predictions/ con escluse.npz (evaluate --splits escluse)")
    p.set_defaults(func=cmd_calibrazione_escluse)

    p = sub.add_parser("finale", help="rifà il modello finale del piano finale.yaml: allena una rete per seed, "
                       "le valuta su tutti gli insiemi, fa l'ensemble e la calibrazione sulle aree escluse")
    p.add_argument("--piano", default="finale.yaml", help="file YAML del modello finale")
    p.add_argument("--da-checkpoint", help="cartella con i checkpoint <config>-seed<seed>.pt già allenati: "
                   "non si allena, si controlla che siano la rete del piano")
    p.add_argument("--confronta", help="cartella con checkpoint degli stessi nomi: stampa la differenza massima "
                   "dei pesi (0 = run riprodotta in modo esatto)")
    p.set_defaults(func=cmd_finale)

    p = sub.add_parser("predict", help="previsioni del modello finale su una cartella qualsiasi con un .npz e un "
                       ".json per area (es. il test nascosto); se ci sono i target stampa anche le metriche")
    p.add_argument("--dir", required=True, help="cartella con i file <area>.npz e <area>.json")
    p.add_argument("--nome", help="nome dell'insieme (default: nome della cartella); non può essere validation, "
                   "id, ood-s, ood-t o escluse")
    p.add_argument("--out", help="file .npz delle previsioni (default: predictions/<modello>/<nome>.npz)")
    p.add_argument("--piano", default="finale.yaml", help="file YAML del modello finale")
    p.add_argument("--checkpoint-dir", default="checkpoints/finale",
                   help="cartella con i checkpoint del modello finale e scaler.json")
    p.add_argument("--checkpoint", help="un solo checkpoint .pt al posto del modello finale (senza ensemble "
                   "né calibrazione)")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("baseline", help="calcola, salva e controlla le previsioni di una baseline")
    p.add_argument("name", choices=BASELINES)
    p.set_defaults(func=cmd_baseline)

    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(project_path(args.config), args.overrides)
    set_seed(cfg["seed"])
    args.func(cfg, args)


if __name__ == "__main__":
    main()
