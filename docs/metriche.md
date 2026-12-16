# Metriche

Le metriche sono quelle di **`metrics.py` dei docenti**, mandato il 4 dicembre 2026 "per garantire uniformità nella valutazione". Il file è copiato **senza modifiche** in `src/evaluation/official_metrics.py`. `src/evaluation/metrics.py` (Sofia) è solo un adattatore: porta il file delle previsioni ([formato-previsioni.md](formato-previsioni.md)) nella forma che vuole `metrics()` e raccoglie i risultati per indice. Nel progetto non c'è nessun'altra implementazione delle formule delle metriche. Test in `tests/test_metrics.py`.

Tutte le metriche sono in **scala originale**, per split e per indice (NDVI, GNDVI, EVI). Sono calcolate su tutti gli **item validi**, dove un item è una coppia (finestra, step). Un item è valido se il target non è NaN e se |target| ≤ 1. Il secondo criterio è dei docenti, e oggi non esclude nessun target in nessuno dei 4 split.

## Cosa calcola `metrics()` dei docenti

| Metrica (nome nelle tabelle) | Formula | Chiave di `metrics()` |
|---|---|---|
| MAE | media di \|y − mediana\| | `mae` |
| RMSE | radice della media di (y − mediana)² | `rmse` |
| WMAPE | somma \|y − mediana\| / somma \|y\| (rapporto di somme) | `wmape` |
| MASE | MAE del modello / MAE della persistenza **sugli stessi item dello stesso split** | `mase` |
| PINBALL | per item, media sui quantili di max(q·e, (q−1)·e) con e = y − previsione; poi media sugli item | `pinball_loss` |
| CRPS | per item, 2 × integrale a trapezi della pinball sui livelli dei quantili; poi media sugli item | `crps` |
| COVERAGE | quota di item con primo quantile ≤ y ≤ ultimo quantile (bordi compresi); attesa 0.8 | `coverage` |
| INTERVAL_WIDTH | media di (ultimo quantile − primo quantile) | `interval_width` |
| CROSSING_RATE | quota di item con quantili incrociati (sempre 0 con il nostro formato, che li vieta) | `crossing_rate` |

La mediana è il quantile 0.5 (la funzione si ferma se manca). `metrics()` restituisce anche MSE, la pinball di ogni quantile e la deviazione standard di ogni metrica sugli item. Per mostrarne una nelle tabelle basta aggiungere una riga a `OFFICIAL_KEYS` in `src/evaluation/metrics.py`.

## Come si usa

```python
from src.evaluation.metrics import evaluate_predictions, evaluate_data
values = evaluate_predictions(pred, y, y_mask, naive, quantiles)               # {metrica: (3,)}
values = evaluate_predictions(pred, y, y_mask, naive, quantiles, by_step=True) # {metrica: (3 step, 3 indici)}
values = evaluate_data(load_predictions(path))                                 # direttamente dal file
```

- **Forme:** `pred` (N, 3, 3, Q), `y` e `y_mask` (N, 3, 3), `naive` (N, 3).
- **Target mancanti:** `y_mask` diventa NaN nei target, che è il modo in cui `metrics()` riconosce i mancanti. Così si può escludere anche un sottoinsieme di target presenti (per esempio una fascia di giorni in `src/exploration/gap.py`). Un target NaN non segnato in `y_mask` ferma il calcolo, perché indica una maschera sbagliata.
- **Per step:** con `by_step=True` la MASE di ogni step si calcola con la persistenza sugli item di quello step.
- **Gruppo senza target validi:** dà NaN, senza avvisi.
- **`naive=None`:** si usa quando la MASE non serve (per esempio nei confronti tra due modelli in `feature-extra`). La MASE vale allora NaN.
- **Previsione puntuale (Q = 1, `quantiles=[0.5]`):** le metriche sui quantili valgono NaN.

## Persistenza della MASE

`metrics()` vuole la persistenza di ogni finestra: l'ultimo valore valido di ogni indice nella storia, cioè `last_observation()` dei docenti. Si salva **nel file delle previsioni**, nella chiave `naive` (N, 3), con `naive_forecast` in `src/evaluation/predictions.py`. Così le metriche si calcolano dal solo file, senza rileggere `DATA/`, anche sul test nascosto.

Per costruzione la baseline di persistenza deve avere **MASE = 1** su ogni insieme e indice. La sua mediana usa `last_clear_sky`, la persistenza della MASE usa `last_observation` dei docenti: `tabella` e `metriche` controllano che coincidano (`check_persistence_mase`) e si fermano con un messaggio se non è così. Sui dati sintetici dei test coincidono (`tests/test_predictions.py`).

## CRPS di ogni item (confronti appaiati)

Il bootstrap sulle tile (`src/exploration/extra_features.py`, `gap.py`) ha bisogno del CRPS di ogni item, mentre `metrics()` restituisce solo la media. `crps_per_item` lo calcola come somma delle pinball dei quantili pesate con `crps_weights`. I pesi si ottengono applicando la funzione del trapezio dei docenti alla matrice identità, quindi la loro formula non viene riscritta. Con 0.1/0.5/0.9 i pesi valgono 0.4, 0.8 e 0.4. Un test controlla che la media di `crps_per_item` sia il CRPS di `metrics()`.

## Scelte superate da `metrics.py` dei docenti

Prima di ricevere lo script avevamo deciso due cose. Sono entrambe superate dalla richiesta dei docenti di usare il loro script.

| Punto | Prima | Ora (`metrics.py` dei docenti) |
|---|---|---|
| MASE | MAE / MAE della persistenza sulla parte train di train, un divisore fisso per indice (`splits/mase_scale.json`, opzione B) | MAE / MAE della persistenza sullo stesso split e sugli stessi item (era l'opzione C). La persistenza vale 1 su ogni split |
| CRPS | 2 × pinball media sui quantili: pesi 2/3, 2/3, 2/3 (opzione A) | 2 × integrale a trapezi: pesi 0.4, 0.8, 0.4. La mediana pesa il doppio dei quantili esterni |
| Target esclusi | solo i mancanti (`y_mask`) | mancanti e \|y\| > 1 |
| Metriche in più | nessuna | INTERVAL_WIDTH e CROSSING_RATE nelle tabelle; MSE e deviazioni standard disponibili |

**Differenza numerica sul CRPS**, nell'esempio a mano di `tests/test_metrics.py`. Con y = 1 e quantili previsti 0.9 / 1.0 / 1.3, le pinball valgono 0.01 / 0 / 0.03:
- CRPS dei docenti: 0.4 · 0.01 + 0.8 · 0 + 0.4 · 0.03 = **0.016**;
- vecchio CRPS: 2 × 0.04 / 3 = **0.0267**.

In generale i due valori coincidono solo se le tre pinball sono uguali. Con i quantili tutti uguali alla mediana, il vecchio CRPS era esattamente il MAE, mentre quello dei docenti vale 0.8 × MAE: per un errore e > 0 le pinball sono 0.1·e, 0.5·e e 0.9·e, quindi 0.4·0.1·e + 0.8·0.5·e + 0.4·0.9·e = 0.8·e. Per questo i CRPS calcolati con la formula vecchia non si confrontano con quelli nuovi.

**Cosa è stato tolto:** `splits/mase_scale.json`, il comando `mase`, le funzioni `mase_scale_from_train`, `save_mase_scale` e `load_mase_scale`, la sezione `metrics` di `config.yaml` e le nostre formule di MAE, RMSE, WMAPE, MASE, pinball, CRPS e coverage.

**Numeri da rifare:** le tabelle in `results/` e i numeri delle baseline in questo file e in [baseline.md](baseline.md) erano calcolati con le metriche vecchie, sul train completo e con la validation precedente. Si rifanno con `python -m src.main tabella`. Anche i file in `predictions/` vanno rigenerati, perché senza la chiave `naive` non si leggono più.

## Tabella delle metriche

`python -m src.main tabella` calcola le metriche di tutte le baseline su tutti gli insiemi e scrive:

- [`results/baseline.md`](../results/baseline.md): una tabella per insieme (validation, id, ood-s, ood-t), con righe = baseline e indice e colonne = le metriche di `ALL_METRICS`;
- `results/baseline.csv`: gli stessi numeri, una riga per modello, insieme e indice, per le tabelle e i grafici finali.

```bash
python -m src.main baseline persistence    # (e climatology, climatology-koppen, quantreg)
python -m src.main tabella                 # tutte le baseline; si ferma se la persistenza non ha MASE = 1
python -m src.main metriche persistence    # tutte le metriche di un modello, a schermo
```

La validation è val-zone + val-cubi insieme. La tabella dei checkpoint (`python -m src.main evaluate`) e quella del tuning usano le stesse funzioni.
