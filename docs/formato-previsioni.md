# Formato del file delle previsioni

Formato implementato e controllato da `src/evaluation/predictions.py` (`save_predictions`, `load_predictions`, `check_predictions`). Lo usano **tutti** i modelli (baseline e reti) per salvare le previsioni, e lo legge lo script delle metriche.

## Dove si salva

Un file per modello e per insieme di valutazione:

```
predictions/<modello>/<insieme>.npz
```

- `<modello>`: nome del modello o della baseline (es. `persistence`, `quantreg`);
- `<insieme>`: `validation`, `id`, `ood-s`, `ood-t`, oppure il nome della cartella passata a `predict` (es. il test nascosto);
- `.npz` compresso (`np.savez_compressed`); la cartella `predictions/` non è versionata.

## Contenuto

N = numero di finestre, nell'ordine in cui il dataset le restituisce. Q = numero di quantili (3).

| Chiave | Forma | Tipo | Contenuto |
|---|---|---|---|
| `pred` | (N, 3, 3, Q) | float32 | previsioni in **scala originale**, assi [step, indice, quantile] |
| `quantiles` | (Q,) | float32 | livelli dei quantili, crescenti: 0.1, 0.5, 0.9 (da `config.yaml`) |
| `y` | (N, 3, 3) | float32 | target veri [step, indice], NaN dove mancano |
| `y_mask` | (N, 3, 3) | bool | True = target mancante |
| `area` | (N,) | str | area (file) della finestra |
| `idx` | (N,) | int64 | indice della finestra nell'area |
| `part` | (N,) | str | `val-zone` / `val-cubi` per la validation, `esterno` per una cartella letta da `predict`, altrimenti il nome dello split |
| `target_dates` | (N, 3) | datetime64[D] | data di ciascuno dei 3 target |
| `days_to_target` | (N, 3) | int16 | giorni dall'ultimo passaggio osservato a ciascun target, da `days_to_targets` (`src/data/history.py`) |
| `climate` | (N,) | str | classe di Köppen della finestra (es. `Csa`, `unknown`) |
| `naive` | (N, 3) | float32 | persistenza per la MASE dei docenti: ultimo valore valido di NDVI, GNDVI, EVI nella storia, da `last_observation` di `metrics.py` dei docenti (`naive_forecast`); NaN se un indice non ha valori validi |

**Ordine degli assi:**

- step: i 3 passaggi clear-sky futuri, dal più vicino al più lontano;
- indice: `NDVI`, `GNDVI`, `EVI` (l'ordine di `targets` in `config.yaml`);
- quantile: l'ordine di `quantiles`; per ogni finestra, step e indice i valori sono **non decrescenti** (q0.1 ≤ q0.5 ≤ q0.9).

## Regole

- **Scala originale:** le previsioni si salvano già riportate in scala originale (`Scaler.predictions_inverse`); le metriche si calcolano su questi valori.
- **Target mancanti:** si lasciano NaN con `y_mask = True`, senza riempirli; le metriche li escludono con `y_mask`.
- **Persistenza `naive`:** si calcola dai campioni grezzi al salvataggio, così le metriche dei docenti (MASE) si calcolano dal solo file. I file salvati prima dell'adozione di `metrics.py` non hanno questa chiave: `load_predictions` li rifiuta e vanno rigenerati.
- **Test nascosto senza target:** `y` e `y_mask` ci sono lo stesso, con `y` tutto NaN e `y_mask` tutto True (è quello che restituisce già il dataloader). Così il file ha sempre le stesse chiavi; le metriche su quell'insieme non sono definite.
- **Una finestra = una riga:** `area` + `idx` (+ `part`) identificano la finestra nei dati, per ritrovarla o confrontare modelli diversi riga per riga.

## Perché queste scelte

