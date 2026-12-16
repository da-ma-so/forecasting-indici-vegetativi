# Modello

Architettura e loss · codice in `src/models/network.py` e `src/training/losses.py` · opzioni in `config.yaml`, sezione `model` · test in `tests/test_models.py` · controllo sui dati veri: `python -m src.main modello`

## In breve

Un solo modello: una **rete ricorrente a due rami** (storia → futuro) che prevede la **variazione rispetto all'ultimo valore osservato** (residuo sulla persistenza), con i **quantili ordinati per costruzione**. Uscita `(B, 3, 3, 3)` = [step, indice, quantile], nella scala dei target normalizzati come `batch.y`.

```
x_hist (B, T_h, 27) ──► rete ricorrente storia ──► stato all'ultimo giorno vero
                                                          │ stato iniziale
x_fut  (B, T_f, 23) ──► rete ricorrente futuro ◄──────────┘
                              │ uscita nei giorni dei target (target_pos)
                              ▼
          (B, 3, H) + giorni dall'ultimo passaggio / 30
                              │ testa MLP, condivisa dai 3 step
                              ▼
          9 valori per step ──► quantili ordinati ──► + ultimo valore osservato ──► pred (B, 3, 3, 3)
```

## Perché questa architettura

1. **Rete ricorrente:** storia e futuro sono sequenze giornaliere di lunghezza variabile (storia da 11 a 126 giorni, futuro da 15 a 115). Una rete ricorrente le legge così come sono. Un MLP vuole un input di lunghezza fissa, quindi solo riassunti fatti a mano, ed è in pratica la baseline di quantile regression con qualche non linearità in più.
2. **Due rami (fusione intermedia):** storia e futuro hanno feature diverse (27 e 23 colonne: il futuro non ha gli indici). Il ramo del futuro parte dallo stato della storia, quindi legge il meteo sapendo da che vegetazione si parte. In ogni giorno dei target la rete ha visto il meteo fino a quel giorno, e attraverso sin e cos di Fourier anche la stagione.
3. **Residuo sulla persistenza:** la persistenza spiega già molto (R² dell'NDVI su train 0, 73 / 0, 66 / 0, 56 agli step 1 / 2 / 3). Il modello impara solo la correzione, che è più piccola del livello. L'ultimo valore si prende con `last_observed_targets`, che usa le statistiche dei target: gli indici della storia normalizzati avrebbero un bias.
4. **Parte dalla persistenza:** l'ultimo strato della testa parte da pesi nulli, quindi il modello non allenato prevede come mediana esattamente l'ultimo valore osservato. Il training parte dalla baseline più forte invece che dal caso.
5. **Orizzonte in giorni:** l'errore della persistenza cresce di circa 0,02 ogni 10 giorni dall'ultimo passaggio. Per questo la testa riceve i giorni ai target, divisi per 30 per tenerli in una scala simile agli altri input.
6. **Un solo modello con 9 uscite:** i 3 indici sono molto correlati (NDVI-GNDVI 0,95, NDVI-EVI 0,89) e condividono la stessa dinamica.

## Quantili che non si incrociano

La testa produce 3 numeri liberi per ogni indice e step. Il centrale è la mediana; gli altri due diventano distanze positive con `softplus`:

```
q0.5 = m      q0.1 = m − softplus(a)      q0.9 = m + softplus(b)
```

Così q0.1 ≤ q0.5 ≤ q0.9 sempre, qualunque cosa impari la rete (funzione `ordered_quantiles`). Con 5 quantili le distanze si sommano verso l'esterno. Riordinare i quantili dopo (sort) o penalizzare gli incroci nella loss sono le alternative: la prima cambia quale uscita impara quale quantile, la seconda non dà la garanzia. La verifica sui dati veri: 0% di quantili incrociati su tutti gli insiemi.

### Prova: exp al posto di softplus

**Domanda.** La softplus è la funzione giusta per le distanze tra i quantili? L'unica alternativa equivalente (positiva, liscia, con gradiente ovunque) è exp: ReLU ha gradiente 0 per valori negativi e l'intervallo può chiudersi sulla mediana senza riaprirsi, la GELU scende sotto lo 0 e i quantili si incrocerebbero.

**Regola, fissata prima dei numeri.** Si passa a exp solo se la differenza appaiata del CRPS (ens-exp − ens-finale) ha l'intervallo bootstrap al 95% sulle tile tutto sotto lo 0 per ogni indice, sia su val-zone sia su val-cubi. Il confronto è prima della calibrazione, che altrimenti riscalerebbe le ampiezze di tutti e due.

**Comandi.** Opzione `model.gap_activation: exp` (default `softplus`, quindi checkpoint e modello finale restano validi); le 3 reti di config-22 con gli stessi seed e lo stesso training:

```bash
python -m src.main --set model.cell=gru --set train.lr=0.001 --set model.hidden_size=128 --set model.dropout=0.17 \
  --set model.num_layers=2 --set model.bidirectional_future=true --set model.gap_activation=exp --set seed=42 train --nome exp-seed42
python -m src.main evaluate --checkpoint checkpoints/exp-seed42.pt          # e lo stesso con seed 1 e 2
python -m src.main ensemble --modelli exp-seed42 exp-seed1 exp-seed2 --nome ens-exp
python -m src.main errori ens-exp --riferimento ens-finale
```

**Risultati** (validation, [results/errori/ens-exp.md](../results/errori/ens-exp.md)): differenza del CRPS ens-exp − ens-finale, con l'intervallo al 95%.

| Indice | val-zone (6 tile) | val-cubi (25 tile) |
|---|---|---|
| NDVI | −0,0007 [−0,0014; −0,0000] | +0,0002 [+0,0001; +0,0003] |
| GNDVI | −0,0007 [−0,0011; −0,0002] | +0,0002 [+0,0001; +0,0003] |
| EVI | −0,0004 [−0,0009; +0,0002] | +0,0003 [+0,0002; +0,0004] |

Epoche migliori 15, 11 e 16 (seed 42, 1, 2), come quelle della softplus (17, 15, 16). Prima della calibrazione exp dà intervalli più larghi (coverage della validation per step e indice tra 74% e 80%, contro 71-77%), coerente con l'ampiezza di partenza più grande: con l'ultimo strato a zero la distanza iniziale vale exp(0) = 1 invece di softplus(0) = ln 2 ≈ 0,69.

**Decisione: resta la softplus.** La regola non passa: su val-cubi exp è peggiore per tutti e tre gli indici, con intervalli tutti sopra lo 0. Su val-zone è un po' meglio, ma in modo chiaro solo per il GNDVI. Le differenze sono piccole (al massimo 0,0007, il 3% del CRPS) e di segno opposto sulle due parti della validation: la funzione delle distanze è una scelta di secondo ordine. Cambiarla avrebbe chiesto di rifare calibrazione, checkpoint della release, tabelle e slide senza un miglioramento dimostrato.

## Loss

**Pinball loss media sui 9 target validi × 3 quantili**, sui target normalizzati (`pinball_loss` in `src/training/losses.py`). Per il quantile q e l'errore e = y − previsione:

```
pinball_q(e) = max(q·e, (q − 1)·e)
```

Sotto-stimare costa q, sovra-stimare costa 1 − q: per q = 0.9 sotto-stimare costa 9 volte di più, quindi la previsione si sposta in alto finché solo il 10% dei target resta sopra. Il minimo della media è proprio il quantile q della distribuzione dei target. I target mancanti (`y_mask`) non entrano nella media e non danno gradiente.

**Perché questa loss.** Le slide dei docenti lasciano libera la loss ("any objective that yields the three quantiles") e valutano con CRPS, pinball e coverage sui quantili e con RMSE, MAE, WMAPE e MASE sulla mediana. La pinball è la metrica di valutazione stessa:
- la **pinball** dei docenti è questa formula, in scala originale;
- il **CRPS** con 3 quantili è una media pesata delle pinball dei quantili (pesi 0.4, 0.8, 0.4 in `metrics.py` dei docenti, `docs/metriche.md`);
- la pinball del quantile 0.5 è **MAE / 2**: la mediana è ottimizzata per il MAE.

Allenare con un'altra loss (per esempio una gaussiana con media e varianza) vorrebbe dire ottimizzare una cosa e farsi valutare su un'altra.

**Perché sui target normalizzati, se le metriche sono in scala originale.** La normalizzazione (standardizzazione + arcsinh) è monotona crescente, e i quantili si conservano con le trasformazioni monotone: il quantile 0.9 dei target normalizzati, riportato indietro con l'inversa, è il quantile 0.9 dei target originali. Quindi la previsione ideale è la stessa nelle due scale. Cambia solo il peso di ciascun indice quando il modello deve dividere la sua capacità: un errore normalizzato vale circa errore / deviazione standard, quindi GNDVI pesa il 41%, EVI il 31% e NDVI il 28% (`docs/interfaccia-dati.md`, "Cosa non si conserva").

| Alternativa | Perché non ora |
|---|---|
| Pesi per indice ∝ deviazione standard dei target (circa la pinball in scala originale) | guadagno atteso piccolo: cambia solo la divisione della capacità tra gli indici, che i docenti valutano separatamente; costa almeno una run di tuning. Non provato |
| Loss in scala originale (attraverso `predictions_inverse`) | `sinh` cresce in modo esponenziale: con previsioni estreme il gradiente esplode e le finestre anomale (acqua, neve, suolo nudo) dominano |

**Controlli** (`tests/test_losses.py`):
- **caso a mano con 9 uscite diverse:** un valore diverso per ogni step, indice e quantile, più un target mancante con una previsione enorme che non deve contare (risultato atteso 0,0625). Se gli assi di `pred` fossero in un altro ordine (step↔indice, indice↔quantile, step↔quantile), la loss cambierebbe: un caso con valori uguali per tutti i target non se ne accorgerebbe;
- **forme:** `y` deve avere la forma di `pred` senza l'asse dei quantili. Prima del controllo `y` di forma (3, 3), (B, 1, 3) o (1, 3, 3) passava per broadcasting e dava un numero sbagliato senza errori; ora si ferma con un messaggio. Il controllo è in `pinball_values`, l'unica implementazione della formula, quindi vale anche per le metriche;
- **con il modello:** la loss sull'uscita del modello non allenato coincide con la stessa previsione costruita a mano (persistenza ± ln 2).

## Padding

Nel batch le sequenze sono allungate con zeri in coda fino alla più lunga. Le reti si fermano all'ultimo giorno vero di ogni finestra con `pack_padded_sequence`. Prendere `out[:, -1]`, come nei notebook del corso dove le finestre hanno tutte la stessa durata, leggerebbe un giorno di padding senza dare nessun errore. Il test `test_il_padding_non_cambia_la_previsione` controlla che una finestra dia la stessa previsione da sola e dentro un batch con finestre più lunghe.

## Opzioni (sezione `model` di `config.yaml`)

| Opzione | Valori | Default | Nota |
|---|---|---|---|
| `cell` | `gru`, `lstm`, `rnn` | `gru` | parametri con H = 64: GRU 39.753, LSTM 51.401, RNN 16.457 |
| `hidden_size` | intero | 64 | |
| `num_layers` | intero ≥ 1 | 1 | 2 = rete ricorrente profonda |
| `dropout` | 0-1 | 0,1 | nella testa e, con più strati, tra uno strato e l'altro |
| `bidirectional_future` | bool | false | il futuro è tutto noto in input, quindi leggerlo anche all'indietro è lecito; la storia resta in avanti |
| `horizon_scale_days` | numero | 30 | divisore dei giorni ai target |

Si confrontano nel tuning sulla validation, con un budget di run fissato prima.

**GRU come default:** ha meno parametri dell'LSTM a parità di dimensione e nel notebook 04 del corso fa meglio dell'LSTM (RMSE di validation 1242 contro 1774 MW). In quel notebook la RNN semplice batte entrambe (1105), ma su finestre di 48 passi; le nostre arrivano a 126 giorni di storia e 115 di futuro, dove la RNN semplice rischia il vanishing gradient. Per questo resta un'opzione da misurare, non il default. In quel notebook l'epoca migliore era l'ultima per tutti e tre i modelli: il confronto andrebbe rifatto allenando fino a convergenza.

## Modelli considerati e scartati

Tra i modelli visti a lezione che si applicano a sequenze giornaliere:

| Modello | Perché non lo usiamo |
|---|---|
| MLP su riassunti | input di lunghezza fissa: perde la sequenza giornaliera; è quasi la baseline di quantile regression |
| TCN (convoluzioni causali dilatate) | fattibile, ma più iperparametri (kernel, dilatazioni) con un budget di 10-15 run |
| GRU-FCN / LSTM-FCN | un ramo convoluzionale in parallelo complica il modello senza un vantaggio chiaro su questi dati |
| Early fusion (una sola rete su storia + futuro) | storia e futuro hanno colonne diverse; si possono provare come variante se resta tempo |
| MMTM, cross-attention | troppo complessi per il tempo disponibile |
| Transformer | idem; con questo budget più rischio che guadagno |

## Da verificare

La scelta si conferma solo con i numeri della validation. Il modello deve battere la persistenza e soprattutto la quantile regression (pinball sulla validation NDVI 0,0190, GNDVI 0,0156, EVI 0,0178, `results/baseline.md`). Se non ci riesce, si rivede: è il criterio dell'overfit, della prima run e del tuning.
