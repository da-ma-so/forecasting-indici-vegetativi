# Interfaccia dati

Cosa esce dal dataloader e in che forma devono uscire le previsioni. Modello (Maria), metriche (Sofia) e baseline (Dario) si basano su questo documento.

Interfaccia, valori mancanti, maschera dei target e dataloader · codice in `src/data/batch.py`, `src/data/targets.py` e `src/data/dataset.py` (nomi e colonne in `src/data/columns.py`) · controllo: `python -m src.main interfaccia` (formato grezzo), `python -m src.main interfaccia --fill` (formato riempito), `python -m src.main maschera` (maschera dei target) e `python -m src.main dataloader` (dataloader del modello)

## In breve

- Una **finestra** = 3 passaggi clear-sky passati + i giorni fino ai 3 passaggi futuri da prevedere.
- L'input è **giornaliero**: storia e futuro sono sequenze di giorni, di lunghezza variabile. Nel batch si allungano fino alla più lunga (padding).
- **Maschere: `True` = valore mancante**, come nei file del corso. Il padding è anch'esso `True`.
- Target: `y` di forma `(B, 3, 3)` = **[step, indice]**.
- Previsione del modello: `(B, 3, 3, 3)` = **[step, indice, quantile]**.
- Il meteo futuro usato è `future`, che **contiene già il rumore**.
- **Al modello va il formato riempito**: nessun NaN, mancanti sostituiti con la media di train e una **maschera come feature** (1 = mancante). Non contiene `wind` e `day_of_year`. `x_hist` ha 27 colonne, `x_fut` 23: le posizioni **non** sono quelle dei file, si leggono con le costanti di `src/data/columns.py` (sezione "Colonne del formato riempito").

## Ordine delle feature

Le 21 feature hanno lo stesso ordine di `feature_names` nei `.json` (`FEATURE_NAMES` in `src/data/columns.py`). `window_sample` controlla che ogni area abbia proprio quest'ordine.

| Colonne | Gruppo (costante) | Feature |
|---|---|---|
| 0-7 | meteo E-OBS (`WEATHER`) | wind, humidity, solar_irradiance, rainfall, pressure, avg_temperature, min_temperature, max_temperature |
| 8-10 | nubi (`CLOUDS`) | thick_clouds, thin_clouds, clouds_shadows |
| 11-17 | calendario (`CALENDAR`) | day_of_year, poi sin/cos di Fourier di ordine 1, 2, 3 (sin_1, cos_1, sin_2, cos_2, sin_3, cos_3) |
| 18-20 | indici passati (`INDICES`) | NDVI, GNDVI, EVI clear-sky |

Target e indici seguono sempre lo stesso ordine: **0 = NDVI, 1 = GNDVI, 2 = EVI** (`INDEX_NAMES`).

Quantili: **0 = 0.1, 1 = 0.5, 2 = 0.9** (`quantiles` in `config.yaml`).

## Il batch

`collate_windows` restituisce un oggetto `Batch`. B = numero di finestre, T_h e T_f = giorni della storia e del futuro più lunghi del batch. Ci sono due formati: **grezzo** (`window_sample(...)`, valori dei file con i NaN) e **riempito** (`window_sample(..., fill=...)`, quello da dare al modello, vedi "Valori mancanti in input").

| Campo | Forma | Tipo | Significato |
|---|---|---|---|
| `x_hist` | (B, T_h, 21) grezzo · (B, T_h, 27) riempito | float32 | storia giornaliera: grezzo, le 21 feature dei file; riempito, 19 feature (senza wind e day_of_year) + 7 maschere + giorno clear-sky |
| `hist_mask` | (B, T_h, 21) | bool | True = mancante o padding |
| `hist_len` | (B,) | int64 | giorni veri di storia |
| `x_fut` | (B, T_f, 18) grezzo · (B, T_f, 23) riempito | float32 | futuro giornaliero, solo colonne 0-17 (meteo con rumore, nubi, calendario); riempito, 16 feature + 7 maschere |
| `fut_mask` | (B, T_f, 18) | bool | True = mancante o padding |
| `fut_len` | (B,) | int64 | giorni veri di futuro |
| `target_pos` | (B, 3) | int64 | in quale giorno di `x_fut` cade ciascuno dei 3 target |
| `y` | (B, 3, 3) | float32 | target [step, indice] |
| `y_mask` | (B, 3, 3) | bool | True = target mancante: escluso da loss e metriche |
| `meta` | dizionario di liste lunghe B | | vedi sotto |
| `normalized` | – | bool | True = feature e `y` normalizzati con lo Scaler di train (`window_sample(..., scaler=...)`, cioè `WindowDataset` con scaler). I due formati riempiti hanno la stessa forma: serve per sapere in che scala sono i valori |

`meta` contiene:
- `split`: train, id, ood-s o ood-t;
- `part`: per train, la parte della validation (train, val-zone, val-cubi), letta da `splits/validation.json` (funzione `validation_part`); per gli altri split, il nome dello split;
- `area` e `idx`: area (file `.npz`) e posizione della finestra nel file. Insieme identificano la finestra e servono per salvare le previsioni;
- `csv`: minicubo di origine;
- `climate`: classe di Köppen (in ood-s sempre `unknown`);
- `target_dates`: date dei 3 target (`AAAA-MM-GG`).

`batch.to(device)` sposta tutti i tensori su GPU o CPU.

## Com'è fatta una finestra (verificato su tutti gli split)

- **Storia:** da 11 a 126 giorni. Gli indici (colonne 18-20) sono validi **solo nei 3 giorni dei passaggi clear-sky** e NaN negli altri giorni. Ci sono sempre esattamente 3 giorni con i 3 indici validi.
- **Futuro:** da 15 a 115 giorni. Le colonne 18-20 sono sempre NaN, perché sono ciò che si prevede, e per questo `x_fut` le toglie. Il 3° target cade sempre entro la fine del futuro.
- **Rumore:** `future` = meteo vero + `future_noise`. Lo stesso giorno, preso dalla storia di un'altra finestra dello stesso minicubo, coincide esattamente con `future − future_noise`. Il rumore tocca solo le colonne 0-10, quindi le nubi nel futuro possono essere un po' negative. Si usa `future` perché a test il meteo futuro arriva già perturbato.
- **Target:** `y[b, s]` contiene NDVI, GNDVI, EVI del passaggio s (0, 1, 2). Nel download attuale nessun target manca, ma `y_mask` va usata lo stesso.
- **Maschere:** nei file la maschera coincide con `isnan` del valore. NaN solo nelle 7 feature meteo E-OBS (colonne 1-7) e negli indici della storia; mai in wind, nubi e calendario ([analisi-dataset.md](analisi-dataset.md), "Valori mancanti"). Ma `wind` vale 0 nel 53% dei giorni di train: dato mancante scritto come 0 (`docs/analisi-dataset.md`, sezione 8). Nel formato grezzo resta com'è nei file (0 e maschera False); nel formato riempito `wind` non c'è.

Controllo completo con `python -m src.main interfaccia` (circa 15 secondi). L'esito al 29 nov 2026 è "controlli ok" per tutte le finestre: train 104.699, id 3.336, ood-s 25.576, ood-t 6.511. Dal 9 dic 2026 train è filtrato alle 31 aree della lista dei docenti: `interfaccia --splits train` dà "controlli ok" su 55.298 finestre.

## Valori mancanti in input

La rete non può ricevere NaN: un solo NaN rende NaN la loss. Ogni valore mancante si **riempie con la media di train** della feature e si aggiunge una **colonna di maschera** (1 = valore mancante e riempito, 0 = valore vero), così il modello sa quali numeri sono inventati e può imparare a non fidarsene. È importante perché a test i mancanti sono molto più frequenti: finestre con almeno un NaN nel meteo 12% in train, 48% in id, 35% in ood-t.

**Valore di riempimento:** la media di `scaler.json` di train (`fill_values_from_scaler`). Dopo la normalizzazione vale esattamente 0, quindi `WindowDataset` riempie con 0 i dati già normalizzati. La media del mese al posto della media unica è stata provata e non adottata (sezione sotto).

| Colonne | Feature | Quando manca | Riempimento | Maschera |
|---|---|---|---|---|
| 0 | wind | **0 esatto** a minicubi interi (53% dei giorni in train, 4-12% negli altri split) | – | **escluso dall'input del modello** (sotto) |
| 1-7 | humidity, solar_irradiance, rainfall, pressure, t_avg, t_min, t_max | NaN, quasi sempre per tutta la finestra | media di train | 7 colonne |
| 8-10, 12-17 | nubi, sin/cos di Fourier | mai | – | – |
| 11 | day_of_year | mai | – | **escluso dall'input del modello** (sotto) |
| 18-20 | indici passati (solo storia) | NaN fuori dai 3 passaggi clear-sky | media di train | 1 colonna **"giorno clear-sky"** (1 = indici osservati), unica per i 3 indici perché mancano sempre insieme |
| padding | giorni oltre `hist_len` / `fut_len` | – | 0 | nessuna: si usano `hist_len` e `fut_len` |

### Media unica o media del mese per il meteo mancante: provata, non adottata

**Domanda.** La media unica di train è lontana dal valore tipico del giorno per le variabili stagionali: la radiazione media di train va da 79 W/m² a dicembre a 261 a luglio, la temperatura media da 7,9 °C a gennaio a 22,5 ad agosto ([results/meteo-mese/medie.md](../results/meteo-mese/medie.md)). Riempire con la media del mese dà al modello un valore più plausibile?

**Come.** Opzione `model.weather_fill` (`src/data/weather_fill.py`): `mean`, il default di sempre, oppure `month`, cioè la media di train del mese del giorno mancante per le 7 variabili E-OBS. Le altre colonne si riempiono come prima. Le medie si calcolano sulla sola parte train del train filtrato (non sulla validation), sui giorni di storia, perché il meteo del futuro ha il rumore dei docenti. Il mese di ogni giorno si ricava dalle date (`future_timestamps`), anni bisestili compresi. L'opzione sta nella sezione `model`, quindi viaggia nel checkpoint e `evaluate` riempie i dati come in training. Senza la chiave vale `mean`: il modello finale, i suoi checkpoint e tutti i risultati non cambiano. `predict` accetta solo reti con `mean`.

**Esperimento, deciso in anticipo.** Iperparametri del modello finale (config-22), seed 42, 1 e 2, ensemble dei 3 seed per ogni versione: 6 run in tutto. Le due versioni sono allenate sulla stessa macchina (GPU del PC di Dario, circa 7 minuti a run), perché tra CPU e GPU i pesi vengono un po' diversi e il confronto con le reti del Mac mescolerebbe i due effetti. Si guarda solo la validation, con differenza appaiata e bootstrap sulle tile come per le ablation. Regola di adozione: la media per mese si adotta solo se il guadagno supera il rumore tra seed.

```
P="--set model.cell=gru --set train.lr=0.001 --set model.hidden_size=128 --set model.dropout=0.17 --set model.num_layers=2 --set model.bidirectional_future=true"
python -m src.main $P --set model.weather_fill=mean  --set seed=42 train --nome meteo-media-seed42   # e seed 1, 2
python -m src.main $P --set model.weather_fill=month --set seed=42 train --nome meteo-mese-seed42    # e seed 1, 2
python -m src.main evaluate --checkpoint checkpoints/meteo-mese-seed42.pt                          # per ognuna delle 6
python -m src.main ensemble --modelli meteo-media-seed42 meteo-media-seed1 meteo-media-seed2 --nome ens-meteo-media
python -m src.main ensemble --modelli meteo-mese-seed42 meteo-mese-seed1 meteo-mese-seed2 --nome ens-meteo-mese
python -m src.main meteo-mese                                                                      # results/meteo-mese/
```

**Risultato** ([results/meteo-mese/confronto.md](../results/meteo-mese/confronto.md)). Nessuna differenza misurabile:

- pinball media dei seed 0,0131 per tutte e due le versioni; la loss di validation media dei 3 seed è 0,06757 con la media unica e 0,06749 con la media per mese;
- su tutte le finestre le differenze appaiate sono di circa 0,0001 e gli intervalli al 95% contengono lo 0, tranne uno: MAE dell'NDVI su `val-cubi`, +0,0001 [+0,0001, +0,0003], cioè un peggioramento minimo;
- sulle sole finestre con meteo mancante (2.117 su 11.344, il 18,7%) le differenze su `val-cubi` sono tra −0,0001 e +0,0001, con intervalli che contengono lo 0; su `val-zone` la media per mese fa un po' meglio su NDVI ed EVI (MAE −0,0007 e −0,0010), ma l'intervallo non è disponibile (sotto).

**Decisione: resta la media unica** (`mean`). Il guadagno non supera il rumore tra seed, e il modello riceve già il calendario (sin/cos di Fourier) e la maschera del dato mancante: può già correggere da solo il valore riempito in base alla stagione. Media per regione e per clima di Köppen erano scartate in partenza: per le regioni nuove (ood-s, test nascosto) non esistono, e il clima lì è sempre `unknown`.

**Limite noto.** Nelle righe "con meteo mancante" di `val-zone` gli intervalli sono "n.d.". Il comando maschera i target delle finestre senza meteo mancante invece di toglierle, quindi il bootstrap può pescare solo tile senza target validi e dividere 0 per 0 (avviso `RuntimeWarning` in `src/exploration/gap.py`). Le differenze medie sono giuste, gli intervalli no. Non cambia la decisione, perché su tutte le finestre e su `val-cubi` la differenza è nel rumore.

### Feature escluse dall'input del modello

**Scelta: `wind` e `day_of_year` non entrano nel formato riempito** (`EXCLUDED_INPUTS` in `src/data/columns.py`). Restano nel formato grezzo, in `FEATURE_NAMES` e nello Scaler, che seguono l'ordine dei file. Opzioni valutate:

- **(A, scelta) togliere `wind`.**
  - Nel futuro lo 0 non si riconosce: `future` ha già il rumore dei docenti, quindi un vento mancante vale circa 0 (tra −0,28 e +0,28 nel 90% dei casi) ma mai 0 esatto: in train nessuno dei 2.060.690 giorni futuri ha vento 0. Prima dell'esclusione il codice segnava come mancante il vento 0 solo nella storia; nel futuro il rumore entrava nel modello come vento vero.
  - La maschera del vento indicherebbe la regione: il vento è a 0 per minicubi interi, nel 75% delle finestre Csa (mediterraneo) e nello 0-9% di Cfb e Dfc. Inoltre è mancante nel 53% di train e solo nel 4-12% dei test.
  - Il vento è poco informativo: Spearman −0,03 con la variazione dell'NDVI, contro 0,2-0,3 delle altre variabili meteo (`docs/analisi-dataset.md`, sezione 8).
- **(B, scartata) tenere `wind` e riconoscere lo 0 sul vento vero (`future − future_noise`).** Toglie il bug ma non la scorciatoia sulla regione, e dipende da `future_noise`, che potrebbe mancare nel test nascosto.
- **Riempire con la media del vento positivo (2,5)**: non toglie la scorciatoia e rompe la regola "riempimento = 0 dopo la normalizzazione".

**`day_of_year`** è ridondante in modo esatto: i termini di Fourier valgono `sin/cos(2π·k·(doy−1)/366)`, quindi `doy = atan2(sin_1, cos_1)·366/(2π) + 1` (angolo in [0, 2π)), con errore massimo 3·10⁻⁵ su tutto train (arrotondamento float32). In più salta da +1,41 a −1,47 (normalizzato) a capodanno, e questo succede solo in train (6,1% delle finestre). Le baseline calcolano il giorno dalle date, non da questa colonna.

Per rimettere una feature basta toglierla da `EXCLUDED_INPUTS`: larghezze e posizioni si ricalcolano da sole.

### Colonne del formato riempito

| `x_hist` (27, `HIST_INPUT_NAMES`) | `x_fut` (23, `FUT_INPUT_NAMES`) |
|---|---|
| 0-18: le 19 feature dei file senza wind e day_of_year, nell'ordine dei file (`HIST_INPUT_FEATURES`) | 0-15: le 16 feature dei file senza wind e day_of_year (`FUT_INPUT_FEATURES`) |
| 19-25: maschere delle 7 meteo E-OBS (`HIST_MASK_COLS`) | 16-22: maschere delle 7 meteo E-OBS (`FUT_MASK_COLS`) |
| 26: giorno clear-sky (`CLEAR_SKY_COL`) | – |

**Le posizioni non sono quelle dei file.** Per esempio NDVI della storia è la colonna 18 dei file ma la 16 del formato riempito (`HIST_INPUT_INDICES` = 16-18). Il modello usa solo le costanti o `input_position(col)`, che dà la posizione nel formato riempito della colonna `col` dei file e solleva un errore se la colonna è esclusa:

```python
from src.data import HIST_INPUT_INDICES, CLEAR_SKY_COL, input_position, INDICES
ndvi_gndvi_evi = batch.x_hist[..., HIST_INPUT_INDICES]   # (B, T_h, 3), NON [..., INDICES]
rain = batch.x_hist[..., input_position(3)]              # rainfall
```

`hist_mask` e `fut_mask` restano con 21 e 18 colonne, nell'ordine dei file, uguali alle maschere dei file.

**Ordine dei passi** (`window_sample`): 1. normalizzazione di tutte le colonne dei file (solo con `scaler=`); 2. riempimento, scelta delle colonne del modello e colonne di maschera.

**Cosa non si fa, e perché:**
- **niente interpolazione nel tempo:** quando una feature manca, manca quasi sempre per tutta la finestra (96% dei casi in train), quindi non ci sono giorni vicini da cui interpolare;
- **niente imputazione dalle altre feature dello stesso giorno:** con una regressione lineare si ricostruiscono bene solo le temperature (R² 0,93-0,98), che però mancano sempre tutte insieme; per `wind` R² 0,19 (lineare), 0,46 con un modello non lineare su minicubi mai visti. In ogni caso il modello vede già le altre feature più la maschera e può imparare da sé la stessa relazione;
- **`wind` non si recupera dalle altre finestre dello stesso campo:** in train 11.452 minicubi hanno il vento sempre a 0 e solo 10 un periodo a 0; gli altri non lo hanno mai a 0, o solo per qualche giorno di calma (il vento è arrotondato all'intero);
- **i target non si riempiono mai:** restano NaN con `y_mask`.

**Fuga di dati:** `scaler.json` è calcolato su tutto lo split train, quindi anche sulle finestre della nostra validation (val-zone, val-cubi). Le medie differiscono da quelle della sola parte su cui si allena per meno di 0,1 deviazioni standard (tranne pressure, sotto), e la differenza è uguale per tutti i modelli confrontati: effetto trascurabile. Nessuna fuga verso id, ood-s e ood-t.

**Da sapere:**
- la media di wind in `scaler.json` (1,21 m/s) include gli zeri falsi: il vento vero ha media 2,5. Non conta per il modello, che non riceve `wind`.

Controllo: `python -m src.main interfaccia --fill` (circa 40 secondi). Esito al 1° dic 2026: "controlli ok" su tutte le finestre dei 4 split, con 27 e 23 colonne (nessun NaN in input, padding 0, maschere coerenti con `hist_mask` / `fut_mask`, nessun mancante in nubi e Fourier, esattamente 3 giorni clear-sky per finestra).

## Normalizzazione: cosa c'è in scaler.json e a cosa si applica

**Perché normalizzare:** le variabili hanno scale molto diverse (pressione circa 1017 hPa, NDVI tra 0 e 1, pioggia quasi sempre 0 ma con picchi oltre 100 mm). Una rete impara male se i numeri in ingresso hanno ordini di grandezza diversi, quindi si portano tutti su una scala simile, centrata su 0.

**La trasformazione** (`standardization_arcsinh`, README dei dati), con le statistiche di `scaler.json` di **train** per tutti gli split:

```
diretta:  y = arcsinh((x - mean) / sqrt(var + eps))        eps = 1e-5
inversa:  x = sinh(y) * sqrt(var + eps) + mean
```

1. la **standardizzazione** porta ogni variabile a media 0 e deviazione standard 1;
2. l'**arcsinh** lascia quasi uguali i valori vicini a 0 e schiaccia quelli lontani (cresce come un logaritmo), così i rari picchi di pioggia e nubi non dominano.

**Cosa contiene il file:**

| Campo | Contenuto | Uso |
|---|---|---|
| `mode` | `standardization_arcsinh`, unico per tutto il file | la trasformazione sopra |
| `eps` | 1e-5 | sotto la radice, evita la divisione per 0 |
| `mean`, `var` | 21 valori, uno per feature, nell'ordine di `FEATURE_NAMES` | feature in input |
| `target_mean`, `target_var` | 3 valori (NDVI, GNDVI, EVI) | target e previsioni |
| `min_value`, `max_value`, `target_min_value`, `target_max_value` | `null` | non si usano |

**Decisione: la trasformazione completa si applica a tutte le variabili** (scelta di Dario). Il file ha statistiche per tutte e una sola `mode`, quindi la regola è unica e non ci sono eccezioni da ricordare.

| Colonne | Variabili | Statistiche | Trasformazione | Nota |
|---|---|---|---|---|
| 0-7 | meteo E-OBS (wind, humidity, solar_irradiance, rainfall, pressure, temperature) | `mean[j]`, `var[j]` | standardizzazione + arcsinh | NaN restano NaN, poi riempiti con 0 |
| 8-10 | nubi | `mean[j]`, `var[j]` | standardizzazione + arcsinh | qui l'arcsinh serve di più: code lunghissime |
| 11-17 | calendario (day_of_year, sin/cos di Fourier) | `mean[j]`, `var[j]` | standardizzazione + arcsinh | valori già ordinati: l'arcsinh li comprime appena (y tra −1,5 e 1,4) |
| 18-20 | indici passati (solo storia) | `mean[j]`, `var[j]` (statistiche **delle feature**) | standardizzazione + arcsinh | quasi uguali a quelle dei target (NDVI 0,452 contro 0,446) |
| target | NDVI, GNDVI, EVI futuri | `target_mean[k]`, `target_var[k]` | standardizzazione + arcsinh | la previsione si riporta in scala originale con l'inversa |

Si applica allo stesso modo a storia e futuro. Il futuro ha il rumore, che non si toglie. Le colonne aggiunte per i valori mancanti (maschere e giorno clear-sky: 19-26 di `x_hist`, 16-22 di `x_fut` nel formato riempito) valgono 0/1 e **non si trasformano**.

**Conseguenze da sapere:**
- **Riempimento:** la media di train diventa 0 dopo la standardizzazione e arcsinh(0) = 0. Riempire con la media e poi normalizzare equivale quindi a normalizzare e poi riempire con 0.
- **Quantili:** la trasformazione è **monotona crescente**, quindi l'ordine si conserva. Il quantile 0.9 previsto in scala normalizzata, riportato con l'inversa, è ancora il quantile 0.9 in scala originale. Per questo si può allenare con la pinball loss sui target normalizzati e poi invertire. Le metriche si calcolano sempre dopo l'inversa, in scala originale. Verifica sui target (`python -m src.main scaler`): con `np.quantile(..., method="inverted_cdf")` l'inversa dei quantili normalizzati coincide con i quantili veri (differenza 0 su id, 3·10⁻¹⁷ su train).
- **Cosa non si conserva:**
  - **la media:** vale per i quantili (mediana compresa), non per la media. L'inversa della media normalizzata non è la media vera: EVI su id 0,347 contro 0,359. Per questo RMSE e MAE si calcolano sulla **mediana** prevista;
  - **il peso degli indici in training:** un errore in scala normalizzata vale circa errore / deviazione standard del target. La pinball normalizzata pesa quindi di più l'indice con la deviazione standard più piccola: con `target_var` di train GNDVI pesa il 41%, EVI il 31%, NDVI il 28%, cioè GNDVI circa 1,5 volte NDVI;
  - **la loss minimizzata:** pinball e CRPS misurati in scala originale non sono la loss minimizzata in training. Con un modello reale l'ottimo può differire, quindi le scelte si fanno sulle metriche in scala originale della validation, non sulla loss di training.
- **Gli errori non si conservano:** la distanza tra due valori cambia con la trasformazione. Un errore di 0,1 in scala normalizzata non corrisponde a un errore fisso in NDVI, ed è un altro motivo per calcolare le metriche in scala originale.
- **wind = 0** (dato mancante) normalizzato varrebbe −0,75; non conta per il modello, che non riceve `wind`.

**Controllo sui dati** (`python -m src.main scaler`, circa 10 secondi, tutto train: 1.455.984 giorni di storia, 314.097 target per indice):
- le **medie del file coincidono con quelle dei dati** per tutte le 24 variabili. Le differenze maggiori sono su day_of_year (189,2 contro 185,9) e solar_irradiance (194,1 contro 197,9), sotto 0,05 deviazioni standard. **Pressure coincide** (1017,36 contro 1017,41): il valore 1022,8 scritto in precedenza era sbagliato;
- **dove l'arcsinh conta davvero:** pioggia, nubi e wind hanno code lunghe (z fino a 46 per la pioggia, 48 per clouds_shadows, 1-2% dei valori con |z| > 3). Dopo l'arcsinh il massimo scende sotto 4,6 e i valori con |y| > 3 sono al massimo 0,3%;
- **dove conta poco:** temperature, umidità, pressione e calendario hanno già |z| quasi sempre sotto 3. L'arcsinh li comprime un po' in modo uniforme (deviazione standard da 1 a circa 0,8);
- **indici e target** hanno una coda verso il basso (z fino a −12 per GNDVI: acqua, neve, suolo nudo), che l'arcsinh riporta a −3,2.

### Il codice: `Scaler` in `src/data/scaler.py`

Si costruisce una volta dallo `scaler.json` di **train** e ha un metodo per ogni tipo di dato. Ogni metodo sa su quale asse stanno le variabili, quindi non serve ricordarsi quale media va con quale colonna.

```python
from src.data import load_scaler
from src.data.scaler import Scaler

scaler = Scaler.from_json(load_scaler("DATA/DATA"))   # sempre quello di train

x_norm = scaler.features(x)              # (..., 21) storia grezza o (..., 18) futuro grezzo
y_norm = scaler.targets(y)               # (B, 3, 3) = [b, step, indice]
pred = model(batch)                      # (B, 3, 3, 3) = [b, step, indice, quantile], normalizzata
pred_orig = scaler.predictions_inverse(pred)   # in scala originale, per le metriche
y_orig = scaler.targets_inverse(y_norm)        # target in scala originale
```

| Metodo | Forma | Statistiche | Asse dell'indice |
|---|---|---|---|
| `features`, `features_inverse` | (..., 21) o (..., 18) | `mean`, `var` (le prime 18 per il futuro) | ultimo |
| `targets`, `targets_inverse` | (..., 3), al massimo 3 dimensioni, es. `y` (B, 3, 3) | `target_mean`, `target_var` | ultimo |
| `predictions`, `predictions_inverse` | esattamente (B, step, 3, 3), es. `pred` (B, 3, 3, 3) | `target_mean`, `target_var` | **penultimo** (l'ultimo è il quantile) |

- **Per le metriche (Sofia) si usa `predictions_inverse` sulle previsioni e i target grezzi del file** (o `targets_inverse` se si hanno i target normalizzati del batch). **Non** si usa `targets_inverse` sulle previsioni: in `pred` anche l'asse dei quantili è lungo 3, e le statistiche di NDVI, GNDVI, EVI finirebbero sui quantili 0.1, 0.5, 0.9 senza errori visibili. Per questo i metodi controllano le forme e, se sono sbagliate, si fermano con un messaggio che dice quale metodo usare.
- **NumPy e torch:** ogni metodo accetta array NumPy o tensori torch e restituisce lo stesso tipo, con lo stesso dtype e sullo stesso device (anche GPU). Con torch passa anche il gradiente, se un giorno servisse una loss in scala originale.
- **NaN:** restano NaN nelle stesse posizioni, quindi le maschere non cambiano.
- **Le feature si normalizzano sul formato grezzo**, prima di aggiungere le maschere: un array del formato riempito (27 o 23 colonne) viene rifiutato. Poi si riempie con 0. **Non usare `features` / `features_inverse` su una parte delle colonne del formato riempito** (per esempio le prime 19): dopo l'esclusione di wind e day_of_year non sono più le colonne dei file, e lo Scaler userebbe le statistiche sbagliate senza accorgersene. Per leggere un input in scala originale si parte dal campione grezzo. Tutto questo lo fa `window_sample(..., scaler=scaler)`.
- **Nessun ritaglio nell'inversa:** sinh cresce in modo esponenziale, quindi una previsione normalizzata assurda dà un valore assurdo anche in scala originale. È voluto, perché le metriche devono vedere l'errore vero del modello. Un eventuale ritaglio all'intervallo valido degli indici ([−1, 1]) sarebbe una scelta esplicita da fare dopo, non dentro l'inversa.
- Le funzioni base `forward(x, mean, var, eps)` e `inverse(y, mean, var, eps)` restano disponibili per altri usi; le statistiche si allineano all'ultimo asse.

**Controllo** (`python -m src.main scaler --check`, circa 20 secondi): su tutte le finestre dei 4 split verifica, in float32 (come il modello) e in float64, che:
1. inversa(diretta(x)) = x per storia (21 feature), futuro (18) e target (3), con i NaN nelle stesse posizioni;
2. `predictions_inverse` usi l'asse giusto: con previsioni finte (target normalizzati −0,3 / 0 / +0,3 sui 3 quantili) il quantile 0.5 torna uguale al target e i quantili restano in ordine;
3. NumPy e torch diano lo stesso risultato.

Esito al 30 nov 2026: **"controlli ok"**. Errore massimo in deviazioni standard della variabile:

| | storia | futuro | target | quantile 0.5 | torch contro NumPy |
|---|---|---|---|---|---|
| float32 (tolleranza 1e-4) | 1,2e-5 | 1,2e-5 | 2,0e-6 | 2,0e-6 | 7,6e-7 |
| float64 (tolleranza 1e-10) | 2,2e-14 | 2,1e-14 | 3,7e-15 | 3,7e-15 | 2,5e-15 |

In float32 l'errore è solo l'arrotondamento (circa 7 cifre significative): per pressure (circa 1017 hPa, dev. st. 6,8) un arrotondamento vale già circa 1e-5 dev. st. Usare l'asse sbagliato sulle previsioni darebbe invece un errore fino a 0,23 in scala NDVI.

## Scala dei valori

| Fase | Input | Target | Previsione |
|---|---|---|---|
| Formato grezzo (`window_sample`) | grezzi, NaN dove manca | grezzi | – |
| Formato riempito in scala originale (`window_sample(..., fill=...)`) | grezzi, mancanti riempiti con la media di train più maschere | grezzi | – |
| **Modello** (`WindowDataset`) | normalizzati con `scaler.json` di **train**, poi riempiti con 0 più maschere | normalizzati con le statistiche dei target di train | normalizzata |
| **Metriche** | – | scala originale | riportata in scala originale con `Scaler.predictions_inverse` (`src/data/scaler.py`) |

Il modello vede solo dati normalizzati. Le metriche si calcolano sempre dopo l'inversa, in scala originale.

## Formato della previsione

Il modello restituisce un tensore `pred` di forma **(B, 3, 3, 3)**:

```
pred[b, s, k, q]   b = finestra · s = step (0-2) · k = indice (NDVI, GNDVI, EVI) · q = quantile (0.1, 0.5, 0.9)
```

`pred[..., q]` si confronta con `y` e si maschera con `y_mask` (sezione seguente). Il formato del file in cui si salvano le previsioni è in [formato-previsioni.md](formato-previsioni.md) e usa `meta["split"]`, `meta["area"]` e `meta["idx"]` per identificare la finestra.

## Maschera dei target

Loss (Maria) e metriche (Sofia) escludono i target mancanti **nello stesso modo**, con una sola funzione: `masked_mean` di `src/data/targets.py` (si importa da `src.data`).

- **Convenzione:** `y_mask` (B, 3, 3), **True = target mancante**, come tutte le altre maschere. Nei target mancanti `y` è NaN e non si riempie mai.
- **Uso:** si calcola una quantità per target, di forma (B, 3, 3) o (B, 3, 3, Q), e se ne fa la media con `masked_mean(values, y_mask, dim=...)`. Con l'asse dei quantili la stessa maschera vale per ogni quantile.
- **Perché non `values * ~y_mask`:** nei target mancanti `values` è NaN (`y - pred`) e NaN · 0 = NaN. `masked_mean` usa `where`, conta solo i target validi e funziona con torch (gradiente compreso) e con NumPy.
- **Gruppi senza target validi:** di default danno NaN, perché la metrica non è definita. La loss passa `empty=0.0`, così un batch tutto mancante non rende NaN la loss.
- **Errori fermati:** forme diverse da (B, 3, 3) / (B, 3, 3, Q), maschera non bool, torch mescolato con NumPy, NaN in un target segnato come valido.

| Chi | Chiamata | Risultato |
|---|---|---|
| loss | `masked_mean(pinball, y_mask, empty=0.0)` con `pinball` (B, 3, 3, Q) | scalare |
| metrica per indice | `masked_mean(np.abs(y - pred[..., 1]), y_mask, dim=(BATCH_AXIS, STEP_AXIS))` | (3,) NDVI, GNDVI, EVI |
| metrica per indice e step | `masked_mean(..., y_mask, dim=BATCH_AXIS)` | (3, 3) [step, indice] |
| coverage per indice | `masked_mean((y >= pred[..., 0]) & (y <= pred[..., 2]), ...)` convertito in float | (3,) |

Gli assi hanno un nome: `BATCH_AXIS = 0`, `STEP_AXIS = 1`, `INDEX_AXIS = 2`, `QUANTILE_AXIS = 3`.

**Controlli:**

1. casi calcolati a mano, in `tests/test_targets.py` e `tests/test_losses.py` (`python -m src.main test`, senza dati): media totale, per indice, per quantile (con un test di regressione) e gruppi vuoti; torch e NumPy danno lo stesso risultato; con target NaN la pinball loss e il suo gradiente sono finiti, e il gradiente è 0 sui target mancanti; gli errori d'uso si fermano con un messaggio;
2. sui dati veri (`python -m src.main maschera`, circa 6 secondi): in tutti gli split **non manca nessun target** (train 0 su 942.291, id 0 su 30.024, ood-s 0 su 230.184, ood-t 0 su 58.599). Togliendo apposta il 20% dei target di un'area per split, `masked_mean` coincide con la media calcolata a parte sui soli validi.

Anche se oggi non manca nessun target, la maschera va usata lo stesso: il test nascosto dei docenti potrebbe averne.

## Dataset e DataLoader

`WindowDataset` (`src/data/dataset.py`) dà le finestre di uno split nel formato del modello: normalizzate con lo `Scaler` di **train** e riempite con 0 più maschere. `make_loader` lo avvolge in un `DataLoader` che restituisce `Batch`.

```python
from src.data import (VALIDATION, WindowDataset, make_loader, load_scaler,
                      load_validation_labels, masked_mean, CLEAR_SKY_COL)
from src.data.scaler import Scaler

data_dir = "DATA/DATA"
scaler = Scaler.from_json(load_scaler(data_dir))                       # sempre quello di train
labels = load_validation_labels(data_dir, "splits/validation.json")

train_ds = WindowDataset(data_dir, "train", scaler, part="train", labels=labels)
val_ds = WindowDataset(data_dir, "train", scaler, part=VALIDATION, labels=labels)
test_ds = WindowDataset(data_dir, "ood-s", scaler)                     # id, ood-s, ood-t: tutto lo split

for batch in make_loader(train_ds, batch_size=256, shuffle=True, seed=42):
    x = batch.x_hist                       # (B, T_h, 27), normalizzato, nessun NaN
    clear = x[..., CLEAR_SKY_COL]          # 1 nei 3 giorni con gli indici osservati
    # pred = model(batch)                  # (B, 3, 3, 3), scala normalizzata
    # loss = masked_mean(pinball(pred, batch.y), batch.y_mask, empty=0.0)

# metriche: scaler.predictions_inverse(pred) e scaler.targets_inverse(batch.y), in scala originale
```

| Argomento | Valori |
|---|---|
| `split` | `train`, `id`, `ood-s`, `ood-t` |
| `part` (solo train) | `train` per allenare, `validation` (= `val-zone` + `val-cubi`) per scegliere gli iperparametri, `val-zone`, `val-cubi`, oppure `None` (tutto train) |
| `labels` | obbligatorie per train (`load_validation_labels`) |
| `allow_missing_targets` | `False` di default; con `True` (vietato su `train`) accetta file senza target/target_mask/target_timestamps |

- Le aree si caricano in memoria all'avvio (solo gli array che servono); ogni finestra si prepara quando viene chiesta. Un'epoca di train senza modello dura circa 14 s.
- `make_loader(..., seed=...)` rende ripetibile l'ordine del mescolamento. Con `shuffle=False` l'ordine è quello di `dataset.windows` (area, indice, parte), utile per salvare le previsioni.
- Su Windows `num_workers > 0` è più lento (ood-s: 8,3 s con 2 worker contro 4,7 s con 0), quindi `config.yaml` tiene `num_workers: 0`.

**Controllo** (`python -m src.main dataloader`, circa 30 secondi): per ogni split, e per train nelle parti train e validation, scorre **tutti** i batch e controlla:

1. forme dell'interfaccia (`check_batch`), formato riempito, nessun NaN in input;
2. train e validation insieme danno tutto train, senza finestre in comune;
3. sul primo batch, le feature coincidono con le colonne del modello dei file normalizzati (quindi senza wind e day_of_year), le maschere con quelle dei file e i target, con l'inversa dello `Scaler`, con i target dei file;
4. gli errori d'uso si fermano con un messaggio: train senza `labels`, `part` fuori da train, parte o split sconosciuti, `fill` e `scaler` insieme.

Esito al 1° dic 2026: "controlli ok" su tutti gli split. Le righe di train sono rifatte il 9 dic 2026 sul train filtrato e sulla nuova validation.

| Split | Finestre | Batch da 256 | Meteo E-OBS mancante (almeno una variabile) nei giorni di storia |
|---|---|---|---|
| train / train | 43.954 | 172 | 7,1% |
| train / validation | 11.344 | 45 | 17,4% |
| id | 3.336 | 14 | 31,2% |
| ood-s | 25.576 | 100 | 8,4% |
| ood-t | 6.511 | 26 | 22,7% |

Per costruire batch in scala originale (analisi, baseline) resta `window_sample(arrays, meta, i, split, fill=fill_values_from_scaler(...))` con `collate_windows`, come nel comando `interfaccia --fill`.

### Chiavi obbligatorie e opzionali nei file `.npz`

Per prevedere anche su un eventuale split nascosto privo di target, le chiavi lette dai file `.npz` sono divise in due gruppi (`REQUIRED_SAMPLE_KEYS` e `OPTIONAL_SAMPLE_KEYS` in `src/data/batch.py`):

| Gruppo | Chiavi | Se mancano |
|---|---|---|
| Obbligatorie (`REQUIRED_SAMPLE_KEYS`) | `history`, `history_mask`, `future`, `future_mask`, `future_target_positions`, `future_timestamps` | `ValueError` (senza `future_target_positions` e `future_timestamps` non si sanno giorni e date da prevedere) |
| Opzionali (`OPTIONAL_SAMPLE_KEYS`) | `target`, `target_mask`, `target_timestamps` | Con `allow_missing_targets=False` (default) `target`/`target_mask` mancanti sollevano `ValueError`; con `allow_missing_targets=True` (vietato su `train`) `y` diventa tutto `NaN` `(3, 3)` e `y_mask` tutto `True`. `target_timestamps` è sempre opzionale: se manca, `meta["target_dates"]` si ricava da `future_timestamps[i][future_target_positions[i]]`. |

Le altre chiavi dei `.npz` (`history_timestamps`, `future_noise`, `climate`) non sono lette da `window_sample`: `WindowDataset` tiene in memoria solo `REQUIRED_SAMPLE_KEYS` e quelle presenti di `OPTIONAL_SAMPLE_KEYS`.

Controllo (`python -m src.main dataloader --senza-target`, su copia temporanea di `id` senza `OPTIONAL_SAMPLE_KEYS`): verifica `WindowDataset(..., allow_missing_targets=True)`, `make_loader`, `check_batch`, `y_mask` tutto `True`, `target_dates` coincidenti con le vere e gli errori espliciti senza flag o su `train`.

## Ultimo valore osservato e giorni ai target

Due funzioni in `src/data/history.py`, esportate da `src.data`. Sono l'**unica implementazione**: modello, metriche e baseline le usano invece di riscriverle. Accettano un campione (`window_sample`) o un `Batch`, grezzo o riempito, con array NumPy o tensori torch.

| Funzione | Restituisce | Per chi |
|---|---|---|
| `last_observed_targets(data, scaler)` | (3,) o (B, 3): ultimo NDVI, GNDVI, EVI osservato nella storia, nella **scala dei target normalizzati** | modello: residuo sulla persistenza |
| `days_to_targets(data)` | (3,) o (B, 3) int64: giorni dall'ultimo passaggio clear-sky osservato a ciascun target | modello (feature dell'orizzonte), metriche per orizzonte |

Restano anche `clear_sky_rows(x_hist)` e `last_clear_sky(x_hist)` per i campioni grezzi in scala originale (baseline).

### Perché serve `last_observed_targets`

L'analisi esplorativa (`docs/analisi-dataset.md`, sezione 4) consiglia di far prevedere al modello la **variazione** rispetto all'ultimo valore osservato. Ma nel formato normalizzato lo stesso NDVI diventa due numeri diversi:
- gli indici della storia sono normalizzati con le statistiche delle **feature** (`mean[18:21]`: NDVI 0,4524, varianza 0,03227);
- i target con quelle dei **target** (`target_mean`: NDVI 0,4459, varianza 0,03156).

Non è un errore dei docenti: le statistiche delle feature sono calcolate sui passaggi della storia, quelle dei target sui passaggi futuri, in date diverse. Non si cambiano i dati, perché normalizzare gli indici della storia con le statistiche dei target andrebbe contro il README dei docenti e romperebbe lo Scaler. La funzione fa invece la conversione:
1. trova l'ultimo giorno clear-sky (colonna `CLEAR_SKY_COL` nel formato riempito, indici non NaN in quello grezzo);
2. prende i 3 indici di quel giorno (`HIST_INPUT_INDICES` nel formato riempito, `INDICES` in quello grezzo);
3. se il batch è normalizzato, li riporta in scala originale con le statistiche delle feature (`Scaler.history_indices_inverse`);
4. li normalizza con le statistiche dei target (`Scaler.targets`).

```python
last = last_observed_targets(batch, scaler)          # (B, 3), stessa scala di batch.y
pred = last[:, None, :, None] + delta                # delta (B, 3, 3, Q) previsto dal modello
```

**Quanto pesa** (`python -m src.main storia`, id, 3.336 finestre, scala originale, tutti gli step; bias = previsione − target):

| Persistenza costruita con | MAE NDVI / GNDVI / EVI | Bias NDVI / GNDVI / EVI |
|---|---|---|
| `last_observed_targets` | 0,0742 / 0,0612 / 0,0723 | −0,0005 / −0,0012 / −0,0020 |
| ultimo valore dei file (persistenza vera) | 0,0742 / 0,0612 / 0,0723 | −0,0005 / −0,0012 / −0,0020 |
| residuo "ingenuo": indice della storia normalizzato usato come target normalizzato | 0,0739 / 0,0612 / 0,0716 | −0,0073 / −0,0057 / −0,0105 |

Il residuo ingenuo cambia poco il MAE ma introduce un **bias sistematico** 4-15 volte più grande. Con l'arcsinh lo scarto non è costante lungo i valori: in scala originale, per valori tra −0,2 e 1, va da −0,013 a +0,001 per NDVI e da −0,028 a +0,009 per EVI, quindi cambia segno; per GNDVI è quasi costante (circa −0,004). Un bias appreso dal modello non basterebbe a correggerlo.

**Un formato riempito in scala originale** (`window_sample(..., fill=...)`) è rifiutato con un errore: ha la stessa forma di quello normalizzato e non si saprebbe in che scala sono i valori. Per questo il `Batch` ha il campo `normalized`.

### `days_to_targets`

`x_fut[0]` è il giorno dopo la fine della storia, quindi: giorni = (giorni di storia dopo l'ultimo passaggio) + `target_pos` + 1. Nel `Batch` il padding non conta, perché non è mai un giorno clear-sky. `window_features` (quantile regression, `src/models/baselines.py`) usa questa funzione invece del calcolo che aveva al suo interno.

Su id i giorni sono tutti multipli di 5 (la cadenza di Sentinel-2), con mediana [min, max]: step 1 **5** [5, 50], step 2 **15** [10, 65], step 3 **20** [15, 105]. L'errore cresce con i giorni, e nei test le finestre sono più lunghe che in validation: per questo i giorni servono al modello come feature e alle metriche per orizzonte.

**Controllo** (`python -m src.main storia --split id`, circa 12 secondi). Esito al 1° dic 2026: "ok" su tutto. Verifica che:
1. per ogni finestra, i giorni coincidano con la differenza tra la data del target e quella dell'ultimo passaggio (`history_timestamps`);
2. la versione per `Batch` (normalizzato e grezzo, con padding) coincida con quella per campione;
3. `last_observed_targets` riportato in scala originale coincida con l'ultimo indice dei file entro 1e-5, nei due formati;
4. la persistenza costruita così abbia lo stesso MAE di quella vera;
5. gli errori d'uso si fermino: formato riempito in scala originale (campione e `Batch`), campioni normalizzati e non nello stesso batch, `x_hist` con colonne sbagliate.

## Documenti collegati

- [formato-previsioni.md](formato-previsioni.md): formato del file delle previsioni.
