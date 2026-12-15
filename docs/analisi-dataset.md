# Analisi esplorativa del dataset

Codice in `src/exploration/eda.py` · per rifare tabelle e grafici: `python -m src.main eda` (circa 1 minuto, grafici in `docs/figure/eda/`)

Tutto in scala originale. **train = train filtrato alle 31 aree dei docenti (crop ≥ 60%), validation compresa.** Aggiornamento del 14/12/2026: rilanciati `eda` e `nan` sul train filtrato; sono aggiornati i numeri principali (R² della persistenza, correlazioni tra indici e con l'ultimo valore, NaN, vento). Le altre tabelle di dettaglio e le figure in `docs/figure/eda/` sono ancora quelle del train completo di 84 aree: si rifanno con lo stesso comando. Gli altri split servono solo per confrontare le distribuzioni, non per scegliere. Per i valori mancanti vedi la sezione "Valori mancanti" più sotto.

## Conclusioni in breve

1. **La persistenza è forte ma cala con l'orizzonte.** Prevedere l'ultimo NDVI osservato spiega il 73% della varianza allo step 1 e il 56% allo step 3 su train, molto meno su ood-s (24% allo step 3). È la baseline da battere, e conviene far prevedere al modello **la variazione rispetto all'ultimo valore**, perché è più piccola del livello.
2. **La tendenza passata non continua: tende a invertirsi.** La variazione futura è correlata *negativamente* con quella osservata nella storia (da −0,12 a −0,37): dopo una salita l'indice tende a scendere, e viceversa (ritorno verso la media).
3. **Il meteo futuro conta per la variazione, poco per il livello.** Più pioggia e umidità nel futuro → l'NDVI sale; più caldo e sole → scende. Le correlazioni sono deboli (|ρ| ≈ 0,2-0,25), ma sono l'informazione che la persistenza non ha.
4. **I 3 indici sono molto correlati** (NDVI-GNDVI 0,95; NDVI-EVI 0,88): conviene un unico modello con 9 uscite.
5. **Stagionalità forte e diversa per clima**: per esempio Csa (mediterraneo) ha il massimo in inverno-primavera, Dfb e Cfb in primavera-estate. Il giorno dell'anno (sin/cos) serve.
6. **`wind` in train vale 0 nel 53% dei giorni**, contro il 4-12% negli altri split: quasi certamente è un **dato mancante scritto come 0**, per minicubi interi e soprattutto in clima mediterraneo. Per questo `wind` non entra nell'input del modello (sezione 8).
7. **Pochi target anomali** (NDVI < 0,05: 0,6% in train, 2,2% in ood-s), probabilmente neve, acqua o nuvole rimaste. Non vanno tolti (i NaN restano NaN, i valori veri restano), ma pesano sull'errore.
8. **L'imputazione del meteo con le altre feature funziona solo per le temperature** (R² 0,93-0,98), che però mancano quasi sempre tutte insieme. Per le altre feature il R² va da 0,17 a 0,53.

## 1. Lunghezze e cadenza

![Lunghezze](figure/eda/01_lunghezze.png)
![Cadenza](figure/eda/02_cadenza.png)

| Split | Giorni di storia | Giorni di futuro | Tra passaggi | Ultimo osservato → target 1 | → target 3 |
|---|---|---|---|---|---|
| train | 11 [11, 66] | 20 [15, 70] | 5 [5, 50] | 5 [5, 40] | 20 [15, 70] |
| id | 16 [11, 71] | 20 [15, 105] | 5 [5, 60] | 5 [5, 50] | 20 [15, 105] |
| ood-s | 16 [11, 126] | 20 [15, 115] | 5 [5, 100] | 5 [5, 95] | 20 [15, 115] |
| ood-t | 11 [11, 71] | 20 [15, 90] | 5 [5, 65] | 5 [5, 80] | 20 [15, 90] |

Mediana [min, max] in giorni. I passaggi clear-sky sono distanziati di **multipli di 5 giorni**, cioè la rivisitazione di Sentinel-2. Di solito sono 5 giorni, ma con le nuvole si arriva a 50-100. Il target 3 cade di solito 20 giorni dopo l'ultimo passaggio osservato. Negli split di valutazione le finestre sono un po' più lunghe (più giorni nuvolosi).

## 2. Distribuzione dei target

![Distribuzione dei target](figure/eda/03_dist_indici.png)

| Split | NDVI | GNDVI | EVI |
|---|---|---|---|
| train | 0,446 ± 0,178 | 0,496 ± 0,120 | 0,322 ± 0,156 |
| id | 0,474 ± 0,171 | 0,505 ± 0,122 | 0,359 ± 0,163 |
| ood-s | 0,489 ± 0,197 | 0,506 ± 0,147 | 0,380 ± 0,200 |
| ood-t | 0,466 ± 0,176 | 0,500 ± 0,129 | 0,361 ± 0,170 |

Gli split di valutazione hanno indici un po' più alti di train, soprattutto ood-s e l'EVI. Questo dipende in parte dai mesi coperti (sezione 5): train ha più finestre in inverno, quando la vegetazione è più bassa.

**Target anomali** (% dei target, tutti gli step):

| Split | NDVI < 0,05 | NDVI < 0 | EVI < 0 | "Crollo" (target NDVI < 0,05 con ultimo osservato > 0,3) |
|---|---|---|---|---|
| train | 0,6 | 0,5 | 0,3 | 0,4 |
| id | 1,0 | 0,7 | 0,6 | 0,7 |
| ood-s | 2,2 | 1,6 | 1,4 | 1,2 |
| ood-t | 1,0 | 0,7 | 0,6 | 0,5 |

Nel grafico della persistenza (sezione 4) si vedono come una banda orizzontale vicino a 0. Sono pochi, ma in ood-s sono il triplo che in train.

## 3. Correlazioni

![Relazioni tra i 3 indici](figure/eda/05_corr_indici.png)

I 3 indici sono molto correlati: NDVI-GNDVI **0,95**, NDVI-EVI **0,88**, GNDVI-EVI **0,79** (train, step 1). L'EVI ha una coda di valori negativi fino a −1 quando NDVI ≈ 0 (il denominatore della formula diventa piccolo).

![Correlazioni di Spearman](figure/eda/06_correlazioni.png)

**Livello del target** (media dei 3 step): domina l'ultimo valore osservato (ρ 0,84-0,90). Seguono, molto più deboli, umidità (+0,4), pioggia (+0,3), temperature (−0,2/−0,3) e giorno dell'anno (+0,3). Il meteo qui fa soprattutto da indicatore del luogo e della stagione.

**Variazione** (livello − ultimo osservato), cioè ciò che la persistenza non sa:
- ultimo valore osservato **−0,26/−0,34**: dove l'indice è alto tende a scendere, dove è basso a salire (ritorno verso la media);
- meteo futuro: solar_irradiance −0,25, t_max −0,22/−0,25, umidità +0,21, pioggia +0,18;
- giorno dell'anno (cos) +0,25: la stagione decide se si è in crescita o in calo.

![Meteo futuro e variazione](figure/eda/12_meteo_variazione.png)

L'effetto del meteo futuro è chiaro in mediana ma piccolo rispetto alla dispersione (fascia 25-75%): pioggia forte → NDVI +0,02; caldo (20 °C) → −0,02.

## 4. Persistenza

![Persistenza](figure/eda/07_persistenza.png)
![Errore della persistenza](figure/eda/08_errore_persistenza.png)

**R² della persistenza** (1 − MSE / varianza del target):

| Split | NDVI 1 / 2 / 3 | GNDVI 1 / 2 / 3 | EVI 1 / 2 / 3 |
|---|---|---|---|
| train | 0,73 / 0,66 / 0,56 | 0,46 / 0,40 / 0,32 | 0,70 / 0,63 / 0,51 |
| id | 0,62 / 0,52 / 0,38 | 0,33 / 0,23 / 0,10 | 0,55 / 0,42 / 0,27 |
| ood-s | 0,56 / 0,41 / 0,24 | 0,29 / 0,12 / −0,05 | 0,53 / 0,35 / 0,14 |
| ood-t | 0,62 / 0,52 / 0,35 | 0,33 / 0,24 / 0,09 | 0,57 / 0,46 / 0,28 |

**MAE della persistenza, NDVI** (step 1 / 2 / 3): train 0,048 / 0,061 / 0,074; id 0,060 / 0,074 / 0,088; ood-s 0,077 / 0,096 / 0,113; ood-t 0,062 / 0,076 / 0,093.

- L'errore cresce **in modo quasi lineare con i giorni** dall'ultimo passaggio osservato: circa +0,02 di errore ogni 10 giorni. Il numero di giorni al target (`target_pos`) è un'informazione utile per il modello.
- Il GNDVI è il più difficile da prevedere con la persistenza: varia meno, quindi l'errore pesa di più rispetto alla varianza.
- **Rapporto std(variazione) / std(target)**: 0,49-0,79 in train, quindi la variazione è più piccola del livello. Far prevedere `target − ultimo` (con l'ultimo valore aggiunto alla fine) mette il modello già al livello della persistenza e gli lascia da imparare solo la correzione.

![Variazione](figure/eda/09_variazione.png)

La variazione è centrata in 0, simmetrica e con code lunghe, simile in tutti gli split ma più larga allo step 3.

**La tendenza della storia non continua.** Correlazione tra la variazione nella storia (ultimo − primo passaggio) e quella futura (step 3 − ultimo): train −0,12 (NDVI), −0,30 (GNDVI), −0,12 (EVI); negativa in tutti gli split. Estendere la tendenza in avanti farebbe peggio della persistenza.

## 5. Stagionalità

![Stagionalità](figure/eda/10_stagionalita.png)
![Finestre per mese](figure/eda/11_finestre_per_mese.png)

- **Per clima l'andamento è molto diverso:**
  - Csa (mediterraneo caldo, 36.875 finestre): massimo da gennaio a marzo (0,55), minimo d'estate (0,30);
  - BSk (semiarido): massimo in aprile (0,46), poi basso tutta l'estate (0,26);
  - Dfb e Cfb (continentale, oceanico): massimo tra maggio e giugno (0,60-0,67).
- **ood-s ha una stagionalità più marcata** (0,30 in gennaio, 0,62 in giugno): le regioni nuove sono più continentali (clima `unknown`, ma l'andamento somiglia a Dfb).
- **Copertura dei mesi:** train ha il 5% delle finestre in ogni mese invernale, gli split di valutazione quasi niente tra novembre e gennaio (0-2,5%). Gli errori invernali di train pesano poco sulla valutazione.

## 6. Meteo per split

![Meteo per split](figure/eda/04_dist_meteo.png)

Distribuzioni simili tra gli split per temperatura, pressione e radiazione. Differenze:
- **wind**: mediana 0 in train (sezione 8);
- **pioggia e nubi**: un po' più alte negli split di valutazione, soprattutto in ood-s (più finestre nuvolose, coerente con le finestre più lunghe).

## 7. Relazioni tra feature meteo (per l'imputazione)

![Imputazione](figure/eda/13_imputazione.png)

**R²** di ogni feature ricostruita con una regressione lineare dalle altre feature meteo e nubi dello stesso giorno (train, wind escluso dai predittori): t_avg **0,98**, t_max **0,96**, t_min **0,93**, solar_irradiance 0,53, humidity 0,48, rainfall 0,17, pressure 0,17.

Ma quando manca una feature, spesso mancano anche quelle che servirebbero per ricostruirla (matrice a destra: % dei giorni senza la feature della riga in cui manca anche quella della colonna):
- se manca **t_avg mancano sempre tutte** le altre;
- **t_min, t_max e rainfall mancano sempre insieme**;
- se manca **solar_irradiance**, nel 98% dei giorni mancano anche humidity e pressure.

L'imputazione con regressione aiuterebbe quindi solo in pochi casi. Le temperature si ricostruiscono bene ma mancano tutte insieme; solar e humidity si ricostruiscono a metà. Si conferma la scelta: media di train più maschere come feature. L'imputazione con regressione resta un possibile esperimento.

## 8. Vento esattamente 0

![Vento zero](figure/eda/14_vento_zero.png)

| Split | % giorni con wind = 0 | % finestre con wind = 0 in tutti i giorni |
|---|---|---|
| train | 52,7 | 52,6 |
| id | 7,8 | 7,6 |
| ood-s | 3,8 | 3,5 |
| ood-t | 12,3 | 12,1 |

Un vento medio giornaliero di esattamente 0, per tutti i giorni di una finestra, non è realistico. In train la quota cambia molto nel tempo (dal 29% a metà 2018 all'86% a inizio 2020). ood-s copre gli stessi anni con il 3-7%, e il vento medio quando è positivo è simile ovunque (2,5-2,8). È quasi certamente un **dato mancante scritto come 0**, non segnato come NaN e quindi non presente nella maschera.

**Lo zero riguarda minicubi interi.** Il vento nei file è arrotondato all'intero (m/s): il valore positivo più piccolo è 1 in tutti gli split. Uno 0 isolato può quindi essere una vera giornata di calma (sotto 0,5 m/s). I minicubi si dividono per quota dei loro giorni di storia (distinti) con vento 0:

| Split | Minicubi | Mai 0 | Zeri isolati (< 10%) | Periodo a 0 (≥ 10%) | Tutto a 0 |
|---|---|---|---|---|---|
| train | 22.197 | 10.306 | 429 | 10 | 11.452 |
| id | 220 | 186 | 20 | 0 | 14 |
| ood-s | 760 | 653 | 72 | 8 | 27 |
| ood-t | 220 | 163 | 27 | 16 | 14 |

In train quasi tutti i minicubi hanno il vento o sempre a 0 o mai (o solo per qualche giorno di calma): il vento mancante non si recupera dalle altre finestre dello stesso campo.

**La maschera del vento indicherebbe la regione.** % di finestre con vento 0 in tutta la storia, per clima di Köppen (ood-s non ha il clima nei metadati, "unknown"):

| Clima | Finestre train | train | id | ood-t |
|---|---|---|---|---|
| Csa (mediterraneo) | 36.875 | 75 | 23 | 34 |
| BSk | 23.030 | 56 | 0 | 5 |
| Dfb | 18.425 | 45 | 0 | 1 |
| Cfb | 17.696 | 9 | 2 | 3 |
| Csb | 3.592 | 50 | 27 | 27 |
| Cfa | 2.004 | 95 | 0 | 0 |
| Dfc | 1.926 | 0 | 0 | 0 |
| Dfa | 593 | 100 | 0 | 0 |

Un modello con la maschera del vento imparerebbe soprattutto "sei in una zona mediterranea", con una quota di mancanti diversissima tra train (53%) e test (4-12%).

**Il vento è poco informativo.** Correlazione di Spearman tra il meteo medio del futuro e la variazione dell'NDVI (step 3 − ultimo osservato), sulle 49.040 finestre di train con vento sempre positivo: wind −0,03, humidity +0,24, solar_irr −0,30, rainfall +0,20, pressure +0,08, t_avg −0,27, t_min −0,24, t_max −0,29.

**Decisione: `wind` non entra nell'input del modello** (`EXCLUDED_INPUTS` in `src/data/columns.py`). Resta nel formato grezzo e nello Scaler. Oltre ai motivi sopra, nel futuro lo 0 non si riconosce: `future` ha già il rumore dei docenti, quindi un vento mancante vale un numero vicino a 0 ma mai 0 esatto. Un'ablation con e senza vento controllerà che non si perda nulla, perché la correlazione monotona non esclude effetti non lineari.

Tabelle rifatte con `python -m src.main eda` (sezione 8 dell'output).

## Cosa ne segue per il modello

| Cosa | Dove si decide |
|---|---|
| Prevedere la variazione rispetto all'ultimo valore osservato (residuo sulla persistenza) | fatto (modello) |
| Dare al modello i giorni al target (`target_pos`) e il giorno dell'anno (sin/cos di Fourier) | fatto (modello) |
| Un solo modello con 9 uscite (indici molto correlati) | fatto (modello) |
| `wind` e `day_of_year` fuori dall'input del modello | fatto |
| Riempimento con la media di train più maschere; l'imputazione con regressione solo come esperimento | fatto (media più maschere) |
| Persistenza come baseline principale (R² 0,56-0,73 in train sull'NDVI) | fatto |
| Metriche anche per step e per mese, oltre che per split | fatto (analisi degli errori) |

## Controlli sui dati scaricati

Controlli fatti sul download completo (84 aree di train), prima del filtro alle 31 aree. Le tabelle descrivono quindi il download completo; il train usato per allenare è filtrato alle 31 aree della lista dei docenti (55.298 finestre). Per rifare il conteggio: `python -m src.main info`.

### Conteggi delle finestre

| Split | Nel nostro download | Nelle slide | Differenza |
|---|---|---|---|
| train | 104.699 | 55.338 | +49.361 (quasi il doppio) |
| id | 3.336 | 3.336 | uguale |
| ood-s | 25.576 | 25.619 | −43 (0,17%) |
| ood-t | 6.511 | 6.512 | −1 |

- **train ha quasi il doppio delle finestre.** Non è un errore di lettura: tutti gli split hanno passo 4 con 3 osservazioni passate e 3 future, come dicono le slide; in train non ci sono finestre doppie e nessun target è NaN. Una possibilità è che le slide si riferiscano a una versione diversa del dataset.
- **In ood-s e ood-t mancano poche finestre.** L'effetto sulle metriche è trascurabile; la valutazione finale dei docenti è comunque sul test nascosto.
- Il README mostra entrambe le colonne: i conteggi del download, che usiamo, e quelli delle slide.

### Anni

| Split | Anni (inizio della storia della finestra) |
|---|---|
| train | 2017: 10.431 · 2018: 51.507 · 2019: 41.294 · **2020: 1.467** |
| id | 2020: 3.336 |
| ood-s | 2017: 5.424 · 2018: 10.358 · 2019: 9.794 |
| ood-t | 2021: 3.079 · 2022: 3.432 |

- **train contiene 1.467 finestre del 2020** (da gennaio a maggio 2020), mentre le slide dicono 2017-2019. Contando invece la fine della storia sono 1.734 (`python -m src.main divario`, sezione 3).
- Attenzione: id è "vicino alle location di train, 2020". Queste finestre non condividono minicubi con id, ma sono dello stesso periodo e di zone vicine, quindi potrebbero rendere un po' ottimistici i risultati su id. Per ora le teniamo.

### Minicubi e sovrapposizioni tra split

| Split | Aree (file .npz) | Minicubi |
|---|---|---|
| train | 84 | 22.197 |
| id | 80 | 220 |
| ood-s | 50 | 760 |
| ood-t | 80 | 220 |

- **Nessun minicubo in comune tra train e id, ood-s o ood-t**: nessuna fuga di dati tra train e valutazione.
- id e ood-t usano gli stessi 220 minicubi, come previsto (ood-t = stesse location di id, anni 2021-2022).

### Finestre quasi doppie negli split di valutazione

Finestre con stesso minicubo e stesse date (inizio della storia e fine del futuro):

| Split | Quasi doppie | Di cui con storia e target identici |
|---|---|---|
| train | 0 | 0 |
| id | 357 | 14 |
| ood-s | 2.618 | 99 |
| ood-t | 645 | 22 |

Nessuna finestra è identica a un'altra: il futuro (meteo con rumore) differisce sempre. Negli altri casi i target differiscono solo alla settima cifra decimale (es. 0.3740773 contro 0.37407738). Per ora le lasciamo: le metriche si calcolano sugli split così come li forniscono i docenti.

### Valori mancanti

Per rifare l'analisi: `python -m src.main nan` (con `--plot docs/figure/nan.png` rifà anche la heatmap, con `--parti` aggiunge le parti della validation dentro train). **train = tutto lo split dei docenti, validation compresa** (val-zone e val-cubi).

![Finestre con almeno un NaN nel meteo](figure/nan.png)

**Dove sono i NaN.** Solo in 7 feature meteo: humidity, solar_irradiance, rainfall, pressure e le tre temperature. **wind, nubi e calendario non hanno mai NaN.** Gli indici della storia sono NaN per costruzione fuori dai 3 passaggi clear-sky (78-84% dei giorni), e ogni finestra ha **sempre esattamente 3 giorni** con i 3 indici validi. Nessun target manca. La maschera dei file coincide sempre con `isnan`.

**% di finestre con almeno un NaN nella feature** (storia o futuro):

| Split | Finestre | humid | solar | rain | press | t_avg | t_min | t_max | almeno una |
|---|---|---|---|---|---|---|---|---|---|
| train | 104.699 | 8,1 | 4,8 | 4,2 | 10,5 | 1,8 | 4,1 | 4,1 | **12,1** |
| id | 3.336 | 22,8 | 39,0 | 9,9 | 17,4 | 4,2 | 7,3 | 9,9 | **48,2** |
| ood-s | 25.576 | 13,1 | 3,2 | 4,0 | 5,2 | 0,9 | 4,4 | 4,0 | **16,6** |
| ood-t | 6.511 | 24,0 | 25,9 | 11,5 | 14,8 | 6,7 | 9,1 | 10,4 | **35,4** |

La % di **giorni** con NaN è simile, un po' più bassa (es. train: pressure 10,2%, humidity 7,3%), ed è quasi uguale tra storia e futuro: il rumore del futuro non tocca i NaN.

**Forma dei buchi.** Quando una feature manca, di solito **manca per tutta la finestra**: succede nel 96% dei casi in train, nel 71-79% in id, ood-s e ood-t. Sembra dipendere dalla zona (dato E-OBS assente in quella cella), non da giorni isolati. I buchi parziali sono pochi (2.947 in train) e corti: in ood-s l'83% dura 1 giorno, in train il 40%; il più lungo dura 54 giorni.

**Feature mancanti insieme.** In train le combinazioni più frequenti sono humidity + pressure (28% delle finestre con NaN), solo pressure (22%) e tutte e 7 (15%). In id domina solar_irradiance da sola (42%), in ood-s humidity da sola (49%), in ood-t solar (25%) e humidity (19%). I NaN sono concentrati in alcune aree: in train 34SEJ, 34SFF e 33SXD hanno da sole 4.764 delle 12.710 finestre con NaN.

**Cosa ne segue:**
- **id e ood-t hanno molti più NaN di train** (48% e 35% delle finestre contro il 10%), soprattutto solar_irradiance (39% e 26% contro il 4%). A test il modello vedrà spesso feature mancanti che in train sono rare: il modo di riempirle conta, e conviene dare al modello le maschere come feature.
- **Dentro train, val-zone ha più NaN del resto**: il 36,8% delle finestre, contro il 9,7% della parte su cui si allena e il 9,5% di val-cubi (`--parti`). Somiglia di più a id e ood-t, ed è un bene: la scelta degli iperparametri su val-zone tiene conto anche di questo.
- **Riempire con l'interpolazione nel tempo serve a poco:** quasi sempre la feature manca per tutta la finestra, quindi non ci sono giorni vicini da cui interpolare. Servirà un valore di riempimento (per esempio la media di train, cioè 0 dopo la normalizzazione) più la maschera. Decisione presa così.
- I target non hanno NaN, ma la maschera dei target va usata lo stesso, per sicurezza e per il test nascosto.

### Altre cose utili

- **La cartella `val_chopped_...` è lo split id.** Nel codice si chiama `id` (vedi `SPLIT_DIRS` in `src/data/files.py`).
- **Ogni split ha il suo `scaler.json`, e sono diversi tra loro.** Va usato **solo quello di train** per tutti gli split (README dei dati). Le medie di quello di train coincidono con i dati di train per tutte le variabili, pressure compresa (`python -m src.main scaler`): l'idea iniziale che pressure non coincidesse era un errore di calcolo.
- **`target_mask`: True indica un target mancante.** Nel download attuale è sempre False, quindi tutti i target sono presenti. Le maschere su storia e futuro (`history_mask`, `future_mask`) coincidono con i NaN: vedi "Valori mancanti" qui sopra.
- **Storia e futuro hanno lunghezza variabile in giorni.** In un'area di train la storia va da 11 a 46 giorni e il futuro da 15 a oltre 60, con 21 feature al giorno. Nel file `.npz` sono salvati come array di oggetti, quindi serve `allow_pickle=True`.
- **`climate` contiene la classe di Köppen di ogni finestra.** Può servire per la variante con feature extra.
- **`wind` uguale a 0:** in train `wind` vale esattamente 0 nel 52,7% dei giorni (11.452 minicubi su 22.197 sempre a 0), contro il 3,8-12,3% negli altri split. Deciso di escluderlo dall'input (`EXCLUDED_INPUTS`): nel futuro il rumore è già sommato (lo 0 non si riconosce), la maschera indicherebbe soprattutto il clima mediterraneo (Csa: 75% delle finestre di train a 0) e ha Spearman −0,03 con la variazione dell'NDVI (dettagli nella sezione 8 qui sopra).
