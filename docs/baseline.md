# Baseline

I riferimenti che il modello deve battere. Codice in `src/models/baselines.py`, controlli in `src/checks/baselines.py`.

```bash
python -m src.main baseline persistence          # circa 1 minuto
python -m src.main baseline climatology          # globale, circa 35 secondi
python -m src.main baseline climatology-koppen   # per classe di Köppen, circa 35 secondi
python -m src.main baseline quantreg             # circa 2 minuti
python -m src.main tabella                       # results/baseline.md e .csv, circa 1 minuto
```

**Tabella ufficiale:** [results/baseline.md](../results/baseline.md), con le 9 metriche di `metrics.py` dei docenti per indice e per insieme ([metriche.md](metriche.md)). I "numeri di controllo" qui sotto sono quelli che stampa ogni comando `baseline`: MAE della mediana per step e coverage, utili per controllare un rilancio.

**Versione dei numeri:** train filtrato alle 31 aree dei docenti e validation rigenerata, metriche dei docenti. I numeri precedenti, sul train completo e con la vecchia validation (20.040 finestre), non valgono più.

Ogni baseline si stima **solo sulla parte train** di train (`splits/validation.json`) e produce previsioni in **scala originale** per quattro insiemi di valutazione:

| Insieme | Contenuto |
|---|---|
| `validation` | val-zone + val-cubi (la parte è salvata per ogni finestra) |
| `id`, `ood-s`, `ood-t` | tutto lo split |

## Formato delle previsioni

Un file per insieme: `predictions/<baseline>/<insieme>.npz` (cartella non versionata), nel formato definitivo concordato in [formato-previsioni.md](formato-previsioni.md) (implementato e controllato da `src/evaluation/predictions.py`).

## Aggiungere una baseline

Una classe in `src/models/baselines.py` con `fit(samples)` (lista dei campioni grezzi della parte train) e `predict(sample)` → (3, 3, Q), più una riga in `BASELINES`. Lettura dei dati, salvataggio e controlli sono già comuni.

## Persistenza

**Regola:**

- **Mediana:** l'ultimo valore clear-sky osservato nella storia, uguale per i 3 step. È la persistenza "pura".
- **Quantili 0.1 e 0.9:** l'ultimo valore più il quantile 0.1 o 0.9 dei residui (target − ultimo valore), stimati sulla parte train separatamente per step e indice.

I parametri sono 18 numeri (3 step × 3 indici × 2 quantili). Una persistenza con i tre quantili tutti uguali avrebbe coverage 0% e sarebbe un avversario troppo facile per CRPS e coverage.

**Offset stimati** (quantili 0.1 / 0.9 dei residui sulla parte train):

| Indice | step 1 | step 2 | step 3 |
|---|---|---|---|
| NDVI | −0,073 / +0,065 | −0,102 / +0,083 | −0,131 / +0,100 |
| GNDVI | −0,063 / +0,059 | −0,077 / +0,067 | −0,095 / +0,076 |
| EVI | −0,069 / +0,058 | −0,094 / +0,073 | −0,119 / +0,090 |

**Numeri di controllo** (MAE della mediana per step 1 / 2 / 3, coverage dell'intervallo 0.1-0.9):

| Insieme | NDVI MAE | GNDVI MAE | EVI MAE | Coverage NDVI / GNDVI / EVI |
|---|---|---|---|---|
| validation | 0,050 / 0,064 / 0,078 | 0,045 / 0,052 / 0,060 | 0,047 / 0,059 / 0,071 | 79,2% / 79,6% / 79,0% |
| └ val-zone | 0,051 / 0,066 / 0,080 | 0,045 / 0,053 / 0,060 | 0,048 / 0,062 / 0,075 | 78,5% / 79,3% / 78,0% |
| └ val-cubi | 0,050 / 0,062 / 0,075 | 0,046 / 0,051 / 0,059 | 0,045 / 0,056 / 0,066 | 80,0% / 80,1% / 80,1% |
| id | 0,060 / 0,074 / 0,088 | 0,054 / 0,062 / 0,069 | 0,060 / 0,072 / 0,086 | 74,0% / 74,9% / 72,6% |
| ood-s | 0,077 / 0,096 / 0,113 | 0,070 / 0,081 / 0,092 | 0,081 / 0,100 / 0,119 | 66,0% / 66,4% / 61,2% |
| ood-t | 0,062 / 0,076 / 0,093 | 0,057 / 0,064 / 0,074 | 0,063 / 0,076 / 0,091 | 72,9% / 73,8% / 69,6% |

Sugli split di test il MAE è uguale a prima del filtro su train: la mediana è l'ultimo valore osservato e non dipende dalla stima. Cambiano solo gli offset, e quindi la coverage, di pochi decimi.

**Cosa si vede:**

- **Il MAE cresce con l'orizzonte** in tutti gli insiemi, e l'intervallo si allarga di conseguenza (gli offset dello step 3 sono quasi il doppio di quelli dello step 1).
- **Sulla validation la coverage è circa quella attesa (80%)**: 78-80% su val-zone (regioni nuove) e 80% su val-cubi. Gli offset stimati su train valgono anche su minicubi e regioni non visti, quando gli anni sono gli stessi (2017-2019).
- **Sugli split di test l'intervallo è troppo stretto** (coverage 61-75%), soprattutto su ood-s: lì gli indici cambiano di più che in train. Un modello che allarga l'intervallo dove serve può battere la persistenza soprattutto su coverage e CRPS.
- **Controllo indipendente:** il MAE dell'NDVI su id, ood-s e ood-t coincide (3 decimali) con quello calcolato nell'analisi esplorativa ([analisi-dataset.md](analisi-dataset.md), sezione 4).

## Climatologia per giorno dell'anno

Prevede ogni step solo in base al **giorno dell'anno della sua data** (`meta["target_dates"]`), ignorando la storia della finestra: misura quanto si ottiene dalla sola stagionalità.

**Regola:**

- **Osservazioni:** i target della parte train, ognuno contato **una sola volta** per (area, minicubo, data). Le finestre si sovrappongono (stride 4) e lo stesso target compare in più finestre: senza questo controllo i periodi con più finestre peserebbero di più. Sono 131.862 osservazioni uniche.
- **Quantili:** per ogni giorno dell'anno d (1-366) e ogni indice, i quantili 0.1 / 0.5 / 0.9 delle osservazioni con data entro **±15 giorni** da d, sull'anno circolare (il 31 dicembre è vicino al 1° gennaio). È una previsione probabilistica nativa: non servono offset come per la persistenza.
- **Parametri:** una tabella (366, 3 indici, 3 quantili) uguale per i 3 step.
- Negli anni bisestili, dopo febbraio, il giorno dell'anno è spostato di 1: con una finestra di ±15 giorni è trascurabile.

Due versioni, confrontate sulla validation:

| Baseline | Tabella usata |
|---|---|
| `climatology` | una sola tabella, tutta la parte train |
| `climatology-koppen` | una tabella per classe di Köppen (`meta["climate"]`). Si usa la globale quando la classe è `unknown` (sempre in ood-s) o manca in train, e cella per cella (giorno, indice) quando la classe ha meno di 30 osservazioni nella finestra |

Classi di Köppen nella parte train e quota delle celle (giorno, indice) della loro tabella presa dalla globale: BSk 0% (39.876 osservazioni), Csa 0% (39.057), Cfb 18% (22.608), Dfb 27% (26.259), Cfa 41% (2.487), Dfa 56% (1.575).

**Numeri di controllo** (MAE della mediana, uguale nei 3 step a ±0,003, quindi si riporta lo step 1; coverage dell'intervallo 0.1-0.9):

| Insieme | Globale: MAE NDVI / GNDVI / EVI | Globale: coverage | Köppen: MAE NDVI / GNDVI / EVI | Köppen: coverage |
|---|---|---|---|---|
| validation | 0,131 / 0,085 / 0,111 | 84,0% / 82,6% / 83,4% | **0,126** / **0,083** / **0,105** | 74,4% / 75,0% / 75,1% |
| └ val-zone | **0,125** / **0,081** / **0,111** | 87,9% / 85,2% / 86,8% | 0,148 / 0,092 / 0,124 | 68,0% / 69,7% / 69,4% |
| └ val-cubi | 0,138 / 0,090 / 0,111 | 80,0% / 79,8% / 79,8% | **0,103** / **0,073** / **0,086** | 81,1% / 80,6% / 81,1% |
| id | 0,140 / 0,093 / 0,124 | 79,3% / 77,2% / 77,8% | **0,132** / **0,090** / **0,120** | 71,1% / 72,3% / 71,1% |
| ood-s | 0,167 / 0,113 / 0,154 | 69,6% / 68,9% / 68,9% | uguale alla globale (clima `unknown`) | |
| ood-t | 0,142 / 0,096 / 0,129 | 78,9% / 77,4% / 76,7% | **0,130** / **0,091** / **0,117** | 71,2% / 71,2% / 71,7% |

**Cosa si vede:**

- **La climatologia è molto peggiore della persistenza** (MAE NDVI 0,13-0,17 contro 0,05-0,11) e non peggiora con l'orizzonte, perché non usa la storia. È il riferimento "solo stagione": il modello deve batterla con ampio margine.
- **Köppen aiuta dove i luoghi sono già visti** (val-cubi, id, ood-t: minicubi nuovi, ma nelle stesse tile di train): MAE NDVI da 0,138 a 0,103 su val-cubi, con coverage vicina all'80%. Su id e ood-t il MAE scende meno (da 0,140 a 0,132 e da 0,142 a 0,130) e la coverage cala di 7-8 punti.
- **Köppen peggiora in regioni nuove** (val-zone): MAE NDVI da 0,125 a 0,148 e coverage da 88% a 68%. Le aree nuove hanno una stagionalità diversa da quella delle aree di train con la stessa classe (per esempio campi irrigati o no). La classe di clima è troppo grossolana per descrivere l'uso del suolo: la tabella per classe sbaglia con sicurezza (intervallo stretto), mentre quella globale è più larga e copre.
- **Su ood-s le due versioni coincidono**, perché lì il clima è sempre `unknown`.
**Decisione:** la baseline di climatologia è la **globale** (`climatology`): vince su val-zone, il criterio delle scelte (`src/data/validation.py`), ed è l'unica che va nella tabella finale. `climatology-koppen` resta come **esperimento** rilanciabile: risponde in anticipo alla domanda su Köppen come feature ([feature-extra.md](feature-extra.md)). In ood-s il clima manca sempre; dove i luoghi sono visti aiuta, in regioni nuove fa danni. Un modello con Köppen in input rischia lo stesso errore.

## Quantile regression lineare

Un modello **lineare** per ogni (step, indice, quantile), 27 in tutto, su 19 feature riassuntive della finestra. Sta tra la persistenza e la rete: mostra quanto si ottiene con un modello lineare e quanto aggiunge il modello vero.

**Feature** (`window_features`, nomi in `QR_FEATURE_NAMES`), una riga per step:

| Feature | Quante | Perché |
|---|---|---|
| NDVI, GNDVI, EVI dei 3 passaggi clear-sky della storia | 9 | livello e tendenza (l'ultimo valore è il predittore più forte) |
| giorni dall'ultimo passaggio al target | 1 | orizzonte: più è lontano, più l'indice cambia |
| sin e cos del giorno dell'anno del target | 2 | stagione: crescita o calo |
| media del meteo futuro E-OBS (7 variabili) fino al target | 7 | pioggia, temperatura, irraggiamento tra oggi e il target |

Il vento è escluso perché vale 0 (mancante) nel 53% dei giorni. Le nubi sono escluse perché dicono solo quando ci sarà un passaggio. Le medie del meteo ignorano i giorni mancanti; se una variabile manca in tutti i giorni si usa la sua media sulla parte train. Le feature sono standardizzate con media e deviazione standard della parte train.

**Stima esatta:** ognuna delle 27 regressioni minimizza la pinball loss sui target validi della parte train. È un problema di programmazione lineare, risolto in modo esatto nella sua forma duale (Koenker, *Quantile Regression*, 2005) con `scipy.optimize.linprog` (HiGHS): `solve_linear_quantile` in `src/models/baselines.py`. La duale ha solo 20 vincoli (19 feature più l'intercetta) invece di uno per target, e ogni regressione si risolve in pochi secondi.

**Quantili incrociati:** stimati separatamente, il quantile 0.1 potrebbe finire sopra lo 0.5. In `predict` i tre valori si **ordinano** (rearrangement), che non peggiora mai la pinball loss.

**Controllo dell'ottimo:** al minimo della pinball, la quota di target di train sotto il quantile q previsto è q. Si ottiene 10,0% / 50,0% / 90,0% per tutti e tre gli indici (pinball finale sulla parte train 0,01666).

**Riproducibilità.** Prima la stima usava Adam a batch intero in float32 per 6000 passi. Su un'altra macchina (Mac di Maria, 3 dicembre) dava numeri diversi alla terza o quarta cifra: l'ordine delle somme cambia gli ultimi bit e in 6000 passi la differenza si accumula. Inoltre Adam si avvicina all'ottimo ma non lo raggiunge (pinball 0,01668 contro 0,01666; quote 9,7-10,1% / 49,4-50,2% / 90,0-90,2%). La soluzione esatta toglie entrambi i problemi:

- **stessa macchina:** due lanci di `baseline quantreg` danno previsioni identiche bit per bit su tutti e quattro gli insiemi;
- **ordine delle righe:** rimescolare le righe di train, che cambia l'ordine delle somme come una CPU diversa, non cambia i coefficienti (test `test_fit_linear_quantiles_non_dipende_dall_ordine_delle_righe`, differenza sotto 1e-10);
- **rispetto ad Adam:** le previsioni cambiano in media di 0,0013 (al massimo 0,03), e le metriche in `results/baseline.md` alla quarta cifra;
- **tempo:** circa 2 minuti invece di 9.

Alternative scartate: Adam in float64 con algoritmi deterministici e un solo thread (più lento e ancora iterativo: non garantisce gli stessi bit su CPU diverse); solo documentare la tolleranza (chi rilancia avrebbe numeri diversi da quelli scritti). La forma primale del problema lineare dà gli stessi coefficienti (differenza circa 1e-15) ma ha un vincolo per target: circa 4 minuti per regressione invece di 6 secondi.

**Numeri di controllo** (MAE della mediana per step 1 / 2 / 3, coverage dell'intervallo 0.1-0.9):

| Insieme | NDVI MAE | GNDVI MAE | EVI MAE | Coverage NDVI / GNDVI / EVI |
|---|---|---|---|---|
| validation | 0,045 / 0,056 / 0,066 | 0,040 / 0,044 / 0,050 | 0,043 / 0,053 / 0,061 | 79,7% / 79,5% / 80,6% |
| └ val-zone | 0,046 / 0,058 / 0,069 | 0,040 / 0,045 / 0,051 | 0,044 / 0,056 / 0,064 | 79,6% / 79,2% / 81,4% |
| └ val-cubi | 0,045 / 0,054 / 0,064 | 0,040 / 0,043 / 0,049 | 0,042 / 0,051 / 0,058 | 79,8% / 79,8% / 79,7% |
| id | 0,055 / 0,067 / 0,079 | 0,047 / 0,053 / 0,059 | 0,054 / 0,064 / 0,076 | 77,4% / 76,2% / 80,4% |
| ood-s | 0,071 / 0,087 / 0,101 | 0,062 / 0,070 / 0,078 | 0,074 / 0,089 / 0,103 | 72,5% / 70,7% / 72,2% |
| ood-t | 0,057 / 0,069 / 0,084 | 0,050 / 0,056 / 0,065 | 0,058 / 0,068 / 0,081 | 74,6% / 73,4% / 76,6% |

**Confronto tra le baseline** (MAE NDVI step 1 / step 3, coverage NDVI; tutte le metriche in [results/baseline.md](../results/baseline.md)):

| Insieme | Persistenza | Climatologia globale | Quantile regression |
|---|---|---|---|
| validation | 0,050 / 0,078 · 79,2% | 0,131 / 0,131 · 84,0% | **0,045 / 0,066** · 79,7% |
| id | 0,060 / 0,088 · 74,0% | 0,140 / 0,142 · 79,3% | **0,055 / 0,079** · 77,4% |
| ood-s | 0,077 / 0,113 · 66,0% | 0,167 / 0,168 · 69,6% | **0,071 / 0,101** · 72,5% |
| ood-t | 0,062 / 0,093 · 72,9% | 0,142 / 0,145 · 78,9% | **0,057 / 0,084** · 74,6% |

**Cosa si vede:**

- **La quantile regression è la baseline migliore ovunque:** rispetto alla persistenza il MAE dell'NDVI scende dell'8-10% allo step 1 e del 10-15% allo step 3: il guadagno cresce con l'orizzonte (step 3: da 0,113 a 0,101 su ood-s). Con le metriche dei docenti la MASE dell'NDVI è 0,87 sulla validation e 0,90-0,91 sui test, e il suo CRPS scende del 14-16% rispetto alla persistenza (14-19% su tutti e tre gli indici).
- **La coverage è più vicina all'80% sugli split di test** (ood-s 71-72% contro 61-66% della persistenza): l'intervallo dipende dalla finestra (meteo, stagione, tendenza) e non è più fisso.
- **Resta il calo su ood-s:** anche un modello che usa meteo e stagione perde precisione in regioni nuove. È il margine che il modello vero deve ridurre.
- È il riferimento più difficile: il modello deve batterla per giustificare la rete neurale.

## Divario tra validation e test

La persistenza è più precisa sulla validation che sui test: MAE NDVI 0,066 su val-zone, 0,074-0,095 su id, ood-s e ood-t. Questa sezione misura da dove viene il divario e ne ricava **due regole per confrontare i modelli**. Tutti i numeri si rifanno con:

```bash
python -m src.main baseline quantreg   # una volta: servono le sue previsioni per la regola 1
python -m src.main divario             # circa 1 minuto
```

Tutto sull'NDVI, persistenza (`Persistence`), in scala originale, con le metriche di `metrics.py` dei docenti. "Giorni" = giorni dall'ultimo passaggio clear-sky osservato al target (`days_to_targets`).

Numeri rifatti dopo il train filtrato e la validation rigenerata: val-zone ha ora 6 aree invece di 14, e tre conclusioni sono cambiate rispetto alla versione a 82 aree. Val-zone non è più "fortunata", l'orizzonte spiega quasi tutto il divario con ood-t, e la regola 2 resta valida ma per un motivo diverso.

### Per fascia di giorni

MAE della mediana su tutti gli step, con la coverage 0.1-0.9 tra parentesi:

| Insieme | Tutti | ≤10 giorni | 11-20 | 21-30 | >30 | Quota ≤10 g | Coverage ≤10 g |
|---|---|---|---|---|---|---|---|
| parte train | 0,0613 (80,0%) | 0,0502 | 0,0683 | 0,0877 | 0,113 | 52% | 81,9% |
| val-zone | 0,0658 (78,5%) | 0,0519 | 0,0734 | 0,1180 | 0,176 | 54% | 81,5% |
| val-cubi | 0,0621 (80,0%) | 0,0515 | 0,0686 | 0,0878 | 0,128 | 52% | 82,2% |
| id | 0,0742 (74,0%) | 0,0570 | 0,0757 | 0,1029 | 0,141 | 46% | 78,3% |
| ood-s | 0,0953 (66,0%) | 0,0697 | 0,0946 | 0,1253 | 0,164 | 42% | 72,4% |
| ood-t | 0,0771 (72,9%) | 0,0567 | 0,0792 | 0,1117 | 0,158 | 46% | 78,5% |

L'errore cresce molto con i giorni (da circa 0,05 a 0,11-0,18), e nei test le finestre con target lontani sono di più (quota ≤10 giorni 42-46% contro 52-54%). Ma anche **a parità di giorni** i test restano peggiori: entro 10 giorni il MAE è 0,057-0,070 contro 0,050-0,052.

### Da dove viene il divario tra val-zone e ood-t (0,066 contro 0,077)

Si pesa il MAE di val-zone come se avesse gli orizzonti (giorni, a passi di 5 fino a 60) e poi anche i mesi del target di ood-t:

| Passo | MAE NDVI | Parte del divario |
|---|---|---|
| val-zone | 0,0658 | |
| … con i giorni di ood-t | 0,0757 | **+0,0098 orizzonte** (finestre più lunghe) |
| … con giorni e mesi di ood-t | 0,0730 | **−0,0027 stagione** (i mesi dei target di ood-t sono distribuiti diversamente: distribuzione per mese in [analisi-dataset.md](analisi-dataset.md), sezione 5) |
| ood-t | 0,0771 | **+0,0042 anno e regione** (2021-2022, condizioni mai viste) |

Il divario (+0,011) viene quasi tutto dall'orizzonte, che il modello vede in input (`days_to_targets`). La stagione lo riduce un po': i mesi dei target di ood-t sono, per val-zone, mesi un po' più facili. La generalizzazione vera ad anni nuovi pesa +0,004, circa un terzo del divario.

### Val-zone è rappresentativa delle aree piccole

La regola della validation esclude da val-zone le aree grandi (più di 2.000 finestre, `config.yaml`). Ci si potrebbe chiedere se questo la renda più facile o più difficile:

- **le aree grandi sono più facili:** il MAE medio per area è 0,0628 sulle 9 aree grandi e 0,0725 sulle 22 piccole;
- **val-zone è un'estrazione tipica:** estraendo a caso 6 aree piccole (10.000 volte) il MAE è in media 0,0676, con il 95% delle estrazioni tra 0,051 e 0,085. Un valore ≤ 0,0658, come quello di val-zone, esce nel **43%** dei casi. Con la validation precedente val-zone era invece un'estrazione fortunata (6% dei casi).

Con sole 6 aree, però, la variabilità tra estrazioni è ampia (da 0,051 a 0,085): per questo valgono le due regole sotto.

**Una "val-tempo" non servirebbe:** le finestre di train con la storia che finisce dal settembre 2019 sono 3.015, con MAE 0,062, non più vicino a id e ood-t. Quelle con la storia che finisce nel 2020 hanno MAE 0,082, vicino ai test, ma sono solo 723 e tutte tra gennaio e maggio. Una validation così misurerebbe una sola stagione.

### Quanto spiegano i giorni della coverage persa

Una persistenza con gli offset stimati per fascia di giorni (≤10, 11-20, 21-30, >30) invece che per step:

| Insieme | Coverage per step → per giorni | CRPS |
|---|---|---|
| val-zone | 78,5% → 78,1% | −0,5% |
| id | 74,0% → 75,6% | −1,0% |
| ood-s | 66,0% → 68,9% | −2,0% |
| ood-t | 72,9% → 75,1% | −1,5% |

Usare i giorni aiuta sui test (coverage +1,6-2,9 punti, CRPS −1,0/−2,0%): conferma che il modello deve ricevere `days_to_targets`. Ma **i giorni spiegano solo una parte del calo:** anche entro 10 giorni i test restano al 72-79% di coverage, contro l'81-82% della validation.

### Regola 1: confronti appaiati

Il MAE per area in val-zone va da 0,049 a 0,096. Con un bootstrap sulle 6 aree, il MAE della persistenza su val-zone sta tra 0,054 e 0,083 (95%): **un modello non si sceglie sul solo MAE della validation**, perché due modelli diversi avrebbero intervalli quasi uguali.

La **differenza tra due modelli sulle stesse finestre** è invece stabile: quantile regression − persistenza = **−0,0082**, con il 95% del bootstrap tra −0,0121 e −0,0053. L'intervallo non contiene lo 0, quindi il miglioramento è reale.

**Regola:** due modelli si confrontano sulle stesse finestre della validation, con la differenza appaiata e il suo intervallo bootstrap sulle aree. Non si confrontano due MAE presi separatamente. Con 6 aree il bootstrap è grossolano: un intervallo che sfiora lo 0 non basta per decidere.

### Regola 2: non calibrare gli intervalli su val-zone

Ricontrollata con la validation a 31 aree, su persistenza e quantile regression (versione esatta), per indice e per step:

```bash
python -m src.main baseline persistence
python -m src.main baseline quantreg
python -m src.main calibrazione          # pochi secondi: legge solo predictions/
```

Tabelle complete in [results/calibrazione/calibrazione.md](../results/calibrazione/calibrazione.md) (codice in `src/evaluation/calibration.py`). "Fattore" = f che porta la coverage 0.1-0.9 all'80% spostando i quantili attorno alla mediana, q' = mediana + f × (q − mediana): f > 1 allarga, f < 1 stringe, la mediana (e quindi MAE e MASE) non cambia.

**Criterio, fissato prima dei numeri:** un fattore per step e indice tarato su val-zone si accetta solo se migliora il CRPS anche su **val-cubi**, che non è servito a tararlo, con la differenza appaiata e l'intervallo bootstrap al 95% sulle tile tutto sotto lo 0. id, ood-s e ood-t servono solo a descrivere se il fattore si trasferisce, non a sceglierlo.

**Fattore che servirebbe per l'80%, step 1 / 2 / 3** (val-zone; tra parentesi il fattore unico per tutti gli step):

| Modello | NDVI | GNDVI | EVI |
|---|---|---|---|
| persistenza | 1,05 / 1,07 / 1,04 (1,05) | 1,02 / 1,04 / 1,03 (1,03) | 1,05 / 1,10 / 1,07 (1,08) |
| quantile regression | 0,95 / 1,03 / 1,04 (1,01) | 0,97 / 1,03 / 1,07 (1,03) | 0,89 / 0,97 / 1,00 (0,96) |

Su val-cubi i fattori sono tutti tra 0,97 e 1,03. Sui test, solo per descrivere, ne servirebbero molti di più (fattore unico): persistenza 1,21-1,31 su id, 1,57-1,89 su ood-s, 1,27-1,43 su ood-t; quantile regression 0,99-1,12 su id, 1,23-1,30 su ood-s, 1,11-1,19 su ood-t. I numeri della persistenza (NDVI 1,05 su val-zone; 1,22, 1,60 e 1,30 sui test) sono gli stessi della prima verifica, misurati con un codice diverso.

**Il fattore per step di val-zone applicato agli altri insiemi:**

| Modello | Insieme | Coverage prima → dopo (NDVI / GNDVI / EVI) | CRPS |
|---|---|---|---|
| persistenza | val-cubi | 80,0 → 81,4% / 80,1 → 80,8% / 80,1 → 81,9% | invariato a 4 decimali, intervallo bootstrap attorno allo 0 su tutti gli indici |
| persistenza | test | coverage +0,7/+2,3 punti, dopo sempre 64-76% | da −0,0004 a 0,0000 |
| quantile regression | val-cubi | 79,8 → 80,2% / 79,8 → 80,6% / 79,7 → 78,0% | invariato a 4 decimali, intervallo bootstrap attorno allo 0 su tutti gli indici |
| quantile regression | test | NDVI e GNDVI +0,4/+0,9 punti, EVI −1,6/−1,8 punti | da −0,0001 a +0,0002 |

**Cosa si vede:**

- **Lo squilibrio per step della quantile regression su val-zone è piccolo:** lo step 1 vorrebbe intervalli più stretti (fattore 0,89-0,97), lo step 3 più larghi (1,00-1,07). Su val-cubi lo stesso squilibrio non c'è (0,99-1,03): dipende da quali 6 aree sono finite in val-zone, non dal modello.
- **Non passa il criterio per nessun modello e nessun indice:** su val-cubi il CRPS non cambia (differenze sotto 0,0001, intervalli bootstrap che contengono lo 0). Sull'EVI la quantile regression peggiora pure la coverage (79,7% → 78,0%), perché il fattore di val-zone per lo step 1 (0,89) stringe un intervallo che su val-cubi era già giusto.
- **Sui test il fattore non serve:** cambia il CRPS al massimo di 0,0004 e lascia la coverage fino a 16 punti sotto l'80%, con la quantile regression sull'EVI che si allontana ancora di più. I fattori che servirebbero sui test (fino a 1,3 per la quantile regression, 1,9 per la persistenza) non si vedono da nessuna parte della validation.

**Regola (confermata con la validation a 31 aree):** gli intervalli non si calibrano sulla validation (niente fattori di scala, né unici né per step, e niente conformal tarati su val-zone). Una coverage vicina all'80% sulla validation è attesa e va bene. Se si vuole un intervallo più largo sui test, deve venire dal modello (giorni, stagione, meteo), non da un fattore scelto guardando la validation. Per la rete il controllo si rifà con lo stesso comando: `python -m src.main calibrazione <cartella delle sue previsioni>`, dopo `evaluate --splits validation id ood-s ood-t` sul modello finale.

*Storia:* con la validation a 82 aree la persistenza copriva l'83,8% su val-zone e il fattore andava addirittura nella direzione opposta (stringere). Nella prima verifica la regola era stata controllata solo sulla persistenza, sull'NDVI e con un fattore unico.
