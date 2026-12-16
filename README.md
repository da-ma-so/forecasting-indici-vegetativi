# Forecasting probabilistico di indici vegetativi (GreenEarthNet)

Progetto del corso di Deep Learning.
Gruppo: Dario ([@Narderio](https://github.com/Narderio)), Maria ([@marialabancaa](https://github.com/marialabancaa)), Sofia ([@sooofi](https://github.com/sooofi)).

## Il problema

A partire da serie temporali Sentinel-2 e meteo (dataset **GreenEarthNet**, minicubi 128x128 px a 20 m, Europa, 2017-2022), il compito è prevedere tre indici vegetativi calcolati sui pixel di coltura senza nuvole:

| Indice | Formula |
|---|---|
| NDVI | (NIR − R) / (NIR + R) |
| GNDVI | (NIR − G) / (NIR + G) |
| EVI | 2.5 · (NIR − R) / (NIR + 6R − 7.5B + 1) |

**Input:** finestre già tagliate (stride 4) con 21 feature giornaliere: meteo E-OBS, copertura nuvolosa, termini di Fourier del giorno dell'anno, NDVI/GNDVI/EVI clear-sky. La storia è una sequenza **giornaliera** di lunghezza variabile (11-126 giorni) che contiene 3 passaggi clear-sky; il futuro (15-115 giorni) ha il meteo, fornito già perturbato con rumore, fino ai giorni dei 3 target. I valori mancanti sono NaN con le relative maschere. Al modello arrivano senza NaN, con i mancanti riempiti e una maschera come feature: 27 colonne di storia e 23 di futuro ([docs/interfaccia-dati.md](docs/interfaccia-dati.md)).

**Output richiesto:** per ciascuno dei 3 indici e dei prossimi 3 passaggi clear-sky (≥ 15 giorni, mediana 20), i quantili **0.1, 0.5 e 0.9**.

## Dati e split

| Split | Cartella su disco | Finestre usate | Nelle slide | Contenuto |
|---|---|---|---|---|
| train | `train_multi_output_clear_sky` | 55.298 (31 aree su 84) | 55.338 | aree di train con almeno il 60% di terreno coltivabile, 2017-2019 e qualche finestra del 2020 (confermate ok dai docenti) |
| id | `val_chopped_multi_output_clear_sky` | 3.336 | 3.336 | vicino alle location di train, 2020 (corrisponde alla cache `val_chopped_multi_output_clear_sky`) |
| ood-s | `ood-s_chopped_multi_output_clear_sky` | 25.576 | 25.619 | regioni mai viste, 2017-2019 |
| ood-t | `ood-t_chopped_multi_output_clear_sky` | 6.511 | 6.512 | stesse location di id, 2021-2022 |

**Train filtrato.** Il download contiene 104.699 finestre di train in 84 aree. Come il modello dei docenti, alleniamo solo sulle **31 aree con almeno il 60% di terreno coltivabile**, elencate nel loro file `splits/train_tiles_crop60.txt` (versionato senza modifiche): **55.298 finestre** in 11.587 minicubi, contro le **55.338** riportate nelle slide del corso (che non sono aggiornate; fa fede la lista dei docenti). Il filtro vale solo per `train`; `id`, `ood-s` e `ood-t` si usano interi. Sta in un solo punto (`list_areas` in `src/data/files.py`), che si ferma se un'area della lista manca nei dati. Alcune aree di `train` contengono finestre del 2020: i docenti hanno confermato che vanno tenute così (indicazioni in [note.md](note.md), conteggi in [docs/analisi-dataset.md](docs/analisi-dataset.md)). `python -m src.main info` stampa i conteggi reali e segna "diverso" dove non coincidono con le slide.

**Split `id` e `scaler.json`.** Nel codice lo split in-distribution si chiama `id`, ma su disco corrisponde alla cache `val_chopped_multi_output_clear_sky` fornita dai docenti (la mappa `SPLIT_DIRS` sta in `src/data/files.py`). Ogni cartella contiene una coppia `<area>.npz` / `<area>.json` per area e un `scaler.json`: per normalizzare tutti gli split si usa sempre e solo `train_multi_output_clear_sky/scaler.json` (media, varianza e trasformazione arcsinh fittate su train, non applicate ai dati grezzi su disco).

**Validation.** Dentro il train filtrato, fissata in `splits/validation.json` (seed 42): il 20% delle finestre, come la validation interna dei docenti, in due parti senza minicubi in comune:

| Parte | Finestre | Quota | Minicubi | Aree |
|---|---|---|---|---|
| train | 43.954 | 79,5% | 9.273 | 25 |
| val-zone (aree intere, mai viste in train) | 5.810 | 10,5% | 1.153 | 6 |
| val-cubi (minicubi interi, in aree viste) | 5.534 | 10,0% | 1.161 | 25 |

Le finestre non si dividono a caso: hanno passo 4 e si sovrappongono nel tempo, quindi la validation conterrebbe quasi le stesse sequenze di train. val-zone simula ood-s e il test nascosto (regioni nuove), val-cubi simula id e ood-t (campi nuovi in regioni viste). Le due parti servono insieme: con le feature extra la climatologia per Köppen migliorava su val-cubi e peggiorava su val-zone ([docs/feature-extra.md](docs/feature-extra.md)), e con la sola val-cubi l'avremmo accettata. Alternative scartate: 20% di finestre a caso (sovrapposte a train, validation ottimista) e solo aree intere (con 31 aree sarebbero 6, e i climi con 1-2 aree sparirebbero da train). val-zone ha poche aree, quindi i modelli si confrontano con differenze appaiate e bootstrap sulle aree (regola 1, [docs/baseline.md](docs/baseline.md)). Con 5 seed diversi val-zone ha 5-9 aree e 4.800-6.400 finestre, sempre con i 4 climi principali.

Si allena solo su train; `id`, `ood-s` e `ood-t` servono solo per la valutazione. I docenti tengono anche un test nascosto per la valutazione finale. I dati non sono versionati (vedi `.gitignore`).

## Valutazione

Le metriche sono quelle di **`metrics.py` dei docenti**, copiato senza modifiche in `src/evaluation/official_metrics.py`, come hanno chiesto per rendere i numeri confrontabili con il loro modello ([docs/metriche.md](docs/metriche.md)). Si calcolano in scala originale, per indice (NDVI, GNDVI, EVI) e per split (validation, `id`, `ood-s`, `ood-t`), su tutte le coppie finestra-step valide.

| Metrica | Cosa misura |
|---|---|
| MAE, RMSE, WMAPE | errore della mediana (quantile 0.5) rispetto al valore vero |
| MASE | MAE del modello diviso il MAE della persistenza (ultimo valore valido della storia) sugli stessi item dello stesso split: sotto 1 si batte la persistenza, che vale 1 per costruzione |
| Pinball | media sui 3 quantili (0.1, 0.5, 0.9) della pinball loss, poi media sugli item |
| CRPS | 2 × integrale a trapezi della pinball sui livelli dei quantili |
| Coverage, ampiezza | quota di target dentro l'intervallo 0.1-0.9 (attesa 80%) e sua larghezza media |
| Quantili incrociati | quota di previsioni con quantili non ordinati (0 per costruzione) |

**Regola del progetto:** i modelli si scelgono solo sulla validation ricavata da train; `id`, `ood-s` e `ood-t` si riportano e non guidano nessuna scelta.

### Rifare la tabella finale

Un solo comando scrive la tabella del modello finale accanto alle baseline, per indice e per split ([results/finale/metriche.md](results/finale/metriche.md), con i numeri medi nella sezione "Risultati" più sotto):

```bash
python -m src.main finale                                      # da zero (reti, ensemble, calibrazione, tabella)
python -m src.main finale --da-checkpoint checkpoints/finale   # dai checkpoint pubblicati, senza riallenare
python -m src.main metriche ens-finale-calibrato               # solo le metriche, dalle previsioni salvate (senza DATA/)
```

Gli altri risultati finali si rifanno con un comando ciascuno e finiscono in `results/`:

| Cosa | Comando | Dove |
|---|---|---|
| Baseline (persistenza, climatologia, quantile regression) | `python -m src.main tabella` | [results/baseline.md](results/baseline.md) |
| Ablation sulla validation | `python -m src.main ablazioni` (legge le previsioni delle 9 run di ablation, che non sono nella release: senza, vanno riallenate con i comandi di [docs/training.md](docs/training.md)) | [results/ablazioni/ablazioni.md](results/ablazioni/ablazioni.md) |
| Coverage per insieme ed esempi di previsione | `python -m src.main grafici ens-finale-calibrato` | [results/grafici/](results/grafici/) |
| Slide dei risultati (Blocco 3) nel template HTML | `python -m src.main slide` | [docs/slide/template.html](docs/slide/template.html) |
| Errori per step, giorni e mese contro la persistenza | `python -m src.main errori ens-finale-calibrato --riferimento persistence` | [results/errori/ens-finale-calibrato.md](results/errori/ens-finale-calibrato.md) |

Le ablation e le analisi sono spiegate in [docs/training.md](docs/training.md) e [docs/analisi-errori.md](docs/analisi-errori.md). Il limite principale dei risultati: fuori dalla validation la coverage è 73-76% in media dei 3 indici (72-77% per indice), sotto l'80% atteso.

## Avvio rapido

Serve **Python 3.11 o più recente**. Funziona su Windows, macOS e Linux.

### 1. Ambiente e dipendenze

```bash
git clone https://github.com/da-ma-so/forecasting-indici-vegetativi.git
cd forecasting-indici-vegetativi
python -m venv .venv
```

Attivare l'ambiente virtuale:
- **Windows (PowerShell / CMD):** `.venv\Scripts\activate`
- **Linux / macOS:** `source .venv/bin/activate`

Installare i pacchetti (con GPU NVIDIA installare prima il wheel CUDA di PyTorch; su CPU o Mac Apple Silicon M1/M2/... basta `requirements.txt`):

```bash
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126   # solo con GPU NVIDIA
pip install -r requirements.txt
```

Con `device: auto` in `config.yaml` viene usata automaticamente la GPU (CUDA su NVIDIA, MPS su Mac Apple Silicon) oppure la CPU.

### 2. Posizionamento dei dati

Scaricare l'archivio fornito dai docenti e scompattarlo in `DATA/DATA/` nella radice del progetto. La struttura attesa è:

```text
DATA/DATA/
├── train_multi_output_clear_sky/          # contiene <area>.npz, <area>.json e scaler.json
├── val_chopped_multi_output_clear_sky/    # split "id"
├── ood-s_chopped_multi_output_clear_sky/
└── ood-t_chopped_multi_output_clear_sky/
```

Se i dati stanno in un'altra cartella, si può modificare `data.dir` in `config.yaml` oppure passarla a riga di comando prima del sottocomando:

```bash
python -m src.main --set data.dir=/percorso/ai/dati info
```

### 3. Verifica del setup

```bash
python -m src.main test               # test automatici su dati sintetici (funziona anche senza DATA/)
python -m src.main info               # verifica che i 4 split si aprano, controlla le 31 aree di train e conta le finestre
```

### 4. Previsioni su un test esterno

Dopo i passi 1 e 3 (non servono i dati di train) basta un comando, con la cartella del test nel formato degli split (un `<area>.npz` e un `<area>.json` per area):

```bash
python -m src.main predict --dir <cartella del test>
```

Usa il modello finale versionato in `checkpoints/finale/` e scrive le previsioni in `predictions/ens-finale-calibrato/<nome della cartella>.npz`. Se la cartella ha i target, stampa anche le metriche di `metrics.py` dei docenti. Dettagli nella sezione "Previsioni su una cartella nuova (test nascosto)".

### Comandi principali

Il comando `train` allena il modello della config con arresto anticipato sulla validation e salva il checkpoint migliore (`python -m src.main train --nome <run>`, [docs/training.md](docs/training.md)). Il comando `tune` sceglie gli iperparametri con la ricerca casuale sulla validation (`python -m src.main tune`, piano in `tuning.yaml`, [docs/training.md](docs/training.md)). Il comando `evaluate` valuta un checkpoint ([docs/training.md](docs/training.md)). Il comando `errori` divide gli errori di un modello per step, giorni al target e mese contro la persistenza (`python -m src.main errori <modello>`, [docs/analisi-errori.md](docs/analisi-errori.md)). Le baseline si calcolano con `python -m src.main baseline <nome>` ([docs/baseline.md](docs/baseline.md)). Il modello finale si rifà con `python -m src.main finale` (sezione "Training e scelta del modello").

## Training e scelta del modello

Il modello finale è l'**ensemble di 3 reti GRU** con gli iperparametri scelti dal tuning (config-22) e i seed 42, 1 e 2, con gli **intervalli calibrati** sulle aree di train escluse dal filtro. Qui le scelte in breve; il perché di ognuna, con le alternative scartate, è in [docs/modello.md](docs/modello.md) e [docs/training.md](docs/training.md). Ogni numero si rifà con il comando indicato, dal seed di `config.yaml` e dalla validation fissata in `splits/validation.json`.

### Il modello

Rete ricorrente a due rami ([docs/modello.md](docs/modello.md)): una GRU legge la storia giornaliera fino all'ultimo giorno vero, una seconda GRU parte dal suo stato e legge il meteo futuro, e una testa MLP condivisa dai 3 step riceve l'uscita nei giorni dei target e i giorni dall'ultimo passaggio. La rete prevede la **variazione rispetto all'ultimo valore osservato** (residuo sulla persistenza: non allenata, prevede la persistenza) e dà 3 quantili **ordinati per costruzione** (0% di quantili incrociati). Loss: pinball media sui target validi, sui valori normalizzati.

### Come si allena

Comando `python -m src.main train --nome <run>`, lo stesso per il tuning e per il modello finale:
- solo sulla parte train del train filtrato; la validation sceglie l'epoca, id, ood-s e ood-t non si toccano;
- Adam, batch 256, al massimo 50 epoche;
- arresto anticipato dopo 6 epoche senza miglioramento della loss di validation, tenendo i pesi dell'epoca migliore;
- learning rate dimezzato alla 3ª epoca senza miglioramento (`ReduceLROnPlateau`);
- gradient clipping a norma 1, contro l'exploding gradient delle reti ricorrenti (sequenze fino a 126 giorni di storia).

Prima del training due controlli: `python -m src.main overfit` (la rete impara a memoria 100 finestre) e `python -m src.main test` (test su dati sintetici, senza `DATA/`).

### Come abbiamo scelto gli iperparametri

```bash
python -m src.main tune        # 46 run; rilanciandolo riprende da quelle mancanti
```

Ricerca casuale con il piano fissato prima di lanciare (`tuning.yaml`): 36 configurazioni, 12 per cella (GRU, LSTM, RNN), learning rate tra 0,0001 e 0,01 in scala logaritmica, dimensione 32, 64 o 128, dropout tra 0 e 0,4, 1 o 2 strati, futuro bidirezionale sì o no. Le 5 migliori si rilanciano con i seed 1 e 2 e vince la **media dei 3 seed** più bassa della pinball sulla validation, con `metrics.py` dei docenti in scala originale. Vince **config-22**: GRU, lr 0,001, dimensione 128, dropout 0,17, 2 strati, futuro bidirezionale, pinball medio 0,0132 con uno spread tra i seed sotto 0,0001; la seconda (una LSTM) è a 0,0133. Tutte le run in [results/tuning/configurazioni.md](results/tuning/configurazioni.md), le 5 migliori in [results/tuning/vincitore.md](results/tuning/vincitore.md). Limite: la dimensione 128 è il valore più alto provato, quindi il migliore potrebbe essere oltre.

Con lo stesso piano di tuning abbiamo provato **16 architetture**: le 3 celle del tuning base (GRU, LSTM, RNN), 4 varianti (TCN, cross-attention, ramo convoluzionale, MLP non ricorrente) e le 9 coppie di celle storia/futuro GRU/LSTM/RNN con fusione per concatenazione. A queste si aggiungono tre ablazioni (senza residuo, senza orizzonte, fusione per concatenazione), una verifica della fusione con 10 seed e due ensemble di architetture diverse ([docs/training.md](docs/training.md)). Pinball media sui 3 seed, validation:

| Modello (vincitore del suo tuning) | Pinball |
|---|---:|
| GRU base, config-22 (modello finale) | 0,0132 |
| GRU + ramo convoluzionale (GRU-FCN) | 0,0132 |
| GRU + cross-attention | 0,0132 |
| GRU/LSTM con concat (migliore delle 9 coppie, config-074) | 0,0130 |
| TCN sulla storia | 0,0134 |
| MLP non ricorrente | 0,0137 |

Le reti con GRU o LSTM stanno tutte tra 0,0130 e 0,0132, dentro il rumore tra seed; sono un po' peggio la TCN, l'MLP e le coppie con la RNN semplice (0,0133-0,0135). Gli ensemble di architetture diverse (tutti i vincitori, 18 reti; le 9 coppie, 9 reti) abbassano la pinball di circa l'1% rispetto a config-22 con lo stesso numero di reti, ma solo sulle aree già viste. Nessuna alternativa migliora in modo dimostrato sulle aree mai viste (val-zone), che imitano ood-s e il test nascosto: per la regola di decisione fissata prima delle prove il modello finale resta config-22.

### Ensemble e calibrazione

- **Ensemble:** le previsioni delle 3 reti di config-22 (seed 42, 1 e 2, già allenate dal tuning) si mediano elemento per elemento. Reti con seed diversi sbagliano in modo in parte indipendente, e la media di quantili ordinati resta ordinata.
- **Calibrazione:** gli intervalli 0.1-0.9 dell'ensemble erano troppo stretti (coverage circa 74% sulla validation contro l'80% atteso). Si allargano attorno alla mediana, q' = mediana + f × (q − mediana), con un fattore per step e indice tarato sulle aree di train escluse dal filtro, che non servono né ad allenare né a scegliere. Il fattore si è adottato perché migliora il CRPS sull'altra metà di quelle aree, con un criterio fissato prima dei numeri ([results/calibrazione/escluse.md](results/calibrazione/escluse.md)). La mediana non cambia, quindi MAE e MASE restano uguali.

### Risultati

Media dei 3 indici, metriche dei docenti in scala originale, da [results/finale/metriche.md](results/finale/metriche.md) (per indice nella stessa tabella). La validation è l'unico insieme usato per le scelte; id, ood-s e ood-t sono solo descrittivi.

| Insieme | Modello | MAE | MASE | Pinball | CRPS | Coverage (80%) |
|---|---|---:|---:|---:|---:|---:|
| validation | persistenza | 0,0584 | 1,000 | 0,0212 | 0,0371 | 79,3% |
| | quantile regression | 0,0511 | 0,874 | 0,0175 | 0,0312 | 79,9% |
| | modello finale senza calibrazione | 0,0381 | 0,652 | 0,0128 | 0,0230 | 74,0% |
| | **modello finale** | **0,0381** | **0,652** | **0,0127** | **0,0229** | 81,0% |
| id | persistenza | 0,0693 | 1,000 | 0,0257 | 0,0446 | 73,8% |
| | quantile regression | 0,0615 | 0,887 | 0,0210 | 0,0375 | 78,0% |
| | modello finale senza calibrazione | 0,0537 | 0,775 | 0,0184 | 0,0328 | 68,1% |
| | **modello finale** | **0,0537** | **0,775** | **0,0180** | **0,0324** | 75,7% |
| ood-s | persistenza | 0,0920 | 1,000 | 0,0348 | 0,0602 | 64,5% |
| | quantile regression | 0,0818 | 0,888 | 0,0280 | 0,0499 | 71,8% |
| | modello finale senza calibrazione | 0,0685 | 0,745 | 0,0235 | 0,0419 | 66,4% |
| | **modello finale** | **0,0685** | **0,745** | **0,0230** | **0,0414** | 74,0% |
| ood-t | persistenza | 0,0729 | 1,000 | 0,0271 | 0,0471 | 72,1% |
| | quantile regression | 0,0654 | 0,896 | 0,0224 | 0,0400 | 74,9% |
| | modello finale senza calibrazione | 0,0585 | 0,802 | 0,0203 | 0,0361 | 65,2% |
| | **modello finale** | **0,0585** | **0,802** | **0,0199** | **0,0356** | 73,1% |

La riga "senza calibrazione" è lo stesso ensemble prima della calibrazione degli intervalli: mediana, MAE e MASE sono identici, la calibrazione alza la coverage di 7-8 punti e abbassa un poco pinball e CRPS su tutti gli insiemi. La calibrazione è stata decisa dopo aver visto la coverage dei test, anche se tarata solo sulle aree escluse: per questo si mostrano entrambe le righe ([docs/training.md](docs/training.md), sezione "Calibrazione", paragrafo "Onestà").

Il modello finale ha errore e CRPS più bassi delle baseline su tutti gli insiemi. Sui test la coverage resta sotto l'80% (73-76%): i test non sono filtrati per terreno coltivato e sono più rumorosi della validation. Su id e ood-t la quantile regression copre un po' di più, ma con un CRPS più alto.

### Rifare il modello finale (un comando)

Il piano è in `finale.yaml` ([docs/training.md](docs/training.md), sezione "Run finale riproducibile"). Un solo comando lo rifà da zero, in circa 1 ora e mezza su CPU:

```bash
python -m src.main finale
```

Allena le 3 reti, le valuta su validation, aree escluse, id, ood-s e ood-t, fa l'ensemble e la calibrazione, calcola le baseline di confronto se mancano e scrive la tabella dei risultati. Le previsioni del modello finale vanno in `predictions/ens-finale-calibrato/`, il riepilogo (epoche, loss e impronta SHA-256 dei checkpoint) in `results/finale/riepilogo.md` e le metriche in `results/finale/metriche.md`.

Senza riallenare si usano i checkpoint del modello finale, già nella repo in `checkpoints/finale/` (3 file `.pt` e `scaler.json`, circa 7 MB):

```bash
python -m src.main finale --da-checkpoint checkpoints/finale
```

Il comando controlla che i checkpoint siano la rete di `finale.yaml`; le impronte SHA-256 dei file sono in `results/finale/riepilogo.md` e si controllano con `sha256sum checkpoints/finale/*.pt` (su Windows `certutil -hashfile <file> SHA256`). Rifatto da zero sul Mac (CPU, PyTorch 2.12.1) dà checkpoint identici bit per bit; su un'altra CPU o su GPU i pesi possono differire di poco ([docs/training.md](docs/training.md)).

### Previsioni su una cartella nuova (test nascosto)

Il test nascosto ha lo stesso formato degli altri split (un `.npz` e un `.json` per area, aree = celle di latitudine come in ood-s), ma in una cartella con un nome nuovo. Tutto ciò che serve è già nella repo, in `checkpoints/finale/`: i 3 checkpoint e `scaler.json`, cioè lo `scaler.json` di train dei docenti copiato senza modifiche (lo scaler è sempre quello di train). Non servono i dati di train né `DATA/`:

```bash
python -m src.main predict --dir <cartella del test>
```

Il comando fa le stesse operazioni del modello finale: previsioni delle 3 reti di `finale.yaml`, media e calibrazione con i fattori adottati, letti a precisione piena da `results/calibrazione/escluse-fattori.json`. Il file va in `predictions/ens-finale-calibrato/<nome della cartella>.npz`, nel formato di [docs/formato-previsioni.md](docs/formato-previsioni.md). Se la cartella ha `target` e `target_mask`, stampa anche le metriche di `metrics.py` dei docenti; se non li ha, salva solo le previsioni. Opzioni: `--nome` per il nome dell'insieme (non può essere validation, id, ood-s, ood-t o escluse, per non sovrascrivere le previsioni ufficiali), `--out` per un altro file, `--checkpoint <file.pt>` per una sola rete senza ensemble né calibrazione.

**Prova**: su una copia di ood-s in una cartella con un altro nome il comando dà le stesse metriche del modello finale su ood-s (per esempio CRPS NDVI 0,0437, coverage 75,1%) e, nello stesso ambiente, previsioni identiche bit per bit a `evaluate` + `ensemble` + calibrazione su ood-s.

## Test

```bash
python -m src.main test               # tutti i test, circa 30-45 secondi, non servono i dati
python -m pytest -k pinball           # solo i test con "pinball" nel nome
```

I test sono in `tests/` e usano solo **dati sintetici** costruiti a mano (`tests/conftest.py`: un'area finta con la stessa struttura dei file veri), quindi girano anche senza `DATA/`. Controllano le funzioni numeriche delicate su casi calcolati a mano: `masked_mean` (con un test di regressione), `pinball_loss`, lo `Scaler`, il formato del batch, `last_observed_targets` e `days_to_targets`, le feature della quantile regression, le parti della validation e il filtro delle aree di train. Chi scrive una loss, una metrica o una trasformazione nuova aggiunge il suo caso a mano nello stesso file o in uno nuovo (`tests/test_<modulo>.py`).

I controlli sui dati veri restano comandi di `src/main.py` (`interfaccia`, `maschera`, `scaler --check`, `dataloader`, `storia`): servono i file in `DATA/` e richiedono da pochi secondi a un minuto.

## Struttura del codice

`src/` è diviso per fase della pipeline: `data/` (lettura, validation, batch, normalizzazione), `models/` (rete, baseline, checkpoint), `training/` (loss, ciclo di training, tuning, run finale), `evaluation/` (metriche dei docenti, previsioni, ensemble, calibrazione), `reporting/` (tabelle, grafici, errori, slide), `checks/` (controlli una tantum) ed `exploration/` (analisi esplorative). `src/main.py` resta l'unico punto di ingresso e ogni cartella ha in `__init__.py` l'elenco dei suoi moduli.

| File | Contenuto |
|---|---|
| `src/main.py` | punto di ingresso (si lancia con `python -m src.main`): `info`, `valsplit`, `nan`, `eda`, `scaler`, `interfaccia`, `maschera`, `dataloader`, `storia`, `divario`, `feature-extra`, `metriche`, `tabella`, `test`, `modello`, `overfit`, `prima-run`, `train`, `tune`, `evaluate`, `ensemble`, `errori`, `calibrazione`, `calibrazione-escluse`, `finale`, `predict`, `grafici`, `ablazioni`, `slide`, `baseline`. Ogni comando è una funzione di poche righe che chiama i moduli |
| `tests/`, `pytest.ini` | test con pytest su dati sintetici, senza `DATA/` (sezione "Test") |
| `config.yaml` | configurazione; override con `--set chiave=valore` |
| `finale.yaml`, `src/training/final_plan.py`, `src/training/final_run.py` | modello finale: iperparametri del vincitore e seed (`finale.yaml`), comando `finale` che rifà reti, ensemble, calibrazione e la tabella `results/finale/metriche.md` ([docs/training.md](docs/training.md)) |
| `tuning.yaml` | piano del tuning: spazio di ricerca, configurazioni per cella, seed, metrica di scelta ([docs/training.md](docs/training.md)) |
| `src/config.py` | lettura di `config.yaml` con gli override, seed, scelta del device, percorsi relativi alla radice |
| `splits/validation.json` | validation fissata: tile di val-zone e minicubi di val-cubi, il resto è train. Tutto il codice legge questo file; si rigenera solo con `python -m src.main valsplit --save` |
| `src/data/` | dati; tutto si importa da `src.data`: `columns.py` (nomi, gruppi di colonne, forme), `files.py` (lettura degli split), `validation.py` (validation), `batch.py` (interfaccia dati, [docs/interfaccia-dati.md](docs/interfaccia-dati.md)), `targets.py` (maschera dei target per loss e metriche, `masked_mean`), `dataset.py` (`WindowDataset` e `make_loader`: dati normalizzati e riempiti per il modello), `history.py` (ultimo valore osservato e giorni ai target: `last_observed_targets`, `days_to_targets`) |
| `src/checks/` | controlli una tantum lanciati dai comandi: `info.py`, `validation.py`, `interface.py`, `normalization.py`, `target_mask.py` (maschera dei target sui dati veri), `history.py` (ultimo valore osservato e giorni ai target), `dataloader.py`, `baselines.py` (previsioni delle baseline), `model.py` (modello sui dati veri), `overfit.py` |
| `src/exploration/` | analisi esplorative: `eda.py` ([docs/analisi-dataset.md](docs/analisi-dataset.md)), `nan.py` (valori mancanti), `gap.py` (divario tra validation e test), `extra_features.py` (feature extra, [docs/feature-extra.md](docs/feature-extra.md)) |
| `src/reporting/style.py`, `curves.py`, `metric_tables.py`, `weather_fill.py` | stile comune dei grafici, curve di loss, comandi `metriche` e `tabella`, confronto del meteo mancante (`meteo-mese`) |
| `src/data/scaler.py` | normalizzazione standardization_arcsinh e inversa (`Scaler`) |
| `src/models/baselines.py` | baseline stimate sulla parte train, previsioni in `predictions/` ([docs/baseline.md](docs/baseline.md)): persistenza probabilistica, climatologia globale e per Köppen, quantile regression lineare |
| `src/evaluation/predictions.py` | salvataggio, lettura senza `allow_pickle` e controlli del formato definitivo delle previsioni ([docs/formato-previsioni.md](docs/formato-previsioni.md)) |
| `src/models/network.py` | rete ricorrente a due rami con residuo sulla persistenza e quantili ordinati (`RecurrentQuantileModel`), le varianti TCN, cross-attention e ramo convoluzionale, l'MLP non ricorrente (`MLPQuantileModel`) e `build_model` ([docs/modello.md](docs/modello.md)) |
| `src/training/losses.py` | pinball loss mascherata e formula della pinball condivisa con le metriche (`pinball_values`) |
| `src/training/train.py`, `src/training/full_run.py` | training: passo con gradient clipping, epoca, loss di validation, arresto anticipato, lr che cala, previsioni; comando `train` con checkpoint dell'epoca migliore e curve ([docs/training.md](docs/training.md)) |
| `src/evaluation/ensemble.py` | ensemble: media delle previsioni salvate di più reti (comando `ensemble`) |
| `src/evaluation/predict.py` | comando `predict`: modello finale (o un checkpoint) su una cartella qualsiasi nel formato degli split, come il test nascosto |
| `src/evaluation/calibration.py` | calibrazione degli intervalli attorno alla mediana, tarata sulle aree di train escluse dal filtro (`calibrazione-escluse`) |
| `src/training/tuning.py`, `src/training/tuning_run.py` | tuning con la ricerca casuale: estrazione delle configurazioni, scelta del vincitore sulla media dei seed, run con ripresa e tabelle in `results/tuning/` |
| `src/models/checkpoint.py`, `src/evaluation/evaluate.py` | formato del checkpoint e comando `evaluate` con la tabella comparativa |
| `src/reporting/figures.py`, `src/reporting/ablations.py`, `src/reporting/slides.py` | grafici finali (`grafici`, in `results/grafici/`), tabella delle ablation (`ablazioni`, in `results/ablazioni/`) e slide del Blocco 3 generate dai file di `results/` (`slide`, in `docs/slide/template.html`) |
| `src/reporting/errors.py` | analisi degli errori (`errori`): metriche per step, giorni al target e mese contro un riferimento, differenza appaiata con bootstrap sulle tile; tabelle in `results/errori/` ([docs/analisi-errori.md](docs/analisi-errori.md)) |
| `src/evaluation/official_metrics.py`, `src/evaluation/metrics.py` | metriche in scala originale ([docs/metriche.md](docs/metriche.md)): `official_metrics.py` è `metrics.py` dei docenti copiato senza modifiche, `metrics.py` è l'adattatore dal file delle previsioni (MAE, RMSE, WMAPE, MASE, pinball, CRPS, coverage, ampiezza dell'intervallo, quantili incrociati) e scrive le tabelle |
| `docs/` | documentazione: [interfaccia-dati.md](docs/interfaccia-dati.md) (formato dei dati), [analisi-dataset.md](docs/analisi-dataset.md) (analisi esplorativa), [baseline.md](docs/baseline.md) (baseline e divario tra validation e test), [feature-extra.md](docs/feature-extra.md) (valutazione di Köppen, coltura e proxy E-OBS), [formato-previsioni.md](docs/formato-previsioni.md) (file delle previsioni letto dalle metriche), [metriche.md](docs/metriche.md) (metriche dei docenti e adattatore), [analisi-errori.md](docs/analisi-errori.md) (errori per step, giorni e mese), `figure/` (grafici) |
| [`docs/feature-extra.md`](docs/feature-extra.md) | analisi disponibilità e valore di Köppen, tipo coltura e proxy E-OBS (`feature-extra`) |
| `results/` | tabelle dei risultati (versionata): [results/baseline.md](results/baseline.md) (baseline, `tabella`), [results/tuning/](results/tuning/vincitore.md) (tuning, `tune`), [results/calibrazione/](results/calibrazione/escluse.md) (calibrazione), [results/finale/](results/finale/metriche.md) (modello finale, `finale`) |
| `predictions/` | previsioni salvate delle baseline e dei modelli (non versionata), formato in [docs/formato-previsioni.md](docs/formato-previsioni.md) |
| [`note.md`](note.md) | indicazioni dei docenti su dati, metriche e test nascosto |

