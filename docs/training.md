# Training

Codice in `src/training/train.py` (passo, epoca, loss di valutazione, riusati da tutti i comandi che allenano), `src/models/checkpoint.py` (file del checkpoint) e `src/evaluation/evaluate.py` (valutazione) · modello e loss in [modello.md](modello.md).

> **Validation precedente al filtro delle aree.** I numeri della prima run in questa pagina sono calcolati sul train completo (84 aree) e sulla validation di allora; Dal 9 dicembre train è filtrato alle 31 aree dei docenti e la validation è rigenerata ([README](../README.md#dati-e-split)).

## Sanity check: overfit su poche finestre

```bash
python -m src.main overfit                      # 100 finestre, 2000 passi
python -m src.main --set device=cpu overfit     # sul Mac è più veloce in CPU (vedi sotto)
```

**Perché.** Prima di allenare sul serio si controlla che il modello riesca a imparare a memoria poche finestre. Se non ci riesce, c'è un errore nel codice (loss, maschere, forme, gradiente che non arriva), non un problema di generalizzazione. Con un training vero un errore così si confonderebbe con "il modello non impara abbastanza".

**Come.**
- 100 finestre a caso (seed 42) della parte train di train, in un solo batch;
- 2000 passi di Adam con il learning rate della config (0,001);
- dropout a 0, perché il dropout impedirebbe di arrivare a zero e non è quello che si prova qui.

Passa se la loss finale è sotto il 5% di quella iniziale.

**Risultato attuale** (14 dic 2026: train filtrato alle 31 aree, nuova validation e gradient clipping; PC con GTX 1650 Ti):

| Device | Loss iniziale | Loss finale | Rapporto | Tempo |
|---|---|---|---|---|
| cuda (default) | 0,1204 | 0,0024 | 2,0% | 37 s |
| cpu | 0,1204 | 0,0017 | 1,4% | 64 s |

Sono i numeri della slide 12. La loss fa qualche piccolo salto durante i passi (per esempio 0,0104 al passo 901 su GPU), normale con un learning rate costante: l'esito non cambia.

**Prima prova** (3 dic 2026, train completo di 84 aree, validation di allora, senza gradient clipping):

| Device | Loss iniziale | Loss finale | Rapporto | Tempo |
|---|---|---|---|---|
| cpu | 0,1269 | 0,0024 | 1,9% | 66 s |
| mps (GPU del Mac) | 0,1269 | 0,0027 | 2,1% | 148 s |

La loss iniziale è quella del modello non allenato: la persistenza con q0.1 e q0.9 a ∓ln 2. Con 1000 passi il rapporto era 3,6% su CPU ma 5,2% su MPS, appena sopra la soglia: i due device non danno numeri identici, per l'ordine diverso delle somme in virgola mobile. Per questo il default è 2000 passi, che danno margine su entrambi.

**Sui dati finti:** `tests/test_train.py` ripete lo stesso controllo su 2 finestre sintetiche, senza `DATA/`: la loss scende sotto il 5% in 300 passi.

**Controlli del passo di training** (`train_step`):
- un NaN in input rende NaN la previsione, e lo ferma già `masked_mean` nella loss;
- una loss infinita si ferma con `FloatingPointError`.

Senza questi controlli, un NaN renderebbe NaN tutti i pesi senza errori, e le epoche successive continuerebbero a girare su un modello rotto.

## Prima run sul sottoinsieme di train

```bash
python -m src.main prima-run                    # 20% della parte train, 15 epoche, circa 2,5 minuti su CPU
```

**Cosa fa.**
- 16.932 finestre a caso (seed 42), cioè il 20% della parte train di train;
- 15 epoche, batch 256, Adam con lr 0,001, il modello di default della config (GRU 64, dropout 0,1);
- dopo ogni epoca, loss su **val-zone** e **val-cubi** separate. Val-zone (zone mai viste) è il criterio delle scelte; val-cubi (minicubi nuovi in zone viste) è più facile;
- alla fine salva le previsioni sulla validation intera in `predictions/prima-run/validation.npz` (formato di docs/formato-previsioni.md) e scrive le metriche in scala originale accanto alle baseline.

id, ood-s e ood-t non si toccano: la prima run non serve a scegliere iperparametri, serve a vedere che tutta la catena funziona sui dati veri.

**Curve di loss** (`results/prima-run/curve.csv`, `curve.png`):

![Curve della prima run](../results/prima-run/curve.png)

| Epoca | train | val-zone | val-cubi |
|---|---|---|---|
| 1 | 0,1025 | 0,0919 | 0,0987 |
| 5 | 0,0803 | 0,0802 | 0,0822 |
| 10 | 0,0741 | 0,0777 | 0,0767 |
| 15 | 0,0711 | 0,0751 | 0,0742 |

Cosa si legge:
- **le tre curve scendono ancora all'ultima epoca:** il modello non è arrivato a convergenza, e nel training completo servono più epoche e un criterio di arresto sulla validation;
- **nessun overfitting:** la validation segue il train, con uno scarto di 0,003-0,004;
- **la validation parte sotto il train** perché la loss di train è la media durante l'epoca, con dropout e pesi ancora da allenare, mentre la validation si misura a fine epoca, in eval.

**Metriche sulla validation in scala originale** (`results/prima-run/metriche-validation.md`). Pinball per indice:

| Validation intera (20.040 finestre) | NDVI | GNDVI | EVI | Coverage |
|---|---|---|---|---|
| persistenza | 0,0212 | 0,0174 | 0,0198 | 81-82% |
| quantile regression | 0,0179 | 0,0144 | 0,0168 | 82-83% |
| **prima run** | **0,0158** | **0,0124** | **0,0152** | 81-82% |

Sul 20% di train e senza tuning, la rete fa già meglio della quantile regression su tutti e tre gli indici: −12% di pinball per NDVI, −14% per GNDVI, −10% per EVI. Migliora anche il MAE della mediana (NDVI 0,0472 contro 0,0525). Vale su val-zone e su val-cubi separate.

Due cautele:
- **non è un confronto appaiato:** la regola 1 (`docs/baseline.md`) chiede la differenza sulle stesse finestre con il bootstrap sulle tile. Va fatto nel training completo e nel tuning. Il distacco qui è ampio, ma il numero da riportare sarà quello appaiato;
- **la coverage su val-zone è più bassa di quella delle baseline:** 80,9-82,7% contro 84-85%. Con quella validation val-zone copriva più dei test (la persistenza faceva 83,8% su val-zone e 66-75% sui test; con la validation attuale fa 78,5% su val-zone e 66-74% sui test, vedi la regola 2 in `docs/baseline.md`). Una rete che su val-zone è già vicina all'80% potrebbe avere intervalli troppo stretti fuori distribuzione.

**Device.** Sul Mac la CPU è circa 4 volte più veloce della GPU Apple (mps) per questo modello: un'epoca su 4.096 finestre dura 1,3 s su CPU e 5,0 s su mps. Nel sanity check dell'overfit i tempi sono 66 s contro 148 s. Il motivo probabile è `pack_padded_sequence`, che su mps non è ottimizzato. Per questo `device: auto` ora sceglie cuda se c'è, altrimenti cpu; la GPU Apple si usa solo chiedendola (`--set device=mps`). Un'epoca su tutta la parte train (84.659 finestre) dovrebbe durare circa 40-50 s su CPU, validation compresa.

## Training completo

```bash
python -m src.main train --nome gru-base                          # modello e iperparametri di config.yaml
python -m src.main --set train.epochs=2 train --nome prova        # prova veloce che tutto giri
python -m src.main evaluate --checkpoint checkpoints/gru-base.pt  # metriche in scala originale
```

**Cosa fa** (`src/training/full_run.py`, mattoni in `src/training/train.py`):
- allena su **tutta la parte train** di train, batch 256, Adam con lr 0,001;
- dopo ogni epoca misura la loss (pinball sui target normalizzati) sulla **validation** ricavata da train; id, ood-s e ood-t non si toccano;
- a ogni nuovo minimo della validation salva il checkpoint in `checkpoints/<nome>.pt` (formato in `src/models/checkpoint.py`): alla fine sul disco ci sono i pesi dell'**epoca migliore**, non quelli dell'ultima;
- **learning rate che cala:** alla 3a epoca di fila senza miglioramento il lr si dimezza (`train.lr_patience: 2`, `train.lr_factor: 0.5`, `ReduceLROnPlateau` di PyTorch);
- **arresto anticipato:** dopo 6 epoche di fila senza miglioramento si ferma (`train.patience: 6`), al massimo 50 epoche (`train.epochs`);
- **gradient clipping:** prima di ogni aggiornamento, se la norma del gradiente di tutti i pesi supera 1 il gradiente si riscala a norma 1 (`train.max_grad_norm: 1.0`, `clip_grad_norm_` di PyTorch). Vale per tutti i comandi che allenano: `train`, `tune`, `overfit` e `prima-run`;
- salva le curve in `results/training/<nome>/curve.csv` e `curve.png` (con l'epoca migliore segnata) e il riepilogo in `riepilogo.json` (epoca migliore, loss, tempo, seed, iperparametri).

**Perché così.**
- *Arresto anticipato invece di un numero fisso di epoche:* nella prima run le curve scendevano ancora dopo 15 epoche, quindi non si sa in anticipo quante ne servono. Fermarsi quando la validation smette di migliorare evita sia di fermarsi troppo presto sia l'overfit, ed è la stessa regola per ogni run del tuning.
- *Il migliore si sceglie sulla loss, le metriche si calcolano dopo:* la loss di validation costa poco a ogni epoca; le metriche ufficiali (scala originale, `metrics.py` dei docenti) si calcolano una volta sola sul checkpoint migliore con `evaluate`.
- *Learning rate che cala prima dell'arresto:* con `lr_patience` 2 e `patience` 6, il lr più basso ha 3 epoche per sbloccare la validation prima che il training si fermi. Alternativa scartata: lr fisso, che a fine training fa oscillare la loss intorno al minimo.
- *Gradient clipping:* nelle reti ricorrenti il gradiente torna indietro nel tempo (BPTT) e si moltiplica a ogni giorno: con fattori maggiori di 1 può esplodere in un solo batch (exploding gradient, lezione 05, s.47, dove il clipping è il rimedio indicato). Le nostre sequenze arrivano a 126 giorni di storia e 115 di futuro, e il tuning prova anche la RNN semplice, che non ha porte ed è la più esposta. Il clipping riscala solo la lunghezza del gradiente, non la direzione. Con Adam un gradiente riscalato in modo uniforme cambia poco il passo, perché Adam divide per la media dei gradienti recenti: il clipping quindi non frena il training normale e taglia solo i picchi improvvisi, che sono quelli pericolosi. Il valore 1 è il default più usato. Alternativa scartata: nessun clipping, perché un solo batch con il gradiente esploso può rovinare i pesi e, nel tuning, far perdere una configurazione per un incidente invece che per demerito.
- *Il checkpoint si salva a ogni minimo, non alla fine:* se il training si interrompe (Mac spento, errore) resta comunque il migliore fin lì.

**Test** (`tests/test_training.py`, dati finti, senza `DATA/`): arresto anticipato calcolato a mano (loss 0,5 0,4 0,45 0,41 0,4 con patience 3: migliore all'epoca 2, arresto all'epoca 5; a parità non è un miglioramento), lr che si dimezza all'epoca giusta, gradient clipping calcolato a mano (`tests/test_train.py`: un peso solo con gradiente -5; con SGD e lr 1 il peso passa da -10 a -5 senza clipping e a -9 con clipping a 1, resta -5 con clipping a 10), errori chiari, e il comando completo su 2 finestre finte (checkpoint dell'epoca migliore che si ricarica, curve e riepilogo salvati).

**Risultati:** da aggiungere dopo la run sul train filtrato e la nuova validation.

## Tuning con la ricerca casuale

```bash
python -m src.main tune                        # piano in tuning.yaml; rilanciandolo riprende dalle run mancanti
```

**Cosa fa** (`src/training/tuning.py` per piano, estrazione e scelta; `src/training/tuning_run.py` per le run):
1. legge il piano `tuning.yaml`, scritto prima di lanciare, ed estrae **36 configurazioni casuali** con un seed fisso (`sampling_seed`), quindi sempre le stesse;
2. allena ognuna con il seed di `config.yaml` e lo stesso training di `train` (stesso budget: al massimo 50 epoche, arresto dopo 6 senza miglioramento, lr che cala);
3. sul checkpoint migliore calcola le metriche in **scala originale** sulla sola **validation** (`src/evaluation/metrics.py`); id, ood-s e ood-t non si toccano;
4. le **5 migliori** per pinball medio sui 3 indici si rilanciano con i seed 1 e 2 (10 run): vince la **media dei 3 seed** più bassa;
5. scrive `results/tuning/configurazioni.md` e `.csv` (tutte le configurazioni, dalla migliore, metriche per indice nel CSV) e `results/tuning/vincitore.md` (le 5 migliori con media, minimo, massimo e spread tra i seed, il vincitore, i parametri sul bordo dello spazio).
Checkpoint in `checkpoints/tuning/`, previsioni in `predictions/tuning/`, curve in `results/tuning/training/<run>/`.

**Spazio di ricerca** (`tuning.yaml`):

| Iperparametro | Come si estrae | Perché |
|---|---|---|
| `train.lr` | log-uniforme tra 0,0001 e 0,01 | l'effetto del lr è moltiplicativo; 0,001 (default di Adam e dei notebook del corso) sta al centro; sopra 0,01 le reti ricorrenti rischiano gradienti che esplodono |
| `model.cell` | GRU, LSTM, RNN, **12 volte ciascuna** (bilanciata) | le tre celle del corso, confrontate con lo stesso numero di prove |
| `model.hidden_size` | 32, 64 o 128 | intorno al valore della prima run (64) |
| `model.dropout` | uniforme tra 0 e 0,4 | da 0 (nessun dropout: dice se serve) a una regolarizzazione forte |
| `model.num_layers` | 1 o 2 | rete ricorrente profonda sì o no |
| `model.bidirectional_future` | sì o no | lettura del futuro anche all'indietro (il meteo futuro è tutto noto in input) |

**Perché così.**
- *Ricerca casuale invece di griglia o di un iperparametro alla volta:* a parità di run prova molti più valori degli iperparametri che contano di più (Bergstra e Bengio, 2012) e vede le loro interazioni. Una griglia completa con 6 iperparametri sarebbe di centinaia di run; un iperparametro alla volta (come i notebook del corso su un solo asse) non vede le interazioni. Alternativa scartata anche l'ottimizzazione bayesiana: con poche decine di run il vantaggio è piccolo e non è nel corso.
- *36 configurazioni:* la probabilità che almeno una cada nel 5% migliore dello spazio è 1 − 0,95³⁶ ≈ 84% (71% con 24, 46% con 12).
- *Le 5 migliori con 3 seed e scelta sulla media:* con 36 configurazioni una può essere prima per un seed fortunato. La media sui seed la smaschera, e lo spread misura il rumore tra seed (regola del progetto: una differenza più piccola del rumore non è un miglioramento).
- *Scelta sul pinball in scala originale:* è la stessa grandezza che il modello minimizza nel training (pinball media sui quantili, come confermato dai docenti) ma nella scala delle metriche ufficiali; la loss normalizzata pesa gli indici in modo diverso. CRPS, MASE e coverage sono in tabella per controllo. Le metriche sono quelle di `metrics.py` dei docenti; la MASE sulla validation è il MAE diviso per quello della persistenza sulla stessa validation, quindi ordina le configurazioni come il MAE.
- *Stesso budget del training finale:* ogni configurazione arriva al suo minimo e il checkpoint del vincitore è già il modello finale. Un budget ridotto premierebbe chi impara in fretta, non chi arriva più in basso.
- *Ripresa:* ogni run scrive il suo risultato in `results/tuning/run/<run>.json`; rilanciando `tune` quelle già fatte si saltano. Piano, config e contenuto di `splits/validation.json` sono salvati con un'impronta in `results/tuning/piano.json`: se cambiano (per esempio con una validation nuova), il comando si ferma invece di mescolare run non confrontabili.
- *Parametri sul bordo:* se il vincitore sta nel primo o nell'ultimo 5% di un intervallo (o sul valore estremo di una lista di almeno 3), `vincitore.md` lo segnala: il migliore potrebbe essere oltre, ed è un limite da scrivere.

**Test** (`tests/test_tuning.py`, dati finti, senza `DATA/`): valori estratti calcolati a mano (log-uniforme tra 1e-4 e 1e-2 al punto medio = 1e-3), configurazioni ripetibili e bilanciate (12 per cella nel piano della repo), errori chiari sul piano, vincitore sulla media dei seed e non sulla run fortunata (0,28 0,34 0,34 contro 0,31 0,30 0,32), parametri sul bordo, e il comando completo su 2 finestre finte con ripresa e piano cambiato.

**Risultati:** da aggiungere dopo le run sul train filtrato e la nuova validation.

## Checkpoint e valutazione

```bash
python -m src.main evaluate --checkpoint checkpoints/run1.pt        # solo validation: tabella comparativa
python -m src.main evaluate --checkpoint checkpoints/final.pt --splits validation id ood-s ood-t   # modello finale
```

**Formato del checkpoint** (`src/models/checkpoint.py`): un solo file `.pt` scritto con `save_checkpoint(path, model, cfg, epoch, val_loss)`, che contiene i pesi, la sezione `model` della config usata, i quantili, l'epoca (la migliore sulla validation) e la loss di validation. `load_checkpoint` ricostruisce la rete **dalla config salvata nel file**, non da `config.yaml`: durante il tuning la config cambia a ogni run, e con pesi e forma scollegati si caricherebbe un modello diverso da quello allenato. Si ferma con un messaggio chiaro se il file manca, non ha le chiavi attese (per esempio un semplice `torch.save(model.state_dict())`), ha un formato diverso o i pesi non entrano nella rete.

**Cosa fa `evaluate`:**
1. salva le previsioni in scala originale in `predictions/<nome del file>/<insieme>.npz` (formato di [formato-previsioni.md](formato-previsioni.md)); un nome uguale a quello di una baseline si rifiuta;
2. riscrive `results/checkpoint.md` e `results/checkpoint.csv`: una riga per indice per ogni modello con previsioni sulla validation (baseline, prima run e checkpoint già valutati), per validation intera, val-zone e val-cubi, con le sette metriche di [metriche.md](metriche.md).

**Scelta: la tabella sta solo sulla validation.** La tabella serve a scegliere (iperparametri, modello principale o variante), e la regola del progetto è scegliere solo sulla validation ricavata da train. Per questo il default di `--splits` è `validation`. id, ood-s e ood-t si calcolano solo se chiesti, per il modello finale: le previsioni si salvano e le metriche si stampano, ma non entrano nella tabella di scelta. Alternativa scartata: id, ood-s e ood-t nella stessa tabella, che spinge a scegliere il checkpoint che va meglio sul test e gonfia i numeri finali.

La differenza tra due checkpoint si legge con la regola delle stesse finestre di [baseline.md](baseline.md), non solo dai numeri della tabella.

**Test:** `tests/test_checkpoints.py` (dati finti, senza `DATA/`): ricostruzione dello stesso modello da un checkpoint con una config diversa da quella di default (LSTM bidirezionale a 2 strati, previsioni identiche), errori chiari, previsioni salvate nel formato comune e tabella calcolata a mano (MAE 0,1 / 0,3 / 0,2 su val-zone, val-cubi e validation).

## Ensemble dei seed (fusione tardiva)

```bash
python -m src.main ensemble --modelli tuning/<vincitore>-seed42 tuning/<vincitore>-seed1 tuning/<vincitore>-seed2 --nome ensemble
python -m src.main errori ensemble --riferimento tuning/<vincitore>-seed42   # confronto appaiato sulla validation
```

**Cosa fa** (`src/evaluation/ensemble.py`): media, elemento per elemento, delle previsioni salvate di più modelli sugli stessi insiemi (`predictions/<membro>/<insieme>.npz`), salvata in `predictions/<nome>/`. Si ferma se i membri non hanno le stesse finestre nello stesso ordine. I quantili restano ordinati, perché la media di quantili ordinati è ordinata.

**Perché.** È la fusione tardiva della lezione 09 (p = α·pA + (1−α)·pB, con pesi uguali): reti uguali con seed diversi sbagliano in modo in parte indipendente, quindi la media ha di solito errore più basso e quantili più stabili. Il tuning allena già il vincitore con 3 seed, quindi non serve nessun training in più. La slide avverte che il miglioramento non è garantito: si accetta solo se il confronto appaiato sulla validation lo conferma.

**Cosa non è.** La media dei quantili non è la distribuzione della miscela delle 3 reti. La miscela (scegliere a caso una delle 3 reti e prendere la sua previsione) ha quantili diversi: se le reti sono d'accordo sulla forma ma spostate tra loro, la miscela ha code più larghe, perché somma l'incertezza di ogni rete al disaccordo tra le reti. La media dei quantili (in letteratura "media alla Vincent", o Vincentizzazione) tiene invece la forma media dei membri: con 3 intervalli larghi 0,2 e spostati tra loro, il risultato è ancora largo 0,2. Quindi l'ensemble è una **combinazione di previsioni quantiliche**, valutata con le stesse metriche dei membri, non la ricostruzione della distribuzione complessiva. È uno dei motivi per cui l'intervallo dell'ensemble resta stretto (coverage 74% sulla validation) e serve la calibrazione della sezione più sotto. Si è scelta la media dei quantili perché è semplice, mantiene i quantili ordinati senza calcoli in più e si giudica con la regola delle stesse finestre: sulla validation migliora la pinball del singolo seed (0,0128 contro 0,0132, `results/tuning/`).

**Test** (`tests/test_ensemble.py`): media calcolata a mano (spostamenti 0, +0,3 e −0,6 danno −0,1; q0.1 0,20 e 0,30 danno 0,25), finestre diverse e un solo membro che si fermano, comando che salva solo gli insiemi in comune.

## Fusione e coppie di celle: prova con 10 seed e tuning delle 9 coppie

L'ablazione con 3 seed (sezione "Ablazioni" più sotto) lasciava un dubbio: la fusione per concatenazione (`model.fusion=concat`) sembrava un po' meglio su val-cubi, ma con un guadagno grande quanto lo spread tra i seed. Per chiuderlo abbiamo fatto due prove, solo sulla validation, con una regola di decisione fissata **prima** delle run.

**Regola di decisione.** Si cambia il modello finale solo se valgono tutte e tre:
1. sulla media dei 10 seed la pinball di concat è più bassa di più di 2 errori standard della differenza;
2. su val-zone (6 aree mai viste) l'intervallo al 95% del confronto appaiato è tutto sotto zero per almeno 2 indici su 3;
3. su val-cubi (25 aree) non peggiora.

### Prova 1: state contro concat a parità di tutto (10 seed)

Stessi iperparametri di config-22 (GRU per storia e futuro), cambia solo `model.fusion`. Seed 42, 1, 2 (le run di config-22 e dell'ablazione `abl-fusione-concat`) più i seed da 3 a 9 per ciascuna fusione.

```bash
P="--set model.cell=gru --set train.lr=0.001 --set model.hidden_size=128 --set model.dropout=0.17 --set model.num_layers=2 --set model.bidirectional_future=true"
python -m src.main $P --set model.fusion=state  --set seed=3 train --nome fus-state-seed3    # seed da 3 a 9
python -m src.main $P --set model.fusion=concat --set seed=3 train --nome fus-concat-seed3   # seed da 3 a 9
python -m src.main evaluate --checkpoint checkpoints/fus-state-seed3.pt                      # per ogni run
python -m src.main ensemble --modelli config-22-seed42 config-22-seed1 config-22-seed2 fus-state-seed3 ... fus-state-seed9 --nome ens-fusione-state-10seed
python -m src.main ensemble --modelli abl-fusione-concat-seed42 abl-fusione-concat-seed1 abl-fusione-concat-seed2 fus-concat-seed3 ... fus-concat-seed9 --nome ens-fusione-concat-10seed
python -m src.main errori ens-fusione-concat-10seed --riferimento ens-fusione-state-10seed
```

Pinball media dei 3 indici sulla validation, per singola rete: state 0,013155 (dev. std 0,000063), concat 0,013051 (dev. std 0,000071). Differenza -0,000105, più grande di 2 errori standard (0,000060): **la condizione 1 vale.**

Differenza appaiata del CRPS, concat meno state (ensemble dei 10 seed, bootstrap sulle tile al 95%, [results/errori/ens-fusione-concat-10seed.md](../results/errori/ens-fusione-concat-10seed.md)):

| Insieme | NDVI | GNDVI | EVI |
|---|---|---|---|
| val-zone (6 aree) | +0,0002 [-0,0002, +0,0004] | +0,0001 [-0,0003, +0,0003] | -0,0001 [-0,0004, +0,0001] |
| val-cubi (25 aree) | -0,0003 [-0,0004, -0,0002] | -0,0004 [-0,0006, -0,0003] | -0,0003 [-0,0004, -0,0001] |

Su val-cubi concat è meglio in tutti e 3 gli indici; su val-zone tutti gli intervalli contengono lo zero: **la condizione 2 non vale.**

### Prova 2: tuning delle 9 coppie di celle con concat

Il piano `tuning-coppie-ricorrenti.yaml` prova tutte le 9 coppie ordinate di GRU, LSTM e RNN (prima cella sulla storia, seconda sul futuro), con `fusion: concat` e lo stesso spazio di iperparametri del tuning originale. Ogni coppia riceve gli stessi 12 campioni di iperparametri (108 configurazioni con seed 42), le 5 migliori si ripetono con i seed 1 e 2 e vince la media più bassa di pinball. I due rami hanno la stessa dimensione dello stato e lo stesso numero di strati. Con fusione `state` e una LSTM sul futuro, la LSTM riceve `h` (e `c` se anche la storia è una LSTM, altrimenti `c` parte da zero).

```bash
python -m src.main --set device=cuda tune --piano tuning-coppie-ricorrenti.yaml --nome tuning-coppie-ricorrenti-concat
```

Per dividere le run iniziali tra due computer (stesso piano, stessi dati, stesso ambiente) si aggiunge `--intervallo 1 54` su uno e `--intervallo 55 108` sull'altro: ogni intervallo ha 6 configurazioni per coppia. Poi si riuniscono i JSON in `results/tuning-coppie-ricorrenti-concat/run/` (con checkpoint e previsioni con i nomi originali) e si rilancia il comando completo, che salta le run già fatte. Noi abbiamo fatto 1-54 sul Mac di Maria (CPU) e 55-108 sul PC di Dario (GPU).

Tabelle complete in [results/tuning-coppie-ricorrenti-concat/](../results/tuning-coppie-ricorrenti-concat/vincitore.md). Migliore configurazione di ogni coppia (pinball media dei 3 indici sulla validation, seed 42):

| Coppia | GRU/LSTM | GRU/GRU | GRU/RNN | LSTM/LSTM | LSTM/GRU | LSTM/RNN | RNN/GRU | RNN/RNN | RNN/LSTM |
|---|---|---|---|---|---|---|---|---|---|
| Pinball | 0,0130 | 0,0131 | 0,0131 | 0,0131 | 0,0132 | 0,0133 | 0,0134 | 0,0134 | 0,0135 |

Vince **config-074**: GRU/LSTM, lr 0,00235, 128 unità, 2 strati, futuro bidirezionale, dropout 0,275, pinball 0,0130 di media sui 3 seed (config-22 nel suo tuning: 0,0132). Le coppie con GRU o LSTM sono tutte tra 0,0130 e 0,0132, dentro il rumore tra seed; solo la RNN semplice è chiaramente peggio.

Confronto con il modello finale, ensemble dei 3 seed senza calibrazione:

```bash
python -m src.main ensemble --modelli tuning-coppie-ricorrenti-concat/config-074-seed42 tuning-coppie-ricorrenti-concat/config-074-seed1 tuning-coppie-ricorrenti-concat/config-074-seed2 --nome ens-coppie-concat
python -m src.main errori ens-coppie-concat --riferimento ens-finale
```

| Ensemble | Pinball | CRPS | MASE | Coverage |
|---|---:|---:|---:|---:|
| ens-finale (config-22, state) | 0,0128 | 0,0230 | 0,652 | 74,0% |
| ens-coppie-concat (config-074) | 0,0125 | 0,0226 | 0,643 | 75,5% |

Differenza appaiata del CRPS, config-074 meno ens-finale ([results/errori/ens-coppie-concat.md](../results/errori/ens-coppie-concat.md)):

| Insieme | NDVI | GNDVI | EVI |
|---|---|---|---|
| val-zone (6 aree) | -0,0001 [-0,0010, +0,0005] | -0,0002 [-0,0006, +0,0001] | -0,0003 [-0,0011, +0,0001] |
| val-cubi (25 aree) | -0,0005 [-0,0007, -0,0002] | -0,0008 [-0,0011, -0,0006] | -0,0004 [-0,0007, -0,0001] |

Stesso quadro della prova 1: meglio sulle aree già viste, sulle aree mai viste le stime sono di poco a favore di concat ma tutti gli intervalli contengono lo zero.

### Decisione: resta config-22 con fusione state

La condizione 2 non vale in nessuna delle due prove, quindi per la regola fissata prima **il modello finale non cambia**. Il motivo di fondo: lo split nascosto dei docenti e ood-s sono aree nuove, e la sola parte della validation che li imita è val-zone, dove né la fusione né la coppia di celle danno un vantaggio dimostrato. In più il vincitore delle coppie viene da un tuning 3 volte più grande (108 configurazioni contro 36), quindi una parte del suo vantaggio sulla validation è la fortuna della selezione.

**Cosa non abbiamo provato.** Le 6 coppie miste con fusione `state` (il piano si fa cambiando `fusion` in `tuning-coppie-ricorrenti.yaml`; circa 11 ore sulla GPU). Non le abbiamo lanciate perché le due prove separate dicono che sulle aree mai viste né la fusione né la coppia di celle cambiano il risultato: non è dimostrato che non servano, ma il guadagno atteso è basso.

**Limiti.** val-zone ha solo 6 aree, quindi gli intervalli sono larghi: "nessun vantaggio dimostrato" non vuol dire "modelli equivalenti". Run della stessa configurazione su GPU e su CPU non sono identiche: config-22 riallenata sul PC di Dario dà un ensemble diverso da quello di `checkpoints/finale` (differenza media delle previsioni 0,01). I confronti di questa sezione usano come riferimento le previsioni del modello finale (`ens-finale`).

## Varianti dell'architettura (TCN, cross-attention, ramo convoluzionale)

Tre opzioni della sezione `model`, spente di default: la rete base (GRU sulla storia e GRU sul futuro) resta quella del tuning. Ogni variante, come l'MLP più sotto, ha **lo stesso tuning della base** (stesso `tuning.yaml`, 46 run), in una cartella sua, così nessun modello ha più tentativi degli altri. I vincitori si confrontano poi sulla validation con il confronto appaiato (`errori`).

```bash
python -m src.main --set model.history_encoder=tcn tune --nome tuning-tcn
python -m src.main --set model.attention=true tune --nome tuning-attenzione
python -m src.main --set model.fcn_history=true tune --nome tuning-fcn
python -m src.main --set model.type=mlp tune --nome tuning-mlp
```

`--set` è un'opzione generale del programma: va sempre **prima** del comando (`tune`, `train`, ...).

Risultati di ogni tuning (tutte le run con le metriche, classifica e vincitore) in `results/tuning-tcn/`, `results/tuning-attenzione/`, `results/tuning-fcn/` e `results/tuning-mlp/`; le singole run in `run/`. Vincitori, pinball media sui 3 seed: GRU base config-22 0,0132, ramo convoluzionale (FCN) 0,0132, attenzione 0,0132, TCN 0,0134, MLP 0,0137 (config-21). Confronti appaiati contro `ens-base` in `results/errori/ens-<variante>.md`. Rilanciare il comando con le run già presenti in `run/` rifà solo le tabelle, senza allenare.

| Opzione | Cosa cambia | Lezione |
|---|---|---|
| `history_encoder: tcn` | la storia la legge una rete convoluzionale temporale invece della GRU: 6 blocchi residui con due convoluzioni causali (kernel 3), dilatazione 1, 2, 4, ..., 32. Campo ricettivo 253 giorni, più della storia più lunga (126). Lo stato all'ultimo giorno vero, passato da un `Linear` e da `tanh`, diventa lo stato iniziale della GRU del futuro | 06 (TCN) |
| `attention: true` | nel giorno di ogni target, l'uscita del futuro fa da query su tutte le uscite giornaliere della storia: pesi = softmax(q kᵀ/√H), giorni di padding con peso 0; la media pesata entra nella testa | 09 (cross-attention) |
| `fcn_history: true` | in parallelo alla rete sulla storia, 3 convoluzioni 1D (kernel 8, 5, 3, come GRU-FCN) e media sui giorni veri; il riassunto entra nella testa | 06 (GRU-FCN) |

**MLP non ricorrente** (`--set model.type=mlp`, classe `MLPQuantileModel`): il gradino tra la quantile regression e la rete ricorrente. Per ogni step legge 56 numeri di lunghezza fissa: i 3 indici degli ultimi 3 passaggi clear-sky, l'orizzonte in giorni, la riga del futuro nel giorno del target e la media del futuro fino al target. Ha strati nascosti Linear, ReLU e Dropout (`num_layers`, `hidden_size`, `dropout`), con lo stesso residuo sulla persistenza e gli stessi quantili ordinati. Rispetto alla quantile regression aggiunge la non linearità, rispetto alla rete ricorrente toglie la lettura giorno per giorno: così si misura quanto conta ciascuna delle due cose.

**Tuning di una variante.** Ogni variante ha il suo tuning, con lo stesso piano della base e in una cartella a parte: `python -m src.main --set <opzione della variante> tune --nome tuning-<variante>`. Così ogni modello è confrontato con i suoi iperparametri migliori, con lo stesso numero di tentativi.

**Perché queste tre.** La GRU riassume 11-126 giorni in un solo stato finale, e i giorni lontani si perdono (lo stesso limite dell'encoder-decoder che l'attenzione risolve nella lezione 09). L'attenzione lascia scegliere i giorni utili, la TCN vede tutta la storia in parallelo senza passare per 126 passi ricorrenti, il ramo convoluzionale aggiunge forme locali (salite e cali dell'indice) che la GRU vede male.

**Cosa non cambia.** Residuo sulla persistenza e quantili ordinati restano; l'ultimo strato della testa parte da zero, quindi anche le varianti non allenate prevedono la persistenza. Le chiavi hanno un default in `build_model`: i checkpoint e il piano del tuning salvati prima restano validi.

**Padding.** La TCN è causale (zeri solo a sinistra), quindi il padding in coda non cambia l'ultimo giorno vero. Il ramo convoluzionale rimette a 0 i giorni di padding dopo ogni strato e fa la media solo sui giorni veri. Niente batch normalization, che mescolerebbe giorni veri e padding.

**Test** (`tests/test_models.py`): attenzione calcolata a mano (punteggi ln 4 e 0 danno pesi 4/5 e 1/5, padding a 0), pesi che sommano a 1, TCN causale (cambiare il giorno 6 non cambia i giorni 0-5), padding causale a mano, media del ramo convoluzionale a mano ([2, 4, padding] dà 3), e per ogni variante forma, ordine dei quantili, persistenza da non allenata, padding che non cambia la previsione e gradienti finiti.

## Ablazioni: senza residuo, senza orizzonte, fusione per concatenazione

Tre opzioni che tolgono o cambiano una scelta della rete base, per misurare quanto conta. Si allenano con gli iperparametri del vincitore del tuning e i suoi 3 seed (si toglie un pezzo e il resto resta uguale), e si confrontano con il vincitore con `errori`.

| Opzione | Cosa toglie o cambia | Domanda a cui risponde |
|---|---|---|
| `model.residual=false` | la rete prevede il valore, non la variazione sull'ultimo osservato | quanto vale il residuo sulla persistenza? |
| `model.horizon_input=false` | la testa non riceve i giorni dall'ultimo passaggio al target | serve dire alla rete quanto è lontano il target? |
| `model.fusion=concat` | fusione intermedia "classica": il futuro parte da uno stato nullo e lo stato finale della storia si concatena all'uscita del futuro prima della testa | meglio passare lo stato (encoder-decoder) o concatenare i due rami? |

Senza residuo, la rete non allenata prevede 0, cioè la media dei target normalizzati, invece della persistenza.

### Risultati delle ablazioni

```bash
python -m src.main ablazioni      # legge predictions/ens-base, ens-abl-* e le loro run; scrive results/ablazioni/
```

Le 9 run (3 ablazioni x seed 42, 1 e 2, iperparametri di config-22) le ha fatte Dario l'11 dic, con i comandi qui sotto; il comando `ablazioni` non allena niente e legge le previsioni salvate. Il riferimento è `ens-base`, l'ensemble dei 3 seed di config-22 **senza calibrazione** (come le ablazioni: la calibrazione è solo del modello finale). Solo validation, perché le ablazioni servono a capire cosa conta e non a scegliere. Per rifare le run (valgono le tre opzioni della tabella sopra, una per volta):

```bash
P="--set model.cell=gru --set train.lr=0.001 --set model.hidden_size=128 --set model.dropout=0.17 --set model.num_layers=2 --set model.bidirectional_future=true"
python -m src.main $P --set model.residual=false --set seed=42 train --nome abl-senza-residuo-seed42   # e seed 1, 2
python -m src.main evaluate --checkpoint checkpoints/abl-senza-residuo-seed42.pt
python -m src.main ensemble --modelli abl-senza-residuo-seed42 abl-senza-residuo-seed1 abl-senza-residuo-seed2 --nome ens-abl-senza-residuo
```

Lo stesso con `model.horizon_input=false` (`abl-senza-orizzonte`) e `model.fusion=concat` (`abl-fusione-concat`); `ens-base` è l'ensemble di `tuning/config-22-seed42`, `-seed1` e `-seed2`. Tabelle complete in [results/ablazioni/ablazioni.md](../results/ablazioni/ablazioni.md).

| Ensemble | Pinball media 3 indici | Pinball media dei 3 seed (spread) | CRPS media | MASE media | Coverage media |
|---|---:|---:|---:|---:|---:|
| ens-base | 0,0128 | 0,0132 (0,0000) | 0,0230 | 0,652 | 74,0% |
| senza residuo | 0,0128 | 0,0131 (0,0001) | 0,0230 | 0,656 | 78,6% |
| senza orizzonte | 0,0127 | 0,0131 (0,0000) | 0,0228 | 0,649 | 75,7% |
| fusione per concatenazione | 0,0126 | 0,0130 (0,0002) | 0,0227 | 0,646 | 75,4% |

Come si legge, con la differenza appaiata sulle tile (intervallo al 95% del bootstrap, ablazione meno base, negativa = migliore):

- **Senza residuo: non migliora e su val-cubi peggiora.** CRPS +0,0006 / +0,0003 / +0,0003 su NDVI, GNDVI, EVI, con intervalli tutti sopra 0; su val-zone l'intervallo contiene 0. La coverage più alta (78,6% contro 74,0%) viene da intervalli più larghi (ampiezza 0,112 contro 0,101), non da previsioni migliori. Il residuo sulla persistenza resta.
- **Senza orizzonte: nessuna differenza misurabile.** CRPS tra -0,0004 e +0,0001, con gli intervalli che contengono 0 o lo toccano. L'orizzonte in giorni non si può dire utile né inutile con questi dati.
- **Fusione per concatenazione: forse meglio, al limite.** Su val-cubi CRPS -0,0002 / -0,0004 / -0,0002 con intervalli che arrivano a 0; su val-zone gli intervalli contengono 0. Il guadagno in pinball (0,0002) è grande quanto lo spread tra i seed (0,0002), quindi per la regola del progetto non è un miglioramento. Non si cambia il modello finale (già scelto e congelato). La verifica con 10 seed e il tuning delle 9 coppie di celle (sezione "Fusione e coppie di celle" più sopra) confermano la scelta: concat è meglio sulle aree già viste, ma senza vantaggio dimostrato su quelle mai viste.

**Limiti.** Solo validation; val-zone ha 6 tile e val-cubi 25, quindi gli intervalli su val-zone sono larghi. Le ablazioni non sono calibrate, quindi la coverage non è confrontabile con quella del modello finale (80,8% / 81,3% / 81,0%).

**Controlli aggiunti con le ablazioni:** quantili strettamente tra 0 e 1 e tutti diversi, `horizon_scale_days` positivo, e un batch con un numero di colonne o di target sbagliato si ferma con un messaggio chiaro.

## Ensemble di architetture diverse (ensemble misto)

Gli ensemble delle sezioni precedenti mediano reti uguali con seed diversi. Qui la domanda è un'altra: mediando **architetture diverse**, che sbagliano in modi diversi, si guadagna di più? Prova fatta solo sulla validation, con la stessa regola di decisione della sezione "Fusione e coppie di celle", fissata **prima** delle run, e con il riferimento allo **stesso numero di reti** (un ensemble di 18 reti contro uno di 3 vincerebbe solo per il numero).

**I due ensemble** (media semplice dei quantili, pesi uguali, comando `ensemble`):

- **B, tutti i vincitori (18 reti):** il vincitore di ogni famiglia con i seed 42, 1 e 2: GRU base, ramo convoluzionale e attenzione (config-22 nei rispettivi tuning), TCN (config-22 di `tuning-tcn`), MLP (config-21 di `tuning-mlp`), coppia GRU/LSTM con concat (config-074). Riferimento: config-22 con 18 seed (`ens18-base`: seed 42, 1-17).
- **A, le 9 coppie di celle (9 reti):** il vincitore di ogni coppia storia/futuro del tuning con concat, seed 42 (config-073, 074, 075, 076, 077, 078, 080, 081 e 025 per RNN/GRU). Riferimento: config-22 con 9 seed (`ens9-base`).

```bash
python -m src.main ensemble --modelli <membri di B> --nome ens-vincitori-18-pc
python -m src.main ensemble --modelli prova-base-seed42 prova-base-seed1 ... prova-base-seed17 --nome ens18-base
python -m src.main errori ens-vincitori-18-pc --riferimento ens18-base
python -m src.main errori ens-coppie-9 --riferimento ens9-base
```

Pinball, CRPS e coverage medi dei 3 indici sulla validation (11.344 finestre, senza calibrazione; si rifanno dalle previsioni con `python -m src.main metriche <nome>`, e CRPS e coverage tornano con la media delle tabelle "Per step" dei report qui sotto):

| Ensemble | Reti | Pinball | CRPS | Coverage |
|---|---:|---:|---:|---:|
| config-22 (`ens18-base`) | 18 | 0,01256 | 0,02260 | 77,7% |
| B: tutti i vincitori | 18 | 0,01241 | 0,02237 | 79,0% |
| config-22 (`ens9-base`) | 9 | 0,01258 | 0,02265 | 77,5% |
| A: le 9 coppie | 9 | 0,01238 | 0,02231 | 77,1% |

Differenza appaiata del CRPS, ensemble misto meno config-22 con lo stesso numero di reti (bootstrap sulle tile al 95%, [results/errori/ens-vincitori-18-pc.md](../results/errori/ens-vincitori-18-pc.md) e [results/errori/ens-coppie-9.md](../results/errori/ens-coppie-9.md)):

| Ensemble | Insieme | NDVI | GNDVI | EVI |
|---|---|---|---|---|
| B | val-zone (6 aree) | -0,0002 [-0,0006, +0,0001] | -0,0002 [-0,0004, -0,0000] | -0,0002 [-0,0006, +0,0000] |
| B | val-cubi (25 aree) | -0,0002 [-0,0003, -0,0002] | -0,0003 [-0,0004, -0,0002] | -0,0002 [-0,0003, -0,0001] |
| A | val-zone (6 aree) | -0,0001 [-0,0004, +0,0002] | -0,0002 [-0,0004, -0,0001] | +0,0000 [-0,0004, +0,0005] |
| A | val-cubi (25 aree) | -0,0006 [-0,0008, -0,0005] | -0,0008 [-0,0009, -0,0006] | -0,0005 [-0,0006, -0,0003] |

**Esito: il modello finale non cambia.** Per entrambi la pinball è più bassa di circa l'1% (condizione 1) e val-cubi migliora su tutti e 3 gli indici (condizione 3), ma su val-zone l'intervallo è tutto sotto zero solo per GNDVI, 1 indice su 3 (condizione 2). È lo stesso schema della concatenazione: guadagno sulle aree già viste, nessun vantaggio dimostrato su quelle nuove, che sono quelle di ood-s e del test nascosto.

**Cosa ne ricaviamo.**
- *Più seed della stessa rete non bastano:* config-22 con 10 e con 18 seed dà la stessa pinball (0,01256, [results/errori/ens10-base.md](../results/errori/ens10-base.md) e [ens18-base.md](../results/errori/ens18-base.md)). Oltre circa 10 seed le reti sbagliano allo stesso modo e la media non cancella più niente; architetture diverse scendono ancora un po' perché i loro errori sono meno correlati.
- *Un ensemble non può fare peggio della media dei suoi membri:* pinball, MAE e CRPS sono convessi nella previsione, quindi su ogni finestra la loss della media dei quantili è al massimo la media delle loss dei membri (disuguaglianza di Jensen). Può invece fare peggio del membro migliore, se i membri sbagliano allo stesso modo o se uno è molto peggiore degli altri.
- *Macchina:* B rifatto sul PC di Dario (GPU, `ens-vincitori-18-pc`) e sul Mac di Maria (CPU, [ens-vincitori-18.md](../results/errori/ens-vincitori-18.md)) dà la stessa pinball (0,01241): cambiare macchina equivale a cambiare seed.

**Limiti.** La regola è conservativa: val-zone ha solo 6 aree, quindi chiedere l'intervallo sotto zero in 2 indici su 3 ha poca potenza, e un modello davvero un po' migliore può non superarla. Lo si vede dal primo confronto di B, contro config-22 a 10 seed, che su val-zone passava in 3 indici su 3. "Nessun vantaggio dimostrato" non vuol dire "nessun vantaggio": l'ensemble misto resta uno sviluppo possibile. Non l'abbiamo adottato anche per il costo: 6 volte le reti, un nuovo codice per un ensemble di configurazioni diverse (`finale.yaml` e `predict` gestiscono una sola configurazione con più seed), una nuova calibrazione e la rivalutazione sui test, il giorno del freeze. Le previsioni dei membri sono fuori dalla repo (cartella `predictions/`, non versionata).

## Calibrazione degli intervalli sulle aree escluse dal filtro

**Problema.** Il modello finale (ensemble dei 3 seed di config-22) ha intervalli 0.1-0.9 troppo stretti: coverage circa 74% sulla validation e 64-71% sui test, contro l'80% atteso. La calibrazione tarata su val-zone non passa il criterio della regola 2 (peggiora il CRPS su val-cubi, `results/calibrazione/calibrazione.md`).

**Causa principale.** La validation viene dal train filtrato (aree con almeno il 60% di terreno coltivato), i test no: sui test l'indice è più rumoroso e gli errori più grandi di quelli che il modello ha visto. Lo conferma la coverage più bassa su tutti e tre i test.

**Idea.** Le aree di train **escluse** dal filtro non servono né ad allenare né a scegliere il modello e, come i test, non sono filtrate. Sono il posto giusto per tarare gli intervalli senza usare i test. Le previsioni del modello non cambiano: la calibrazione sposta solo i quantili attorno alla mediana, q' = mediana + f × (q − mediana), quindi MAE e MASE restano uguali e i quantili restano in ordine.

**Criterio, fissato prima di calcolare i numeri.**
1. Le aree escluse, in ordine alfabetico, si dividono a pettine: metà A (posizioni pari) e metà B (dispari). I nomi delle tile seguono la griglia UTM, quindi le due metà coprono le stesse zone d'Europa.
2. Su A si cerca il fattore per step e indice che porta la coverage all'80%.
3. Per ogni indice il fattore si adotta solo se su B il CRPS migliora: differenza appaiata (dopo − prima) con l'intervallo bootstrap al 95% sulle tile tutto sotto lo 0. Dove non passa, il fattore resta 1.
4. Validation, id, ood-s e ood-t sono solo descrittivi.

**Onestà.** L'idea è nata dopo aver visto la coverage sui test (l'11 dicembre, valutazione finale). Il problema era però già visibile prima, su val-zone (67,8%), e i test non entrano nella decisione: il fattore si tara e si verifica solo sulle aree escluse. È comunque un limite del protocollo: la procedura ideale avrebbe deciso la calibrazione guardando solo la validation. Per questo i risultati si mostrano **prima e dopo** la calibrazione: `results/finale/metriche.md` (comando `finale`) ha la riga `ens-finale` (senza calibrazione) accanto a `ens-finale-calibrato`, e la tabella 2 di `results/calibrazione/escluse.md` ha coverage e CRPS prima e dopo per ogni insieme.

**Le due code separate.** La coverage dice solo quanti target cadono dentro l'intervallo q0.1-q0.9. Un'uscita all'80% può nascondere code sbilanciate, per esempio 2% sotto q0.1 e 18% sopra q0.9. Il comando `grafici` scrive in `results/grafici/coverage-per-insieme.csv` anche le colonne `sotto` (quota di target sotto q0.1) e `sopra` (quota sopra q0.9), attese 10% ciascuna, calcolate da `tail_rates` in `src/evaluation/metrics.py` sugli stessi item delle metriche dei docenti (coverage = 1 − sotto − sopra, verificato in `tests/test_metrics.py`). La calibrazione allarga entrambe le code dello stesso fattore, quindi non corregge uno sbilanciamento tra le due: per questo si controllano. Sul modello finale (`ens-finale-calibrato`) la validation è bilanciata: sotto 9,4-10,7%, sopra 8,0-9,5%. Sui test le due code sono entrambe sopra il 10%, ma la coda bassa pesa di più, soprattutto su ood-t (sotto 14,0-16,6%, sopra 10,9-12,4%): negli anni nuovi l'indice scende sotto la previsione più spesso di quanto salga sopra. È un'osservazione sui test, quindi solo descrittiva: non si usa per correggere il modello.

**Comandi.**
```bash
python -m src.main evaluate --checkpoint checkpoints/tuning/config-22-seed42.pt --splits escluse   # e seed1, seed2
python -m src.main ensemble --modelli config-22-seed42 config-22-seed1 config-22-seed2 --nome ens-finale
python -m src.main calibrazione-escluse ens-finale
```
Il report va in `results/calibrazione/escluse.md` (tabella 1: fattore su A, verifica su B e decisione per indice; tabella 2: effetto su ogni insieme). I fattori adottati (1 per gli indici non calibrati) si salvano anche a precisione piena in `results/calibrazione/escluse-fattori.json`: il CSV li arrotonda a 4 cifre, mentre il comando `predict` deve applicare esattamente lo stesso fattore al test nascosto. Se almeno un indice passa, le previsioni calibrate di tutti gli insiemi vanno in `predictions/ens-finale-calibrato/`.

**Test** (`tests/test_calibration.py`, `tests/test_files.py`, `tests/test_checkpoints.py`): aree escluse = complemento della lista (A, C da A-D con lista B, D), divisione a pettine a mano, fattore su A uguale a quello calcolato a mano (0,8 / 1,6 / 2,4 per step), criterio che adotta il fattore quando B migliora e lo scarta quando i target di B sono tutti sulla mediana, differenza del bootstrap uguale al CRPS ufficiale, previsioni calibrate salvate con la mediana invariata.

## Run finale riproducibile

```bash
python -m src.main finale                                          # rifà tutto: 3 reti, ensemble, calibrazione
python -m src.main finale --da-checkpoint checkpoints/tuning       # stesso modello dai checkpoint già allenati
python -m src.main finale --confronta checkpoints/tuning           # riallena e confronta i pesi con quelli del tuning
```

**Cosa fa** (`src/training/final_run.py`, piano in `finale.yaml`, letto da `src/training/final_plan.py`):
1. per ogni seed del piano (42, 1, 2) allena una rete con gli iperparametri del vincitore del tuning (config-22: GRU, lr 0,001, hidden 128, dropout 0,17, 2 strati, futuro bidirezionale) e lo stesso training di `train`; checkpoint in `checkpoints/finale/config-22-seed<seed>.pt`, curve in `results/finale/training/`;
2. valuta ogni rete su validation, aree escluse, id, ood-s e ood-t (`predictions/finale/config-22-seed<seed>/`);
3. fa l'ensemble delle 3 reti (`predictions/ens-finale/`);
4. calibra gli intervalli sulle aree escluse con il criterio della sezione precedente (`predictions/ens-finale-calibrato/`, `results/calibrazione/escluse.md`);
5. scrive `results/finale/riepilogo.md`: per ogni rete l'epoca migliore, la loss di validation, l'impronta SHA-256 del checkpoint e, con `--confronta`, la massima differenza dei pesi con altri checkpoint degli stessi nomi.
6. calcola le previsioni della persistenza e della quantile regression se mancano (come `baseline`) e scrive `results/finale/metriche.md` e `.csv`: metriche dei docenti del modello finale accanto alle due baseline su validation, id, ood-s e ood-t, per indice e come media dei 3 indici (`index_mean_rows` in `src/evaluation/metrics.py`). È la tabella riassunta nel README.

Con `--da-checkpoint <cartella>` il passo 1 non allena: usa i checkpoint della cartella e si ferma se la rete salvata in un checkpoint è diversa da quella di `finale.yaml`. È il modo veloce per rifare le previsioni con i checkpoint versionati in `checkpoints/finale/`.

**Perché così.**
- *Un file a parte per il modello finale, non `config.yaml`:* `config.yaml` è la base del tuning e la sua impronta è salvata in `results/tuning/piano.json`; cambiarla fermerebbe un `tune` ripreso. `finale.yaml` scrive i parametri del vincitore nella stessa forma di `tuning.yaml`, e un test controlla che sia config-22.
- *Un comando che chiama i comandi singoli:* training, `evaluate`, `ensemble` e `calibrazione-escluse` restano le uniche implementazioni; `finale` li mette in fila con i nomi giusti, così non si può sbagliare l'ordine o dimenticare un insieme.
- *Il seed della calibrazione resta quello di `config.yaml` (42):* il bootstrap del criterio dipende dal seed, quindi con lo stesso seed si ottengono gli stessi fattori.
- *Riproducibilità verificata, non dichiarata:* il seed fissa Python, NumPy, PyTorch e l'ordine dei batch (`make_loader` con il seed della run, `num_workers` 0). La prova è riallenare da zero e confrontare i pesi con quelli del tuning (`--confronta`): differenza 0 vuol dire run riprodotta in modo esatto. Il test `tests/test_final.py` fa la stessa prova sui dati finti.

**Limite.** La riproduzione esatta vale sulla stessa macchina con le stesse versioni (CPU, PyTorch 2.12.1, `requirements.txt`). Su un'altra CPU o su GPU l'ordine delle somme in virgola mobile può cambiare e i pesi differire di poco, con metriche praticamente uguali: è un limite noto di PyTorch, che non garantisce risultati identici tra piattaforme diverse. Per questo i checkpoint usati per i numeri finali sono pubblicati nella release della repo con la loro impronta SHA-256.

**Risultati** (11 dicembre, Mac di Maria, CPU, PyTorch 2.12.1, `results/finale/riepilogo.md`):

| Rete | Epoca migliore | Loss di validation | SHA-256 del checkpoint (inizio) | Diff. max pesi con il tuning |
|---|---:|---:|---|---:|
| config-22-seed42 | 17 | 0,068012 | 8f83050f… | 0 |
| config-22-seed1 | 15 | 0,067781 | 426999a1… | 0 |
| config-22-seed2 | 16 | 0,068040 | ba115c44… | 0 |

- *Da zero:* `finale --confronta checkpoints/tuning` ha riallenato le 3 reti in circa 85 minuti (27, 25 e 33 minuti; la terza rallentata da uno stop del Mac). Ogni rete si ferma alla stessa epoca del tuning (23, 21 e 22 epoche). I checkpoint sono identici bit per bit a quelli del tuning (stessa impronta SHA-256), quindi lo sono anche pesi ed epoche.
- *Dai checkpoint:* `finale --da-checkpoint checkpoints/tuning` ridà previsioni calibrate identiche a quelle usate finora (differenza massima 0 su validation, aree escluse, id, ood-s e ood-t) e gli stessi fattori di calibrazione: `results/calibrazione/` non cambia.

## Grafici finali

```bash
python -m src.main grafici ens-finale-calibrato
```

Scrive in `results/grafici/` (200 dpi, versionata), dal solo file delle previsioni salvate, quindi senza `DATA/` e rifacibile da un clone pulito (`src/reporting/figures.py`):

- `coverage-per-insieme.png` e `.csv`: coverage dell'intervallo q0.1-q0.9 per indice e insieme (validation, id, ood-s, ood-t), con l'80% atteso. La barra è su tutti gli step, i punti sono i 3 step. Calcolata con `metrics.py` dei docenti. Il CSV ha anche le due code separate, `sotto` (quota di target sotto q0.1) e `sopra` (sopra q0.9), attese 10% ciascuna (sezione "Calibrazione").
- `esempi-previsione-NDVI.png`, `-GNDVI.png`, `-EVI.png`: 6 finestre della validation con mediana, fascia q0.1-q0.9, target veri e persistenza, contro i giorni dall'ultimo passaggio.

**Scelte.** Gli esempi si prendono **a caso** (seed della config) tra le finestre con i 3 target validi, non a mano: un esempio scelto perché viene bene non dice niente sul modello. Si prendono dalla validation, che è l'unico insieme che usiamo per le scelte. Il grafico non ha la storia dell'indice perché il file delle previsioni non la contiene: si ricostruirebbe solo con `DATA/`, e così il comando resta eseguibile senza dati. L'asse x è in giorni e non in step, perché i passaggi clear-sky non sono equidistanti.

**Cosa mostra la coverage.** Il modello finale è sull'80% atteso sulla validation (80,8% / 81,3% / 81,0%) e scende a 73-77% su id, ood-s e ood-t. È il limite già scritto nel README: la calibrazione è tarata sulle aree escluse, non sui test.

**Test:** `tests/test_figures.py` (dati finti): coverage calcolata a mano (target dentro e fuori da un intervallo noto), scelta delle finestre solo tra quelle con target completi, riproducibile e con errore chiaro se non bastano, e comando che scrive i 5 file.

