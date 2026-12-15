# Feature extra: Köppen, tipo di coltura e proxy E-OBS

Analisi delle feature extra, rifatta sul train filtrato: verifica quali informazioni di contesto esistono nei dati, quanto vale il clima di Köppen sulla **sola validation** (`val-zone` e `val-cubi` separate, senza mai guardare `id`, `ood-s` e `ood-t` per scegliere) e cosa provare nella variante di modello.

**Versione dei numeri:** train filtrato alle 31 aree dei docenti e validation rigenerata (`val-zone` 6 tile, `val-cubi` 25 tile), metriche ufficiali `metrics.py` dei docenti e quantile regression lineare stimata in modo esatto con la programmazione lineare. Rispetto all'analisi precedente sulle 84 aree:
- nel train filtrato restano **6 classi di Köppen** (`BSk`, `Cfa`, `Cfb`, `Csa`, `Dfa`, `Dfb`): spariscono `Csb`, `Dfc` (ancora presenti in `id` e `ood-t`) e `unknown` (**0 finestre** su 55.298 contro 558 su 104.699);
- in **2a** (`climatology-koppen` contro `climatology`) il peggioramento medio su `val-zone` resta marcato (`+0,0140` CRPS e `+0,0231` MAE su NDVI, coverage −20 punti), ma con sole 6 tile gli intervalli bootstrap al 95% si allargano e toccano appena lo zero, mentre su `val-cubi` (25 tile) il miglioramento resta netto (`−0,0180` CRPS NDVI);
- in **2b** (`QR+Köppen` contro `quantreg`) il guadagno del one-hot Köppen è nullo non solo su `val-zone` ma ora anche su `val-cubi` (`0,0000`–`0,0001` CRPS);
- in **3** (ablation `ood-s` con `climate = "unknown"`) sparisce il crollo artificiale (`+0,0124` / `+0,0179` CRPS NDVI) che nelle 84 aree veniva dalle 496 finestre `unknown` di train (≈ +13 dev. std. dopo standardizzazione): con **0 esempi `unknown` in train** la colonna è identicamente zero e il solver LP le assegna peso nullo, ma la previsione su `unknown` dipende comunque da quale vincolo collineare scarta il solver e perde 1–3 punti di coverage. La **decisione resta confermata**: Köppen e proxy E-OBS si scartano.

Tutti i numeri si rifanno da un clone pulito (dopo aver generato le previsioni delle baseline `climatology`, `climatology-koppen` e `quantreg`):

```bash
python -m src.main feature-extra
```

Codice in `src/exploration/extra_features.py`, confronti appaiati con bootstrap sulle tile (`paired_tile_bootstrap`) in `src/exploration/gap.py`, metriche in `src/evaluation/metrics.py` (`src/evaluation/official_metrics.py`).

## 1. Disponibilità nei dati

### Schema dei file

Verificato uguale su tutti i file `.json` e `.npz` di tutti e quattro gli split:

- **Top-level `.json`:** `area`, `feature_names`, `target_names`, `target_column`, `history_window`, `forecast_window`, `step`, `noise_percentage`, `scaler_mode`, `min_samples_per_month`, `g5_target`, `metadata_records`.
- **`metadata_records`:** `area`, `csv`, `history_start`, `history_end`, `future_start`, `future_end`, `climate`.
- **Array `.npz`:** `history`, `history_mask`, `history_timestamps`, `future`, `future_mask`, `future_noise`, `future_timestamps`, `target`, `target_mask`, `future_target_positions`, `target_timestamps`, `climate`.

**Tipo di coltura e uso del suolo:** non esiste nessun campo né nei metadati né negli array. Le 21 feature giornaliere contengono solo vento, 7 variabili meteo E-OBS, 3 classi di nubi, giorno dell'anno (più 6 termini di Fourier) e i 3 indici vegetativi nella storia.

### Classi di Köppen (`climate`) per split e parte

| Insieme | Totale | BSk | Cfa | Cfb | Csa | Csb | Dfa | Dfb | Dfc | `unknown` | % `unknown` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `train` (31 tile) | 55.298 | 16.473 | 937 | 9.293 | 16.928 | 0 | 593 | 11.074 | 0 | 0 | 0,00% |
| └ parte train (25 tile) | 43.954 | 13.292 | 829 | 7.536 | 13.019 | 0 | 525 | 8.753 | 0 | 0 | 0,00% |
| └ `val-zone` (6 tile) | 5.810 | 1.505 | 0 | 812 | 2.270 | 0 | 0 | 1.223 | 0 | 0 | 0,00% |
| └ `val-cubi` (25 tile) | 5.534 | 1.676 | 108 | 945 | 1.639 | 0 | 68 | 1.098 | 0 | 0 | 0,00% |
| `id` | 3.336 | 354 | 197 | 768 | 969 | 60 | 53 | 878 | 57 | 0 | 0,00% |
| `ood-s` | 25.576 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **25.576** | **100,00%** |
| `ood-t` | 6.511 | 734 | 416 | 1.397 | 1.918 | 133 | 101 | 1.698 | 114 | 0 | 0,00% |

Nel train filtrato alle 31 aree dei docenti compaiono solo **6 classi** (`BSk`, `Cfa`, `Cfb`, `Csa`, `Dfa`, `Dfb`, di cui 4 in `val-zone`) e **nessuna finestra è `unknown`** (0 su 55.298). Al contrario:
- su `ood-s` (regioni mai viste, e come confermato dai docenti anche sullo split di test nascosto dove le aree sono celle di latitudine) `climate` vale sempre `unknown` (100%);
- su `id` e `ood-t` compaiono anche `Csb` (60 e 133 finestre) e `Dfc` (57 e 114 finestre), assenti dal train filtrato.

Un modello allenato sulle 31 aree si troverebbe quindi a test categorie di Köppen con **zero esempi in addestramento**.

## 2. Valore informativo del Köppen sulla validation

I confronti sono appaiati finestra per finestra con intervallo di confidenza al 95% calcolato via bootstrap sulle tile (10.000 estrazioni, stesso seed `42` del progetto). Valori negativi della differenza indicano un miglioramento del modello B rispetto ad A.

### (a) `climatology-koppen` contro `climatology` (previsioni salvate)

| Parte | Indice | CRPS `clim` → `clim-koppen` | Diff CRPS [IC 95%] | MAE `clim` → `clim-koppen` | Diff MAE [IC 95%] | Coverage |
|---|---|---|---|---|---|---|
| `val-zone` (6 tile) | NDVI | 0,0708 → 0,0848 | **+0,0140** [−0,0035, +0,0310] | 0,1249 → 0,1479 | **+0,0231** [−0,0082, +0,0585] | 87,9% → 68,0% |
| `val-zone` | GNDVI | 0,0470 → 0,0540 | **+0,0070** [−0,0024, +0,0148] | 0,0808 → 0,0919 | **+0,0111** [−0,0067, +0,0276] | 85,2% → 69,7% |
| `val-zone` | EVI | 0,0625 → 0,0705 | **+0,0080** [−0,0060, +0,0236] | 0,1102 → 0,1227 | **+0,0125** [−0,0129, +0,0467] | 86,8% → 69,4% |
| `val-cubi` (25 tile) | NDVI | 0,0771 → 0,0591 | −0,0180 [−0,0287, −0,0099] | 0,1376 → 0,1019 | −0,0357 [−0,0578, −0,0181] | 80,0% → 81,1% |
| `val-cubi` | GNDVI | 0,0512 → 0,0425 | −0,0087 [−0,0147, −0,0041] | 0,0892 → 0,0721 | −0,0171 [−0,0295, −0,0075] | 79,8% → 80,6% |
| `val-cubi` | EVI | 0,0631 → 0,0497 | −0,0134 [−0,0212, −0,0073] | 0,1111 → 0,0848 | −0,0263 [−0,0421, −0,0137] | 79,8% → 81,1% |

In regioni nuove (`val-zone`, 6 tile mai viste) la climatologia per Köppen peggiora la media di tutti gli indici (`+0,0140` CRPS e `+0,0231` MAE su NDVI) e perde circa **15–20 punti di coverage** (da 85–88% a 68–70%; con sole 6 tile nel bootstrap gli IC al 95% sono ampi e sfiorano lo zero in basso). Su `val-cubi` (25 tile già viste in `train`) invece migliora in modo netto (`−0,0180` CRPS e `−0,0357` MAE su NDVI). È il segno chiaro di una **scorciatoia regionale**: aiuta dove la tile è nota e danneggia la generalizzazione in zone nuove.

### (b) Quantile regression: 19 feature + one-hot Köppen (7 colonne) contro `quantreg`

Stima esatta sulla parte `train` con la programmazione lineare (`solve_linear_quantile`, pinball finale su `parte train`: `0, 01661` contro `0, 01666` della QR base, quota di target sotto i quantili previsti: `10, 0% / 50, 0% / 90, 0%` su tutti gli indici). Le 7 colonne extra sono le 6 classi presenti in `parte train` più la colonna `unknown`.

| Parte | Indice | CRPS `QR` → `QR+Köppen` | Diff CRPS [IC 95%] | MAE `QR` → `QR+Köppen` | Diff MAE [IC 95%] | Coverage |
|---|---|---|---|---|---|---|
| `val-zone` (6 tile) | NDVI | 0,0349 → 0,0350 | +0,0002 [−0,0000, +0,0004] | 0,0577 → 0,0578 | +0,0001 [−0,0001, +0,0003] | 79,6% → 79,1% |
| `val-zone` | GNDVI | 0,0279 → 0,0281 | +0,0002 [+0,0001, +0,0003] | 0,0453 → 0,0456 | +0,0003 [+0,0000, +0,0006] | 79,2% → 78,0% |
| `val-zone` | EVI | 0,0332 → 0,0331 | −0,0001 [−0,0004, +0,0001] | 0,0545 → 0,0544 | −0,0000 [−0,0005, +0,0005] | 81,4% → 80,8% |
| `val-cubi` (25 tile) | NDVI | 0,0331 → 0,0330 | −0,0000 [−0,0002, +0,0001] | 0,0542 → 0,0542 | −0,0000 [−0,0001, +0,0001] | 79,8% → 79,7% |
| `val-cubi` | GNDVI | 0,0274 → 0,0274 | −0,0000 [−0,0001, +0,0000] | 0,0442 → 0,0442 | −0,0000 [−0,0001, +0,0001] | 79,8% → 79,6% |
| `val-cubi` | EVI | 0,0305 → 0,0304 | −0,0001 [−0,0002, +0,0000] | 0,0502 → 0,0502 | −0,0001 [−0,0003, +0,0001] | 79,7% → 79,5% |

Quando il modello ha già i 3 passaggi clear-sky della storia, l'orizzonte in giorni, il giorno dell'anno e il meteo futuro E-OBS, il one-hot del Köppen non porta **nessun miglioramento né su `val-zone` né su `val-cubi`**: su `val-zone` GNDVI peggiora leggermente (`+0,0002` CRPS) e NDVI/EVI hanno IC che contengono lo zero con coverage in lieve calo; su `val-cubi` le differenze sono entro `0,0001`.

## 3. Comportamento su `ood-s`: ablation su `unknown`

Lo stesso modello `QR+Köppen` del punto 2b viene valutato sulla validation sostituendo a ogni finestra `climate = "unknown"` (la situazione di `ood-s` e del test nascosto, dove `unknown` è il 100% delle finestre) e confrontato con la QR senza Köppen:

| Parte | Indice | CRPS `QR` → `QR+K(unk)` | Diff CRPS [IC 95%] | MAE `QR` → `QR+K(unk)` | Diff MAE [IC 95%] | Coverage |
|---|---|---|---|---|---|---|
| `val-zone` (6 tile) | NDVI | 0,0349 → 0,0349 | +0,0000 [−0,0002, +0,0003] | 0,0577 → 0,0578 | +0,0001 [−0,0002, +0,0004] | 79,6% → 80,1% |
| `val-zone` | GNDVI | 0,0279 → 0,0280 | +0,0001 [+0,0000, +0,0002] | 0,0453 → 0,0454 | +0,0001 [−0,0001, +0,0002] | 79,2% → 77,0% |
| `val-zone` | EVI | 0,0332 → 0,0331 | −0,0001 [−0,0002, +0,0001] | 0,0545 → 0,0543 | −0,0002 [−0,0005, −0,0000] | 81,4% → 79,2% |
| `val-cubi` (25 tile) | NDVI | 0,0331 → 0,0334 | +0,0003 [−0,0001, +0,0009] | 0,0542 → 0,0545 | +0,0003 [−0,0003, +0,0011] | 79,8% → 78,7% |
| `val-cubi` | GNDVI | 0,0274 → 0,0275 | +0,0001 [+0,0001, +0,0001] | 0,0442 → 0,0443 | +0,0000 [−0,0001, +0,0001] | 79,8% → 78,0% |
| `val-cubi` | EVI | 0,0305 → 0,0310 | +0,0005 [+0,0001, +0,0009] | 0,0502 → 0,0511 | +0,0008 [−0,0001, +0,0017] | 79,7% → 76,4% |

**Perché i numeri cambiano rispetto al train a 84 aree:** nel train completo `parte train` conteneva 496 finestre `unknown` (0,59%), quindi la colonna `unknown` standardizzata valeva circa +13 deviazioni standard quando attiva e produceva un crollo artificiale (`+0,0124` / `+0,0179` CRPS NDVI). Nel train filtrato a 31 aree **`unknown` ha 0 finestre**: la colonna `unknown` in `parte train` è tutta zero e il solver LP le assegna peso nullo. Tuttavia, poiché le 6 colonne one-hot note sommano sempre a 1 su `parte train` (collineari con l'intercetta), quando su `unknown` passano tutte a 0 la risposta del modello lineare dipende da quale vincolo ridondante elimina HiGHS in presolve (qui peggiora fino a `+0,0005` CRPS su `val-cubi` EVI e perde 1–3 punti di coverage su GNDVI ed EVI), e in una rete neurale attivare una categoria o un embedding con **zero esempi di training** userebbe pesi mai aggiornati dai dati. Un eventuale dropout sul clima durante il training eviterebbe pesi non allenati, ma poiché già con il clima noto (punto 2b) il guadagno è nullo, non ha senso introdurlo.

**Conclusione sul Köppen:** non aggiunge alcun segnale utile oltre alle feature già presenti nemmeno quando il clima è noto (2b), si comporta da scorciatoia regionale quando è usato da solo (2a) ed è assente (`unknown` al 100%, mai visto nelle 31 aree di train) proprio su `ood-s` e sul test nascosto. **Decisione confermata: va scartato.**

## 4. Fattibilità di ricavare coordinate / mappe esterne dal nome `csv`

Analisi solo di fattibilità (nessuna dipendenza aggiunta e nessuna implementazione).

- **Formato di `csv` nei dati:**
  - in `train` ha il formato `<tile MGRS>_<inizio>_<fine>_<y0>_<y1>_<x0>_<x1>_...csv`, ad esempio `29SND_2017-06-10_2017-11-06_2105_2233_2873_3001_32_112_44_124.csv` (minicubo 128×128 px a 20 m dentro la tile Sentinel-2 100 km);
  - in `id` e `ood-t` ha invece la forma `minicube_0_29SND_39.29_-8.56.csv` (contiene già latitudine/longitudine);
  - in `ood-s` ha la forma `minicube_0_36.25_-5.75.csv` (latitudine/longitudine senza tile MGRS; lo stesso formato a celle di latitudine vale per le aree dello split di test nascosto dei docenti).
- **Si ricavano latitudine/longitudine?** Sì: dal quadrato MGRS di 100 km (`29SND` dà fuso UTM e origine) più gli offset in pixel sulla griglia Sentinel-2 a 20 m si ottengono le coordinate UTM approssimate del centro del minicubo e da queste `(lat, lon)`. Tuttavia in `ood-s` la tile MGRS non c'è nemmeno nel nome `csv`, e sullo split nascosto il formato della stringa `csv` non è garantito.
- **Librerie necessarie (nuove dipendenze, assenti da `requirements.txt`):** `mgrs` e `pyproj` (oppure `utm` + `pyproj`) per passare da MGRS/pixel a WGS84, più `rasterio` o `geopandas` per interrogare mappe raster/vettoriali.
- **Mappe esterne necessarie:** per il clima di Köppen, mappe globali ad alta risoluzione come Beck et al. (2018, *Present and future Köppen-Geiger climate classification maps at 1-km resolution*); per uso del suolo o tipo di coltura, ESA WorldCover (10 m globale, classi generiche di copertura), CORINE Land Cover (100 m Europa) o EuroCrops (poligoni di coltura non uniformi su tutti i paesi europei).
- **Rischi:**
  1. **Regola sui dati esterni:** integrare dataset esterni nel modello richiede approvazione esplicita dei docenti e complica la riproducibilità da clone pulito.
  2. **Scorciatoia regionale ("La regola del progetto perfetto"):** latitudine e longitudine identificano direttamente la regione geografica; su `ood-s` e sul test nascosto portano a overfitting sulle aree di `train`.
  3. **Limite informativo:** mappe statiche (o classi grossolane tipo *cropland*) non catturano rotazione colturale annua né irrigazione, che erano già la causa del fallimento di `climatology-koppen` su `val-zone`.

## 5. Prova (ii): proxy del clima dal meteo E-OBS della storia

Poiché Köppen è stato scartato, si è eseguito il terzo e ultimo fit della QR aggiungendo alle 19 feature base la media delle 7 variabili meteo E-OBS nella storia (`x_hist[:, EOBS]`), disponibili in tutti gli split (`pinball` finale esatta su `parte train`: `0,01659` contro `0,01666` della QR base; target sotto i quantili previsti `10,0% / 50,0% / 90,0%`).

| Parte | Indice | CRPS `QR` → `QR+EOBS` | Diff CRPS [IC 95%] | MAE `QR` → `QR+EOBS` | Diff MAE [IC 95%] | Coverage |
|---|---|---|---|---|---|---|
| `val-zone` (6 tile) | NDVI | 0,0349 → 0,0348 | −0,0001 [−0,0003, +0,0001] | 0,0577 → 0,0575 | −0,0002 [−0,0007, +0,0000] | 79,6% → 78,9% |
| `val-zone` | GNDVI | 0,0279 → 0,0280 | +0,0001 [−0,0001, +0,0002] | 0,0453 → 0,0454 | +0,0001 [−0,0002, +0,0003] | 79,2% → 78,5% |
| `val-zone` | EVI | 0,0332 → 0,0331 | −0,0001 [−0,0003, +0,0000] | 0,0545 → 0,0544 | −0,0001 [−0,0005, +0,0002] | 81,4% → 81,0% |
| `val-cubi` (25 tile) | NDVI | 0,0331 → 0,0329 | −0,0002 [−0,0003, −0,0000] | 0,0542 → 0,0539 | −0,0003 [−0,0005, −0,0001] | 79,8% → 79,9% |
| `val-cubi` | GNDVI | 0,0274 → 0,0273 | −0,0001 [−0,0002, −0,0000] | 0,0442 → 0,0440 | −0,0002 [−0,0004, −0,0000] | 79,8% → 80,1% |
| `val-cubi` | EVI | 0,0305 → 0,0304 | −0,0001 [−0,0002, +0,0000] | 0,0502 → 0,0501 | −0,0002 [−0,0004, +0,0000] | 79,7% → 79,8% |

Su `val-zone` l'aggiunta della media storica E-OBS ha effetto trascurabile (differenze entro `0,0002` con tutti gli intervalli di confidenza che contengono lo zero). Inoltre la rete neurale riceve già tutta la sequenza giornaliera storica `x_hist` (comprese le 7 E-OBS e le rispettive maschere) attraverso `WindowDataset`.

## 6. Raccomandazione finale per la variante

| Alternativa | Esito | Motivazione con i numeri |
|---|---|---|
| Tipo di coltura / uso del suolo | **Non si fa** | Assente dai file `.json` e `.npz`; ricavarlo via `csv` richiede nuove dipendenze, dati esterni da far approvare ai docenti, formato `csv` non uniforme tra split e introduce coordinate regionali. |
| (i) Köppen one-hot in input | **Scartata** (confermata sul train filtrato) | **Nessun guadagno anche con il clima noto (2b):** né su `val-zone` (NDVI CRPS `+0,0002 [−0,0000, +0,0004]`, MAE `+0,0001 [−0,0001, +0,0003]`) né su `val-cubi` (`−0,0000` CRPS e MAE). **Scorciatoia regionale (2a):** `climatology-koppen` peggiora la media su `val-zone` (`+0,0140` CRPS NDVI, coverage da 87,9% a 68,0%) e migliora su `val-cubi` (`−0,0180`, tile già viste). **Mai vista dove serve (1, 3):** nelle 31 aree di train `unknown` ha **0 esempi** (e mancano anche `Csb` e `Dfc`, presenti in `id`/`ood-t`), mentre `ood-s` e il test nascosto hanno il 100% di `unknown`. |
| (ii) Proxy meteo E-OBS della storia | **Scartata come feature extra** | Guadagno nullo sulla QR (`−0,0001` CRPS NDVI su `val-zone`, IC `[−0,0003, +0,0001]`) e le 7 serie giornaliere E-OBS della storia sono già presenti nell'input standard `x_hist` (colonne 0-6 + maschere). |
| **(iii) Variante non di feature (architettura o loss)** | **Raccomandata** | **Nessuna feature regionale** e nessun dato esterno, lavorando sullo stesso input standard `27/23` di `WindowDataset`. |
