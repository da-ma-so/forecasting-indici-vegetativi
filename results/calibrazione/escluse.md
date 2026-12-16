# Calibrazione degli intervalli tarata sulle aree escluse dal filtro

Calcolato con `python -m src.main calibrazione-escluse` (src/evaluation/calibration.py) con metrics.py dei docenti, in scala originale. Aree di train escluse dal filtro crop >= 60%, in ordine alfabetico, divise a pettine: metà A (posizioni pari) per tarare, metà B (dispari) per verificare. Fattore f per step e indice che porta la coverage 0.1-0.9 all'80% su A, applicato come q' = mediana + f x (q - mediana).

## 1. Fattore tarato su A e verifica su B

"diff CRPS su B" = dopo - prima (negativa = la calibrazione aiuta), con l'intervallo al 95% del bootstrap sulle tile di B. "calibrare" = sì solo se tutto l'intervallo è sotto lo 0 (criterio fissato prima dei numeri).

| modello | indice | fattore step 1 | fattore step 2 | fattore step 3 | diff CRPS su B | CRPS da | CRPS a | calibrare |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ens-finale | NDVI | 1.1727 | 1.2475 | 1.2504 | -0.0001 | -0.0002 | -0.0000 | sì |
| ens-finale | GNDVI | 1.1917 | 1.2388 | 1.2458 | -0.0001 | -0.0002 | -0.0000 | sì |
| ens-finale | EVI | 1.0977 | 1.1806 | 1.2051 | -0.0001 | -0.0002 | -0.0000 | sì |

## 2. Effetto del fattore tarato su A, per insieme

Solo descrittivo: validation, id, ood-s e ood-t non entrano nella decisione.

| modello | insieme | indice | COVERAGE prima | COVERAGE dopo | CRPS prima | CRPS dopo | diff CRPS |
|---|---|---|---:|---:|---:|---:|---:|
| ens-finale | escluse-A | NDVI | 72.2% | 80.0% | 0.0267 | 0.0265 | -0.0002 |
| ens-finale | escluse-A | GNDVI | 72.0% | 80.0% | 0.0210 | 0.0208 | -0.0001 |
| ens-finale | escluse-A | EVI | 74.5% | 80.0% | 0.0244 | 0.0242 | -0.0001 |
| ens-finale | escluse-B | NDVI | 72.8% | 80.6% | 0.0280 | 0.0279 | -0.0001 |
| ens-finale | escluse-B | GNDVI | 72.2% | 80.2% | 0.0224 | 0.0222 | -0.0001 |
| ens-finale | escluse-B | EVI | 74.4% | 79.8% | 0.0257 | 0.0256 | -0.0001 |
| ens-finale | val-zone | NDVI | 68.0% | 76.6% | 0.0287 | 0.0283 | -0.0003 |
| ens-finale | val-zone | GNDVI | 68.7% | 76.8% | 0.0225 | 0.0223 | -0.0003 |
| ens-finale | val-zone | EVI | 71.6% | 77.6% | 0.0264 | 0.0263 | -0.0002 |
| ens-finale | val-cubi | NDVI | 78.0% | 85.2% | 0.0216 | 0.0217 | +0.0001 |
| ens-finale | val-cubi | GNDVI | 78.6% | 86.1% | 0.0175 | 0.0176 | +0.0001 |
| ens-finale | val-cubi | EVI | 79.4% | 84.7% | 0.0206 | 0.0206 | +0.0001 |
| ens-finale | validation | NDVI | 72.9% | 80.8% | 0.0252 | 0.0251 | -0.0001 |
| ens-finale | validation | GNDVI | 73.5% | 81.3% | 0.0201 | 0.0200 | -0.0001 |
| ens-finale | validation | EVI | 75.4% | 81.0% | 0.0236 | 0.0235 | -0.0001 |
| ens-finale | id | NDVI | 67.8% | 76.0% | 0.0360 | 0.0355 | -0.0005 |
| ens-finale | id | GNDVI | 65.6% | 74.7% | 0.0290 | 0.0285 | -0.0004 |
| ens-finale | id | EVI | 70.7% | 76.5% | 0.0333 | 0.0331 | -0.0003 |
| ens-finale | ood-s | NDVI | 66.7% | 75.1% | 0.0443 | 0.0437 | -0.0006 |
| ens-finale | ood-s | GNDVI | 64.3% | 72.9% | 0.0366 | 0.0360 | -0.0006 |
| ens-finale | ood-s | EVI | 68.0% | 74.1% | 0.0449 | 0.0444 | -0.0005 |
| ens-finale | ood-t | NDVI | 64.6% | 73.2% | 0.0391 | 0.0384 | -0.0006 |
| ens-finale | ood-t | GNDVI | 63.9% | 72.5% | 0.0323 | 0.0317 | -0.0006 |
| ens-finale | ood-t | EVI | 67.0% | 73.7% | 0.0369 | 0.0365 | -0.0004 |
