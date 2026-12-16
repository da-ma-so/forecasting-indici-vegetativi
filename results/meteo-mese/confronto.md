# Meteo mancante: media per mese contro media unica (validation)

Scritto da `python -m src.main meteo-mese`. Riferimento `ens-meteo-media`, candidato `ens-meteo-mese`: ensemble dei 3 seed (42, 1, 2) con gli iperparametri di config-22, allenati sulla stessa macchina, senza calibrazione degli intervalli. Metriche dei docenti in scala originale. Finestre della validation con almeno un dato E-OBS mancante: 2117 su 11344 (18.7%).

## Rumore tra seed

Pinball media dei 3 indici di ogni seed; spread = seed peggiore - seed migliore. Una differenza tra i due ensemble più piccola dello spread non è un miglioramento.

| modello | pinball media seed | spread seed |
|---|---:|---:|
| ens-meteo-media | 0.0131 | 0.0000 |
| ens-meteo-mese | 0.0131 | 0.0001 |

## Differenza appaiata ens-meteo-mese - ens-meteo-media (bootstrap sulle tile, 95%)

Negativa = la media per mese sbaglia meno. Un intervallo che contiene 0 non è una differenza.

| finestre | insieme | indice | tile | diff MAE | MAE da | MAE a | diff CRPS | CRPS da | CRPS a |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| tutte | val-zone | NDVI | 6 | +0.0001 | -0.0006 | +0.0006 | +0.0000 | -0.0004 | +0.0003 |
| tutte | val-zone | GNDVI | 6 | +0.0002 | -0.0002 | +0.0004 | +0.0001 | -0.0001 | +0.0002 |
| tutte | val-zone | EVI | 6 | -0.0001 | -0.0008 | +0.0005 | -0.0000 | -0.0005 | +0.0003 |
| tutte | val-cubi | NDVI | 25 | +0.0001 | +0.0001 | +0.0003 | +0.0001 | +0.0000 | +0.0001 |
| tutte | val-cubi | GNDVI | 25 | +0.0001 | -0.0000 | +0.0002 | +0.0000 | -0.0000 | +0.0001 |
| tutte | val-cubi | EVI | 25 | -0.0001 | -0.0002 | +0.0001 | -0.0000 | -0.0001 | +0.0000 |
| con meteo mancante | val-zone | NDVI | 6 | -0.0007 | n.d. | n.d. | -0.0005 | n.d. | n.d. |
| con meteo mancante | val-zone | GNDVI | 6 | +0.0001 | n.d. | n.d. | -0.0001 | n.d. | n.d. |
| con meteo mancante | val-zone | EVI | 6 | -0.0010 | n.d. | n.d. | -0.0006 | n.d. | n.d. |
| con meteo mancante | val-cubi | NDVI | 25 | +0.0001 | -0.0003 | +0.0010 | -0.0000 | -0.0006 | +0.0010 |
| con meteo mancante | val-cubi | GNDVI | 25 | +0.0000 | -0.0005 | +0.0010 | -0.0000 | -0.0007 | +0.0009 |
| con meteo mancante | val-cubi | EVI | 25 | +0.0001 | -0.0006 | +0.0006 | -0.0001 | -0.0008 | +0.0007 |

## Per step

"rif" = ens-meteo-media.

| insieme | valore | indice | target | MAE | MAE rif | diff MAE | CRPS | CRPS rif | diff CRPS | COVERAGE | COVERAGE rif |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 1 | NDVI | 11344 | 0.0345 | 0.0343 | +0.0003 | 0.0209 | 0.0208 | +0.0001 | 78.7% | 79.2% |
| validation | 1 | GNDVI | 11344 | 0.0296 | 0.0294 | +0.0002 | 0.0180 | 0.0179 | +0.0001 | 78.3% | 78.3% |
| validation | 1 | EVI | 11344 | 0.0332 | 0.0332 | -0.0000 | 0.0201 | 0.0202 | -0.0000 | 79.4% | 79.6% |
| validation | 2 | NDVI | 11344 | 0.0419 | 0.0418 | +0.0002 | 0.0251 | 0.0250 | +0.0001 | 76.1% | 76.0% |
| validation | 2 | GNDVI | 11344 | 0.0327 | 0.0325 | +0.0002 | 0.0197 | 0.0196 | +0.0001 | 76.7% | 76.7% |
| validation | 2 | EVI | 11344 | 0.0393 | 0.0394 | -0.0001 | 0.0236 | 0.0237 | -0.0001 | 77.6% | 78.0% |
| validation | 3 | NDVI | 11344 | 0.0495 | 0.0496 | -0.0001 | 0.0295 | 0.0295 | -0.0001 | 75.2% | 75.1% |
| validation | 3 | GNDVI | 11344 | 0.0374 | 0.0374 | -0.0001 | 0.0224 | 0.0224 | -0.0000 | 75.8% | 75.9% |
| validation | 3 | EVI | 11344 | 0.0455 | 0.0456 | -0.0001 | 0.0272 | 0.0272 | -0.0001 | 77.0% | 77.7% |
| val-zone | 1 | NDVI | 5810 | 0.0374 | 0.0370 | +0.0004 | 0.0226 | 0.0224 | +0.0002 | 76.2% | 76.9% |
| val-zone | 1 | GNDVI | 5810 | 0.0318 | 0.0314 | +0.0004 | 0.0194 | 0.0192 | +0.0002 | 76.0% | 76.3% |
| val-zone | 1 | EVI | 5810 | 0.0357 | 0.0356 | +0.0001 | 0.0216 | 0.0216 | +0.0001 | 77.6% | 78.0% |
| val-zone | 2 | NDVI | 5810 | 0.0474 | 0.0473 | +0.0001 | 0.0283 | 0.0283 | +0.0001 | 72.2% | 71.9% |
| val-zone | 2 | GNDVI | 5810 | 0.0367 | 0.0364 | +0.0003 | 0.0221 | 0.0219 | +0.0001 | 72.8% | 72.7% |
| val-zone | 2 | EVI | 5810 | 0.0436 | 0.0438 | -0.0002 | 0.0262 | 0.0263 | -0.0001 | 75.1% | 75.5% |
| val-zone | 3 | NDVI | 5810 | 0.0559 | 0.0563 | -0.0003 | 0.0333 | 0.0335 | -0.0002 | 70.4% | 70.0% |
| val-zone | 3 | GNDVI | 5810 | 0.0414 | 0.0416 | -0.0002 | 0.0248 | 0.0249 | -0.0001 | 71.0% | 71.1% |
| val-zone | 3 | EVI | 5810 | 0.0511 | 0.0512 | -0.0002 | 0.0306 | 0.0306 | -0.0001 | 73.1% | 73.8% |
| val-cubi | 1 | NDVI | 5534 | 0.0315 | 0.0314 | +0.0001 | 0.0191 | 0.0190 | +0.0000 | 81.3% | 81.6% |
| val-cubi | 1 | GNDVI | 5534 | 0.0272 | 0.0272 | +0.0000 | 0.0165 | 0.0165 | -0.0000 | 80.6% | 80.4% |
| val-cubi | 1 | EVI | 5534 | 0.0306 | 0.0307 | -0.0001 | 0.0186 | 0.0187 | -0.0001 | 81.3% | 81.2% |
| val-cubi | 2 | NDVI | 5534 | 0.0361 | 0.0359 | +0.0002 | 0.0216 | 0.0216 | +0.0001 | 80.2% | 80.3% |
| val-cubi | 2 | GNDVI | 5534 | 0.0286 | 0.0285 | +0.0001 | 0.0173 | 0.0172 | +0.0001 | 80.7% | 80.8% |
| val-cubi | 2 | EVI | 5534 | 0.0349 | 0.0349 | -0.0000 | 0.0209 | 0.0209 | -0.0000 | 80.3% | 80.7% |
| val-cubi | 3 | NDVI | 5534 | 0.0427 | 0.0426 | +0.0002 | 0.0254 | 0.0253 | +0.0001 | 80.3% | 80.4% |
| val-cubi | 3 | GNDVI | 5534 | 0.0332 | 0.0331 | +0.0000 | 0.0198 | 0.0198 | +0.0000 | 80.8% | 81.0% |
| val-cubi | 3 | EVI | 5534 | 0.0396 | 0.0397 | -0.0000 | 0.0236 | 0.0237 | -0.0000 | 81.1% | 81.9% |
