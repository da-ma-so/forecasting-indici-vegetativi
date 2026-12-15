# Ablation sulla validation

Scritto da `python -m src.main ablazioni`, senza rifare le run. Riferimento: `ens-base`, ensemble dei 3 seed di config-22 (GRU, hidden 128, 2 strati, dropout 0,17, futuro bidirezionale, lr 0,001). Ogni ablation ha gli stessi iperparametri e gli stessi 3 seed, cambia una sola opzione; l'ensemble è la media dei 3 seed. Nessun modello è calibrato (la calibrazione sulle aree escluse è solo del modello finale), quindi la coverage è sotto l'80% per tutti. Metriche dei docenti in scala originale. Le ablation si valutano solo sulla validation.

| ablation | opzione | domanda |
|---|---|---|
| ens-abl-senza-residuo | `model.residual=false` | quanto vale il residuo sulla persistenza? |
| ens-abl-senza-orizzonte | `model.horizon_input=false` | serve dire alla rete quanto è lontano il target? |
| ens-abl-fusione-concat | `model.fusion=concat` | meglio passare lo stato o concatenare i due rami? |

## validation (11344 finestre)

| Modello | Indice | MAE | RMSE | WMAPE | MASE | PINBALL | CRPS | COVERAGE | INTERVAL_WIDTH | CROSSING_RATE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ens-base | NDVI | 0.0420 | 0.0678 | 0.0941 | 0.6558 | 0.0140 | 0.0252 | 72.9% | 0.1093 | 0.0% |
| ens-base | GNDVI | 0.0332 | 0.0579 | 0.0675 | 0.6340 | 0.0112 | 0.0201 | 73.5% | 0.0856 | 0.0% |
| ens-base | EVI | 0.0392 | 0.0681 | 0.1178 | 0.6657 | 0.0131 | 0.0236 | 75.4% | 0.1077 | 0.0% |
| ens-abl-senza-residuo | NDVI | 0.0426 | 0.0676 | 0.0954 | 0.6649 | 0.0141 | 0.0254 | 78.6% | 0.1240 | 0.0% |
| ens-abl-senza-residuo | GNDVI | 0.0333 | 0.0579 | 0.0677 | 0.6365 | 0.0112 | 0.0201 | 77.7% | 0.0942 | 0.0% |
| ens-abl-senza-residuo | EVI | 0.0393 | 0.0678 | 0.1181 | 0.6676 | 0.0131 | 0.0236 | 79.3% | 0.1167 | 0.0% |
| ens-abl-senza-orizzonte | NDVI | 0.0417 | 0.0678 | 0.0936 | 0.6520 | 0.0139 | 0.0250 | 75.1% | 0.1139 | 0.0% |
| ens-abl-senza-orizzonte | GNDVI | 0.0330 | 0.0581 | 0.0671 | 0.6305 | 0.0111 | 0.0199 | 75.3% | 0.0884 | 0.0% |
| ens-abl-senza-orizzonte | EVI | 0.0391 | 0.0680 | 0.1174 | 0.6636 | 0.0131 | 0.0235 | 76.7% | 0.1112 | 0.0% |
| ens-abl-fusione-concat | NDVI | 0.0417 | 0.0677 | 0.0935 | 0.6516 | 0.0139 | 0.0250 | 74.5% | 0.1126 | 0.0% |
| ens-abl-fusione-concat | GNDVI | 0.0328 | 0.0579 | 0.0668 | 0.6274 | 0.0110 | 0.0198 | 75.1% | 0.0880 | 0.0% |
| ens-abl-fusione-concat | EVI | 0.0389 | 0.0676 | 0.1168 | 0.6598 | 0.0130 | 0.0233 | 76.6% | 0.1114 | 0.0% |
| ens-base | media | 0.0381 | 0.0646 | 0.0931 | 0.6518 | 0.0128 | 0.0230 | 74.0% | 0.1009 | 0.0% |
| ens-abl-senza-residuo | media | 0.0384 | 0.0644 | 0.0938 | 0.6563 | 0.0128 | 0.0230 | 78.6% | 0.1116 | 0.0% |
| ens-abl-senza-orizzonte | media | 0.0379 | 0.0646 | 0.0927 | 0.6487 | 0.0127 | 0.0228 | 75.7% | 0.1045 | 0.0% |
| ens-abl-fusione-concat | media | 0.0378 | 0.0644 | 0.0923 | 0.6463 | 0.0126 | 0.0227 | 75.4% | 0.1040 | 0.0% |
## Rumore tra seed

Pinball media dei 3 indici di ogni seed; lo spread è la differenza tra il seed migliore e il peggiore. Una differenza tra ensemble più piccola dello spread non è un miglioramento.

| modello | pinball media seed | spread seed |
|---|---:|---:|
| ens-base | 0.0132 | 0.0000 |
| ens-abl-senza-residuo | 0.0131 | 0.0001 |
| ens-abl-senza-orizzonte | 0.0131 | 0.0000 |
| ens-abl-fusione-concat | 0.0130 | 0.0002 |

## Differenza appaiata con l'ensemble base (bootstrap sulle tile, 95%)

Differenza = ablation - ens-base: negativa = l'ablation sbaglia meno. Un intervallo che contiene 0 non è una differenza.

| modello | insieme | indice | tile | diff MAE | MAE da | MAE a | diff CRPS | CRPS da | CRPS a |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ens-abl-senza-residuo | val-zone | NDVI | 6 | +0.0002 | -0.0009 | +0.0020 | -0.0002 | -0.0011 | +0.0010 |
| ens-abl-senza-residuo | val-zone | GNDVI | 6 | -0.0001 | -0.0008 | +0.0005 | -0.0002 | -0.0008 | +0.0002 |
| ens-abl-senza-residuo | val-zone | EVI | 6 | -0.0002 | -0.0011 | +0.0008 | -0.0003 | -0.0010 | +0.0005 |
| ens-abl-senza-residuo | val-cubi | NDVI | 25 | +0.0009 | +0.0004 | +0.0014 | +0.0006 | +0.0003 | +0.0008 |
| ens-abl-senza-residuo | val-cubi | GNDVI | 25 | +0.0003 | +0.0001 | +0.0006 | +0.0003 | +0.0001 | +0.0005 |
| ens-abl-senza-residuo | val-cubi | EVI | 25 | +0.0004 | +0.0001 | +0.0007 | +0.0003 | +0.0001 | +0.0005 |
| ens-abl-senza-orizzonte | val-zone | NDVI | 6 | -0.0006 | -0.0014 | +0.0004 | -0.0004 | -0.0010 | +0.0001 |
| ens-abl-senza-orizzonte | val-zone | GNDVI | 6 | -0.0005 | -0.0011 | +0.0001 | -0.0004 | -0.0008 | +0.0000 |
| ens-abl-senza-orizzonte | val-zone | EVI | 6 | -0.0004 | -0.0012 | +0.0003 | -0.0003 | -0.0008 | +0.0002 |
| ens-abl-senza-orizzonte | val-cubi | NDVI | 25 | +0.0001 | -0.0002 | +0.0003 | +0.0001 | -0.0001 | +0.0002 |
| ens-abl-senza-orizzonte | val-cubi | GNDVI | 25 | +0.0002 | -0.0000 | +0.0004 | +0.0001 | +0.0000 | +0.0002 |
| ens-abl-senza-orizzonte | val-cubi | EVI | 25 | +0.0002 | +0.0000 | +0.0004 | +0.0001 | +0.0000 | +0.0002 |
| ens-abl-fusione-concat | val-zone | NDVI | 6 | -0.0002 | -0.0015 | +0.0008 | -0.0003 | -0.0010 | +0.0003 |
| ens-abl-fusione-concat | val-zone | GNDVI | 6 | -0.0002 | -0.0011 | +0.0004 | -0.0002 | -0.0008 | +0.0002 |
| ens-abl-fusione-concat | val-zone | EVI | 6 | -0.0004 | -0.0011 | +0.0000 | -0.0003 | -0.0007 | +0.0000 |
| ens-abl-fusione-concat | val-cubi | NDVI | 25 | -0.0003 | -0.0006 | -0.0000 | -0.0002 | -0.0004 | -0.0000 |
| ens-abl-fusione-concat | val-cubi | GNDVI | 25 | -0.0005 | -0.0007 | -0.0002 | -0.0004 | -0.0005 | -0.0001 |
| ens-abl-fusione-concat | val-cubi | EVI | 25 | -0.0003 | -0.0005 | -0.0001 | -0.0002 | -0.0003 | -0.0000 |
