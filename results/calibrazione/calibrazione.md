# Regola 2: calibrare gli intervalli su val-zone?

Calcolato con `python -m src.main calibrazione` (src/evaluation/calibration.py) con metrics.py dei docenti, in scala originale. Coverage attesa dell'intervallo 0.1-0.9: 80%. "Fattore" = f che porta la coverage al target spostando i quantili attorno alla mediana, q' = mediana + f x (q - mediana): f > 1 allarga, f < 1 stringe. id, ood-s e ood-t sono solo descrittivi: non entrano nella scelta.

## 1. Coverage e fattore per l'80%, per step e indice

| modello | insieme | indice | COVERAGE step 1 | COVERAGE step 2 | COVERAGE step 3 | fattore step 1 | fattore step 2 | fattore step 3 | fattore unico |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ens-finale | val-zone | NDVI | 72.4% | 66.6% | 65.1% | 1.2141 | 1.3856 | 1.4128 | 1.3388 |
| ens-finale | val-zone | GNDVI | 71.9% | 68.0% | 66.1% | 1.2537 | 1.3679 | 1.3910 | 1.3368 |
| ens-finale | val-zone | EVI | 74.5% | 71.2% | 69.2% | 1.1494 | 1.2516 | 1.3050 | 1.2391 |
| ens-finale | val-cubi | NDVI | 78.5% | 77.4% | 78.0% | 1.0369 | 1.0711 | 1.0444 | 1.0501 |
| ens-finale | val-cubi | GNDVI | 79.2% | 78.4% | 78.3% | 1.0186 | 1.0372 | 1.0420 | 1.0332 |
| ens-finale | val-cubi | EVI | 79.8% | 79.0% | 79.5% | 1.0114 | 1.0259 | 1.0136 | 1.0162 |
| ens-finale | validation | NDVI | 75.4% | 71.9% | 71.4% | 1.1266 | 1.2269 | 1.2371 | 1.2006 |
| ens-finale | validation | GNDVI | 75.5% | 73.1% | 72.0% | 1.1214 | 1.2044 | 1.2197 | 1.1846 |
| ens-finale | validation | EVI | 77.1% | 75.0% | 74.3% | 1.0812 | 1.1377 | 1.1640 | 1.1278 |
| ens-finale | id | NDVI | 69.8% | 67.2% | 66.5% | 1.2759 | 1.3870 | 1.4121 | 1.3616 |
| ens-finale | id | GNDVI | 67.6% | 65.0% | 64.3% | 1.3685 | 1.4176 | 1.4417 | 1.4093 |
| ens-finale | id | EVI | 73.2% | 69.8% | 69.2% | 1.2043 | 1.2837 | 1.3264 | 1.2761 |
| ens-finale | ood-s | NDVI | 69.0% | 65.8% | 65.3% | 1.3355 | 1.4208 | 1.4203 | 1.3952 |
| ens-finale | ood-s | GNDVI | 65.9% | 63.7% | 63.4% | 1.4208 | 1.5000 | 1.4849 | 1.4689 |
| ens-finale | ood-s | EVI | 70.0% | 67.4% | 66.8% | 1.2974 | 1.3764 | 1.3769 | 1.3525 |
| ens-finale | ood-t | NDVI | 67.1% | 63.4% | 63.4% | 1.4059 | 1.4924 | 1.5174 | 1.4713 |
| ens-finale | ood-t | GNDVI | 65.6% | 63.6% | 62.4% | 1.4916 | 1.5262 | 1.5172 | 1.5089 |
| ens-finale | ood-t | EVI | 69.3% | 66.1% | 65.7% | 1.3151 | 1.3783 | 1.4002 | 1.3647 |
| persistence | val-zone | NDVI | 78.6% | 77.9% | 78.9% | 1.0507 | 1.0696 | 1.0358 | 1.0541 |
| persistence | val-zone | GNDVI | 79.4% | 79.1% | 79.3% | 1.0210 | 1.0351 | 1.0256 | 1.0278 |
| persistence | val-zone | EVI | 78.8% | 77.5% | 77.9% | 1.0506 | 1.0996 | 1.0695 | 1.0751 |
| persistence | val-cubi | NDVI | 80.6% | 79.8% | 79.6% | 0.9741 | 1.0057 | 1.0125 | 1.0002 |
| persistence | val-cubi | GNDVI | 79.9% | 80.4% | 79.8% | 1.0034 | 0.9843 | 1.0037 | 0.9977 |
| persistence | val-cubi | EVI | 80.2% | 79.5% | 80.6% | 0.9895 | 1.0211 | 0.9796 | 0.9976 |
| persistence | validation | NDVI | 79.6% | 78.8% | 79.2% | 1.0158 | 1.0379 | 1.0242 | 1.0253 |
| persistence | validation | GNDVI | 79.7% | 79.7% | 79.5% | 1.0139 | 1.0131 | 1.0170 | 1.0145 |
| persistence | validation | EVI | 79.5% | 78.4% | 79.2% | 1.0217 | 1.0592 | 1.0248 | 1.0366 |
| persistence | id | NDVI | 73.3% | 74.1% | 74.7% | 1.2841 | 1.2168 | 1.1775 | 1.2249 |
| persistence | id | GNDVI | 75.2% | 74.2% | 75.1% | 1.2171 | 1.2224 | 1.1823 | 1.2076 |
| persistence | id | EVI | 72.2% | 72.8% | 72.8% | 1.3641 | 1.2823 | 1.2746 | 1.3087 |
| persistence | ood-s | NDVI | 66.2% | 66.0% | 65.6% | 1.6298 | 1.6023 | 1.5818 | 1.6022 |
| persistence | ood-s | GNDVI | 67.4% | 65.9% | 65.9% | 1.5791 | 1.5701 | 1.5522 | 1.5663 |
| persistence | ood-s | EVI | 61.7% | 61.0% | 60.9% | 1.9494 | 1.9066 | 1.8238 | 1.8899 |
| persistence | ood-t | NDVI | 73.3% | 73.0% | 72.6% | 1.3024 | 1.2835 | 1.3132 | 1.3024 |
| persistence | ood-t | GNDVI | 74.4% | 73.9% | 73.1% | 1.2784 | 1.2752 | 1.2671 | 1.2738 |
| persistence | ood-t | EVI | 69.5% | 69.3% | 69.9% | 1.4678 | 1.4335 | 1.4031 | 1.4320 |
| quantreg | val-zone | NDVI | 81.4% | 79.2% | 78.4% | 0.9540 | 1.0307 | 1.0438 | 1.0136 |
| quantreg | val-zone | GNDVI | 80.8% | 79.3% | 77.4% | 0.9673 | 1.0277 | 1.0696 | 1.0272 |
| quantreg | val-zone | EVI | 83.3% | 80.9% | 80.0% | 0.8899 | 0.9729 | 0.9994 | 0.9587 |
| quantreg | val-cubi | NDVI | 79.9% | 79.7% | 79.7% | 1.0042 | 1.0084 | 1.0105 | 1.0072 |
| quantreg | val-cubi | GNDVI | 79.6% | 80.0% | 79.7% | 1.0127 | 1.0008 | 1.0120 | 1.0086 |
| quantreg | val-cubi | EVI | 80.2% | 79.0% | 79.8% | 0.9922 | 1.0276 | 1.0039 | 1.0084 |
| quantreg | validation | NDVI | 80.6% | 79.4% | 79.0% | 0.9785 | 1.0149 | 1.0305 | 1.0095 |
| quantreg | validation | GNDVI | 80.2% | 79.6% | 78.6% | 0.9890 | 1.0115 | 1.0417 | 1.0168 |
| quantreg | validation | EVI | 81.8% | 80.0% | 79.9% | 0.9423 | 0.9998 | 1.0028 | 0.9832 |
| quantreg | id | NDVI | 77.8% | 77.3% | 77.2% | 1.0710 | 1.0799 | 1.0774 | 1.0773 |
| quantreg | id | GNDVI | 77.0% | 75.9% | 75.7% | 1.0889 | 1.1281 | 1.1333 | 1.1165 |
| quantreg | id | EVI | 80.5% | 81.4% | 79.2% | 0.9861 | 0.9656 | 1.0172 | 0.9909 |
| quantreg | ood-s | NDVI | 72.2% | 72.4% | 73.0% | 1.2668 | 1.2345 | 1.2012 | 1.2331 |
| quantreg | ood-s | GNDVI | 71.4% | 70.4% | 70.2% | 1.2983 | 1.2972 | 1.2990 | 1.2984 |
| quantreg | ood-s | EVI | 72.4% | 72.3% | 71.9% | 1.2731 | 1.2489 | 1.2352 | 1.2512 |
| quantreg | ood-t | NDVI | 75.4% | 74.9% | 73.6% | 1.1624 | 1.1573 | 1.1908 | 1.1693 |
| quantreg | ood-t | GNDVI | 74.6% | 73.7% | 72.0% | 1.1729 | 1.1905 | 1.2138 | 1.1944 |
| quantreg | ood-t | EVI | 77.4% | 77.1% | 75.3% | 1.0929 | 1.0901 | 1.1409 | 1.1105 |

## 2. Fattore per step tarato su val-zone, applicato agli altri insiemi

"diff CRPS" = dopo - prima (negativa = la calibrazione aiuta). Su val-cubi, che non è servito a tarare il fattore, intervallo al 95% del bootstrap sulle tile; "calibrare" = sì solo se tutto l'intervallo è sotto lo 0 (criterio fissato prima dei numeri).

| modello | insieme | indice | COVERAGE prima | COVERAGE dopo | CRPS prima | CRPS dopo | diff CRPS | CRPS da | CRPS a | calibrare |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ens-finale | val-cubi | NDVI | 78.0% | 87.8% | 0.0216 | 0.0219 | +0.0003 | +0.0002 | +0.0003 | no |
| ens-finale | val-cubi | GNDVI | 78.6% | 88.5% | 0.0175 | 0.0177 | +0.0002 | +0.0001 | +0.0003 | no |
| ens-finale | val-cubi | EVI | 79.4% | 86.6% | 0.0206 | 0.0207 | +0.0001 | +0.0001 | +0.0002 | no |
| ens-finale | id | NDVI | 67.8% | 79.4% | 0.0360 | 0.0355 | -0.0005 | n.d. | n.d. | - |
| ens-finale | id | GNDVI | 65.6% | 78.0% | 0.0290 | 0.0284 | -0.0005 | n.d. | n.d. | - |
| ens-finale | id | EVI | 70.7% | 78.8% | 0.0333 | 0.0330 | -0.0003 | n.d. | n.d. | - |
| ens-finale | ood-s | NDVI | 66.7% | 78.5% | 0.0443 | 0.0436 | -0.0007 | n.d. | n.d. | - |
| ens-finale | ood-s | GNDVI | 64.3% | 76.4% | 0.0366 | 0.0358 | -0.0007 | n.d. | n.d. | - |
| ens-finale | ood-s | EVI | 68.0% | 76.6% | 0.0449 | 0.0443 | -0.0006 | n.d. | n.d. | - |
| ens-finale | ood-t | NDVI | 64.6% | 76.5% | 0.0391 | 0.0383 | -0.0008 | n.d. | n.d. | - |
| ens-finale | ood-t | GNDVI | 63.9% | 75.9% | 0.0323 | 0.0316 | -0.0007 | n.d. | n.d. | - |
| ens-finale | ood-t | EVI | 67.0% | 76.2% | 0.0369 | 0.0364 | -0.0005 | n.d. | n.d. | - |
| persistence | val-cubi | NDVI | 80.0% | 81.4% | 0.0395 | 0.0395 | +0.0000 | -0.0001 | +0.0001 | no |
| persistence | val-cubi | GNDVI | 80.1% | 80.8% | 0.0335 | 0.0335 | +0.0000 | -0.0000 | +0.0000 | no |
| persistence | val-cubi | EVI | 80.1% | 81.9% | 0.0357 | 0.0358 | +0.0000 | -0.0001 | +0.0002 | no |
| persistence | id | NDVI | 74.0% | 75.4% | 0.0473 | 0.0473 | -0.0001 | n.d. | n.d. | - |
| persistence | id | GNDVI | 74.9% | 75.7% | 0.0398 | 0.0397 | -0.0000 | n.d. | n.d. | - |
| persistence | id | EVI | 72.6% | 74.7% | 0.0468 | 0.0467 | -0.0001 | n.d. | n.d. | - |
| persistence | ood-s | NDVI | 66.0% | 67.6% | 0.0618 | 0.0616 | -0.0002 | n.d. | n.d. | - |
| persistence | ood-s | GNDVI | 66.4% | 67.3% | 0.0530 | 0.0529 | -0.0001 | n.d. | n.d. | - |
| persistence | ood-s | EVI | 61.2% | 63.5% | 0.0657 | 0.0653 | -0.0004 | n.d. | n.d. | - |
| persistence | ood-t | NDVI | 72.9% | 74.4% | 0.0494 | 0.0493 | -0.0001 | n.d. | n.d. | - |
| persistence | ood-t | GNDVI | 73.8% | 74.5% | 0.0423 | 0.0423 | -0.0000 | n.d. | n.d. | - |
| persistence | ood-t | EVI | 69.6% | 71.8% | 0.0496 | 0.0494 | -0.0002 | n.d. | n.d. | - |
| quantreg | val-cubi | NDVI | 79.8% | 80.2% | 0.0331 | 0.0331 | +0.0000 | -0.0000 | +0.0000 | no |
| quantreg | val-cubi | GNDVI | 79.8% | 80.6% | 0.0274 | 0.0274 | +0.0000 | -0.0000 | +0.0000 | no |
| quantreg | val-cubi | EVI | 79.7% | 78.0% | 0.0305 | 0.0305 | +0.0000 | -0.0000 | +0.0001 | no |
| quantreg | id | NDVI | 77.4% | 77.9% | 0.0405 | 0.0405 | -0.0000 | n.d. | n.d. | - |
| quantreg | id | GNDVI | 76.2% | 77.0% | 0.0327 | 0.0327 | -0.0000 | n.d. | n.d. | - |
| quantreg | id | EVI | 80.4% | 78.7% | 0.0391 | 0.0392 | +0.0000 | n.d. | n.d. | - |
| quantreg | ood-s | NDVI | 72.5% | 72.9% | 0.0524 | 0.0524 | -0.0000 | n.d. | n.d. | - |
| quantreg | ood-s | GNDVI | 70.7% | 71.5% | 0.0432 | 0.0431 | -0.0001 | n.d. | n.d. | - |
| quantreg | ood-s | EVI | 72.2% | 70.4% | 0.0542 | 0.0544 | +0.0002 | n.d. | n.d. | - |
| quantreg | ood-t | NDVI | 74.6% | 75.0% | 0.0426 | 0.0426 | -0.0000 | n.d. | n.d. | - |
| quantreg | ood-t | GNDVI | 73.4% | 74.3% | 0.0351 | 0.0351 | -0.0000 | n.d. | n.d. | - |
| quantreg | ood-t | EVI | 76.6% | 75.0% | 0.0422 | 0.0422 | +0.0001 | n.d. | n.d. | - |
