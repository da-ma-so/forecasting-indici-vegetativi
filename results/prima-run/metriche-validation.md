# Prima run: metriche sulla validation

Metriche in scala originale per indice sulla validation (mai id, ood-s, ood-t), calcolate con `python -m src.main prima-run` (src/evaluation/metrics.py). Non servono a scegliere iperparametri: la prima run usa solo una parte di train.

## validation (20040 finestre)

| Modello | Indice | MAE | RMSE | WMAPE | MASE | PINBALL | CRPS | COVERAGE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| persistence | NDVI | 0.0590 | 0.0971 | 0.1273 | 0.9612 | 0.0212 | 0.0424 | 81.8% |
| persistence | GNDVI | 0.0473 | 0.0858 | 0.0936 | 0.9401 | 0.0174 | 0.0349 | 82.2% |
| persistence | EVI | 0.0547 | 0.0924 | 0.1613 | 0.9771 | 0.0198 | 0.0397 | 81.2% |
| quantreg | NDVI | 0.0525 | 0.0859 | 0.1133 | 0.8553 | 0.0179 | 0.0359 | 82.2% |
| quantreg | GNDVI | 0.0413 | 0.0723 | 0.0817 | 0.8201 | 0.0144 | 0.0288 | 82.2% |
| quantreg | EVI | 0.0492 | 0.0816 | 0.1452 | 0.8792 | 0.0168 | 0.0337 | 82.9% |
| prima-run | NDVI | 0.0472 | 0.0750 | 0.1018 | 0.7684 | 0.0158 | 0.0316 | 81.0% |
| prima-run | GNDVI | 0.0364 | 0.0640 | 0.0721 | 0.7235 | 0.0124 | 0.0247 | 81.6% |
| prima-run | EVI | 0.0449 | 0.0756 | 0.1326 | 0.8028 | 0.0152 | 0.0304 | 81.7% |

## val-zone (9537 finestre)

| Modello | Indice | MAE | RMSE | WMAPE | MASE | PINBALL | CRPS | COVERAGE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| persistence | NDVI | 0.0558 | 0.0895 | 0.1138 | 0.9082 | 0.0197 | 0.0394 | 83.8% |
| persistence | GNDVI | 0.0430 | 0.0778 | 0.0827 | 0.8543 | 0.0158 | 0.0315 | 84.9% |
| persistence | EVI | 0.0541 | 0.0900 | 0.1503 | 0.9668 | 0.0193 | 0.0386 | 82.3% |
| quantreg | NDVI | 0.0502 | 0.0801 | 0.1024 | 0.8170 | 0.0171 | 0.0341 | 84.8% |
| quantreg | GNDVI | 0.0381 | 0.0658 | 0.0732 | 0.7562 | 0.0132 | 0.0265 | 84.9% |
| quantreg | EVI | 0.0486 | 0.0803 | 0.1350 | 0.8687 | 0.0167 | 0.0334 | 85.2% |
| prima-run | NDVI | 0.0473 | 0.0719 | 0.0964 | 0.7695 | 0.0157 | 0.0313 | 80.9% |
| prima-run | GNDVI | 0.0346 | 0.0580 | 0.0665 | 0.6864 | 0.0116 | 0.0232 | 82.7% |
| prima-run | EVI | 0.0463 | 0.0762 | 0.1285 | 0.8271 | 0.0155 | 0.0311 | 81.6% |

## val-cubi (10503 finestre)

| Modello | Indice | MAE | RMSE | WMAPE | MASE | PINBALL | CRPS | COVERAGE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| persistence | NDVI | 0.0620 | 0.1034 | 0.1410 | 1.0092 | 0.0225 | 0.0451 | 79.9% |
| persistence | GNDVI | 0.0513 | 0.0926 | 0.1041 | 1.0179 | 0.0190 | 0.0379 | 79.7% |
| persistence | EVI | 0.0552 | 0.0946 | 0.1727 | 0.9864 | 0.0203 | 0.0406 | 80.3% |
| quantreg | NDVI | 0.0547 | 0.0908 | 0.1244 | 0.8901 | 0.0187 | 0.0375 | 79.7% |
| quantreg | GNDVI | 0.0442 | 0.0778 | 0.0898 | 0.8781 | 0.0155 | 0.0310 | 79.7% |
| quantreg | EVI | 0.0497 | 0.0829 | 0.1556 | 0.8887 | 0.0170 | 0.0339 | 80.9% |
| prima-run | NDVI | 0.0471 | 0.0777 | 0.1072 | 0.7673 | 0.0159 | 0.0319 | 81.1% |
| prima-run | GNDVI | 0.0381 | 0.0690 | 0.0774 | 0.7572 | 0.0130 | 0.0261 | 80.6% |
| prima-run | EVI | 0.0437 | 0.0750 | 0.1367 | 0.7807 | 0.0149 | 0.0297 | 81.8% |
