# Media di train per mese delle variabili E-OBS

Scritto da `python -m src.main meteo-mese` (src/data/weather_fill.py): media sui giorni di storia delle finestre della parte train del train filtrato (validation esclusa), NaN ignorati, scala originale. "giorni" = valori usati per la variabile con meno valori nel mese. È la tabella con cui `model.weather_fill = month` riempie il meteo mancante.

| mese | humidity | solar_irradiance | rainfall | pressure | avg_temperature | min_temperature | max_temperature | giorni |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gen | 79.1594 | 92.3567 | 1.2661 | 1022.9418 | 7.8563 | 3.7909 | 13.2502 | 37362 |
| feb | 70.9297 | 138.9647 | 0.6614 | 1023.8299 | 9.3120 | 3.6718 | 15.9760 | 34529 |
| mar | 63.2260 | 187.0848 | 1.0201 | 1020.5027 | 11.4650 | 5.2947 | 18.3212 | 41093 |
| apr | 69.2612 | 200.1493 | 1.6914 | 1013.7918 | 13.1543 | 7.4357 | 19.0328 | 46874 |
| mag | 65.0326 | 250.8236 | 1.2809 | 1015.2735 | 16.8686 | 10.3579 | 23.3766 | 57228 |
| giu | 65.7297 | 254.4874 | 1.4930 | 1015.3137 | 20.3372 | 14.1702 | 26.5004 | 66217 |
| lug | 64.5173 | 260.5605 | 1.1939 | 1014.3621 | 22.1213 | 15.5745 | 28.6299 | 70375 |
| ago | 63.6457 | 234.3240 | 0.8986 | 1016.0323 | 22.5299 | 15.7726 | 29.4076 | 61073 |
| set | 66.1074 | 191.9152 | 0.8249 | 1018.9325 | 19.3705 | 12.8262 | 26.3296 | 50225 |
| ott | 66.9465 | 147.9674 | 1.3330 | 1017.8666 | 16.6400 | 10.9152 | 23.4817 | 39798 |
| nov | 77.5329 | 96.8049 | 2.5794 | 1017.8127 | 11.6115 | 7.5170 | 16.8596 | 32583 |
| dic | 81.8923 | 79.3525 | 1.3601 | 1026.0581 | 9.0663 | 5.3373 | 14.2843 | 34659 |
