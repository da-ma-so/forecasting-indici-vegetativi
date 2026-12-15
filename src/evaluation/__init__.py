"""Valutazione: previsioni salvate, metriche dei docenti, ensemble e calibrazione.

- official_metrics.py: metrics.py dei docenti, copiato senza modifiche
- metrics.py:          adattatore del progetto attorno a official_metrics.py
- predictions.py:      formato del file delle previsioni
- evaluate.py:         comando `evaluate`: previsioni di un checkpoint e tabella comparativa
- ensemble.py:         comando `ensemble`: media delle previsioni di più reti
- calibration.py:      calibrazione degli intervalli attorno alla mediana
- predict.py:          comando `predict`: modello finale su una cartella qualsiasi
"""
