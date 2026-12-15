"""Controlli una tantum su dati, interfaccia e modello, lanciati dai comandi di src/main.py.

- info.py:          conteggi, anni, doppioni, sovrapposizioni tra split (`info`)
- validation.py:    divisione di train in train / val-zone / val-cubi (`valsplit`)
- interface.py:     interfaccia dati su tutte le finestre (`interfaccia`)
- dataloader.py:    dataloader su tutti i batch (`dataloader`)
- target_mask.py:   maschera dei target per loss e metriche (`maschera`)
- normalization.py: statistiche di scaler.json e controllo di src/data/scaler.py (`scaler`)
- history.py:       ultimo valore osservato e giorni ai target (`storia`)
- baselines.py:     previsioni delle baseline (`baseline`)
- model.py:         modello sui dati veri (`modello`)
- overfit.py:       overfit su pochi campioni (`overfit`)
"""
