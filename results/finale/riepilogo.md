# Modello finale

Scritto da `python -m src.main finale` (piano in finale.yaml). Configurazione config-22: model.cell = gru, train.lr = 0.001, model.hidden_size = 128, model.dropout = 0.17, model.num_layers = 2, model.bidirectional_future = True. Ensemble `ens-finale` delle 3 reti qui sotto, poi calibrazione degli intervalli sulle aree escluse (results/calibrazione/escluse.md).

"sha256" è l'impronta del file del checkpoint: chi lo scarica controlla che sia lo stesso. "diff. max pesi" è la massima differenza assoluta con i checkpoint passati a `--confronta` (0 = run riprodotta in modo esatto).

| rete | seed | epoca | loss di validation | sha256 | diff. max pesi |
|---|---:|---:|---|---|---|
| config-22-seed42 | 42 | 17 | 0.068012 | 8f83050f1c07406e5530b33de8ec1b8886504a268caef554ba95b2d9c07a96df | 0 |
| config-22-seed1 | 1 | 15 | 0.067781 | 426999a195d9cc37491fe6ab7c32f2e6e34c6cbd64e103cb031c7d072ef3e373 | 0 |
| config-22-seed2 | 2 | 16 | 0.068040 | ba115c4465be54229e03737c19fa856cac7b1a88879283692bcf85c4a5cdac3d | 0 |

Previsioni del modello finale: `predictions/ens-finale-calibrato/`.
