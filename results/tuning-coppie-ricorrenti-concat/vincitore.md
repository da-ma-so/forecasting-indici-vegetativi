# Tuning: vincitore

Le 5 configurazioni migliori rilanciate con più seed: vince la media più bassa di PINBALL. Spread = massimo - minimo tra i seed della stessa configurazione (rumore).

| Configurazione | Seed | PINBALL medio | min | max | spread |
|---|---:|---:|---:|---:|---:|
| config-074 ★ | 3 | 0.0130 | 0.0130 | 0.0130 | 0.0001 |
| config-077 | 3 | 0.0130 | 0.0130 | 0.0131 | 0.0001 |
| config-073 | 3 | 0.0131 | 0.0130 | 0.0131 | 0.0002 |
| config-075 | 3 | 0.0132 | 0.0131 | 0.0132 | 0.0001 |
| config-019 | 3 | 0.0132 | 0.0131 | 0.0133 | 0.0002 |

**Vincitore: config-074** con model.cell_pair = gru/lstm, train.lr = 0.00235, model.hidden_size = 128, model.dropout = 0.275, model.num_layers = 2, model.bidirectional_future = True, model.fusion = concat

Checkpoint (seed base): `checkpoints/tuning-coppie-ricorrenti-concat/config-074-seed42.pt`

Parametri sul bordo dello spazio di ricerca (il migliore potrebbe essere oltre):
- model.hidden_size = 128 è il valore estremo di [32, 64, 128]
