# Tuning: vincitore

Le 5 configurazioni migliori rilanciate con più seed: vince la media più bassa di PINBALL. Spread = massimo - minimo tra i seed della stessa configurazione (rumore).

| Configurazione | Seed | PINBALL medio | min | max | spread |
|---|---:|---:|---:|---:|---:|
| config-21 ★ | 3 | 0.0137 | 0.0137 | 0.0137 | 0.0000 |
| config-22 | 3 | 0.0138 | 0.0137 | 0.0139 | 0.0002 |
| config-17 | 3 | 0.0138 | 0.0137 | 0.0140 | 0.0003 |
| config-28 | 3 | 0.0138 | 0.0138 | 0.0140 | 0.0003 |
| config-09 | 3 | 0.0139 | 0.0138 | 0.0140 | 0.0002 |

**Vincitore: config-21** con model.cell = rnn, train.lr = 0.00181, model.hidden_size = 128, model.dropout = 0.176, model.num_layers = 2, model.bidirectional_future = False

Checkpoint (seed base): `checkpoints/tuning-mlp/config-21-seed42.pt`

Parametri sul bordo dello spazio di ricerca (il migliore potrebbe essere oltre):
- model.hidden_size = 128 è il valore estremo di [32, 64, 128]
