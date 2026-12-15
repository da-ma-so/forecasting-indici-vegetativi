# Tuning: vincitore

Le 5 configurazioni migliori rilanciate con più seed: vince la media più bassa di PINBALL. Spread = massimo - minimo tra i seed della stessa configurazione (rumore).

| Configurazione | Seed | PINBALL medio | min | max | spread |
|---|---:|---:|---:|---:|---:|
| config-22 ★ | 3 | 0.0134 | 0.0133 | 0.0134 | 0.0001 |
| config-19 | 3 | 0.0136 | 0.0136 | 0.0137 | 0.0001 |
| config-17 | 3 | 0.0136 | 0.0135 | 0.0138 | 0.0003 |
| config-24 | 3 | 0.0140 | 0.0138 | 0.0141 | 0.0003 |
| config-29 | 3 | 0.0153 | 0.0139 | 0.0181 | 0.0043 |

**Vincitore: config-22** con model.cell = gru, train.lr = 0.001, model.hidden_size = 128, model.dropout = 0.17, model.num_layers = 2, model.bidirectional_future = True

Checkpoint (seed base): `checkpoints/tuning-tcn/config-22-seed42.pt`

Parametri sul bordo dello spazio di ricerca (il migliore potrebbe essere oltre):
- model.hidden_size = 128 è il valore estremo di [32, 64, 128]
