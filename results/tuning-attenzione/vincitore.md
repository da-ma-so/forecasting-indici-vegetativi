# Tuning: vincitore

Le 5 configurazioni migliori rilanciate con più seed: vince la media più bassa di PINBALL. Spread = massimo - minimo tra i seed della stessa configurazione (rumore).

| Configurazione | Seed | PINBALL medio | min | max | spread |
|---|---:|---:|---:|---:|---:|
| config-22 ★ | 3 | 0.0132 | 0.0132 | 0.0133 | 0.0001 |
| config-29 | 3 | 0.0133 | 0.0132 | 0.0134 | 0.0002 |
| config-05 | 3 | 0.0134 | 0.0134 | 0.0134 | 0.0001 |
| config-23 | 3 | 0.0135 | 0.0134 | 0.0135 | 0.0001 |
| config-28 | 3 | 0.0135 | 0.0134 | 0.0136 | 0.0002 |

**Vincitore: config-22** con model.cell = gru, train.lr = 0.001, model.hidden_size = 128, model.dropout = 0.17, model.num_layers = 2, model.bidirectional_future = True

Checkpoint (seed base): `checkpoints/tuning-attenzione/config-22-seed42.pt`

Parametri sul bordo dello spazio di ricerca (il migliore potrebbe essere oltre):
- model.hidden_size = 128 è il valore estremo di [32, 64, 128]
