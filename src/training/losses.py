"""Loss per il training.

Pinball loss mascherata sui 9 output (3 indici x 3 quantili).
Scritta da Dario per la baseline di quantile regression, con lo schema
concordato qui sotto. Casi calcolati a mano in tests/test_losses.py.
Perché questa loss e perché sui target normalizzati: docs/modello.md, sezione "Loss".
La maschera sui target è la stessa delle metriche: y_mask del Batch,
True = target MANCANTE. La media si fa con masked_mean di src/data/targets.py,
con empty=0.0 così un batch senza target validi non dà NaN.
"""

import numpy as np
import torch

from src.data.targets import masked_mean


def pinball_values(pred, y, quantiles):
    """Pinball di ogni target e quantile, senza media: (B, 3, 3, Q).

    pred (B, 3, 3, Q) e y (B, 3, 3), entrambi tensori torch o entrambi array NumPy;
    quantiles: Q livelli nell'ordine dell'ultimo asse di pred. È l'unica implementazione
    della formula: la usano la loss (pinball_loss) e le metriche (src/evaluation/metrics.py).
    Dove y è NaN il risultato è NaN: lo escludono masked_mean e y_mask.
    La forma di y deve essere esattamente quella di pred senza l'asse dei quantili:
    altrimenti il broadcasting calcolerebbe un numero sbagliato senza errori (per esempio
    y (3, 3) senza l'asse del batch, o (B, 1, 3) con un solo step).
    """
    if pred.shape[-1] != len(quantiles):
        raise ValueError(f"pred ha {pred.shape[-1]} quantili sull'ultimo asse, ne sono dati {len(quantiles)}")
    if tuple(y.shape) != tuple(pred.shape[:-1]):
        raise ValueError(f"y {tuple(y.shape)} non corrisponde a pred {tuple(pred.shape)}: y deve avere "
                         f"la forma di pred senza l'ultimo asse (i quantili), es. (B, 3, 3) per pred (B, 3, 3, Q)")
    if torch.is_tensor(pred):
        q = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)
        maximum = torch.maximum
    else:
        q = np.asarray(quantiles, dtype=np.float64)
        maximum = np.maximum
    err = y[..., None] - pred                              # (B, 3, 3, Q)
    return maximum(q * err, (q - 1) * err)


def pinball_loss(pred, y, y_mask, quantiles):
    """Media della pinball loss sui soli target validi.

    pred (B, 3, 3, Q), y (B, 3, 3) con NaN dove manca, y_mask (B, 3, 3) True = mancante,
    tutti tensori torch; quantiles: Q livelli (lista o tensore), nell'ordine dell'ultimo
    asse di pred.
    Per ogni quantile q: err = y - pred, loss = max(q * err, (q - 1) * err): sotto-stimare
    costa q, sovra-stimare costa 1 - q, quindi il minimo è proprio il quantile q.
    I target mancanti (NaN) sono esclusi da masked_mean e non danno gradiente.
    Sui target normalizzati la loss pesa ogni indice circa 1 / dev. st. (GNDVI circa 1,5
    volte NDVI) e non coincide con la pinball in scala originale: vedi "Cosa non si
    conserva" in docs/interfaccia-dati.md.
    """
    return masked_mean(pinball_values(pred, y, quantiles), y_mask, empty=0.0)
