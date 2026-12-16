"""Normalizzazione standardization_arcsinh con le statistiche di train.

    diretta:  y = arcsinh((x - mean) / sqrt(var + eps))
    inversa:  x = sinh(y) * sqrt(var + eps) + mean

A cosa si applica (tabella in docs/interfaccia-dati.md): a TUTTE le variabili,
con le statistiche di scaler.json di train:
- le 21 feature in input (meteo, nubi, calendario, indici passati) con mean[j], var[j];
- i 3 target (e le previsioni, con l'inversa) con target_mean[k], target_var[k].
Le colonne di maschera aggiunte dal formato riempito (0/1) non si trasformano.

Uso tipico:

    scaler = Scaler.from_json(load_scaler(data_dir))   # sempre quello di train
    x_norm = scaler.features(x)                        # (..., 21) storia o (..., 18) futuro
    y_norm = scaler.targets(y)                         # (B, 3, 3): [b, step, indice]
    pred_orig = scaler.predictions_inverse(pred)       # (B, 3, 3, 3): [b, step, indice, quantile]

Tutte le funzioni accettano sia array NumPy sia tensori torch e restituiscono lo stesso
tipo, con lo stesso dtype e sullo stesso device dell'ingresso. I NaN restano NaN.
L'inversa non ritaglia i valori: le metriche devono vedere l'errore vero del modello.

Controllo di andata e ritorno su tutti gli split: `python -m src.main scaler --check`.
Responsabile: Dario. La stessa inversa la usa Sofia per le metriche.
"""

from dataclasses import dataclass

import numpy as np
import torch

from src.data.columns import INDICES, N_FEATURES, N_INDICES, N_QUANTILES


# --- Funzioni base: valgono per qualsiasi variabile -------------------------------

def _like(stat, x):
    """Converte una statistica (array NumPy) nel tipo, dtype e device di x."""
    if isinstance(x, torch.Tensor):
        return torch.as_tensor(stat, dtype=x.dtype, device=x.device)
    return np.asarray(stat, dtype=np.asarray(x).dtype)


def forward(x, mean, var, eps=1e-5):
    """Dalla scala originale alla scala normalizzata.

    mean e var si allineano all'ULTIMO asse di x (regole di broadcasting di NumPy).
    """
    scale = np.sqrt(np.asarray(var, dtype=np.float64) + eps)
    z = (x - _like(mean, x)) / _like(scale, x)
    return torch.asinh(z) if isinstance(z, torch.Tensor) else np.arcsinh(z)


def inverse(y, mean, var, eps=1e-5):
    """Dalla scala normalizzata alla scala originale (inversa esatta di forward)."""
    scale = np.sqrt(np.asarray(var, dtype=np.float64) + eps)
    s = torch.sinh(y) if isinstance(y, torch.Tensor) else np.sinh(y)
    return s * _like(scale, y) + _like(mean, y)


# --- Scaler: le statistiche di train, con un metodo per ogni tipo di dato ----------

@dataclass(frozen=True)
class Scaler:
    """Statistiche di scaler.json di train e trasformazioni con l'asse giusto.

    Ogni metodo sa su quale asse stanno le variabili, così chi lo usa non deve
    ricordarsi quale media va con quale colonna.
    """

    feature_mean: np.ndarray  # (21,)
    feature_var: np.ndarray   # (21,)
    target_mean: np.ndarray   # (3,)
    target_var: np.ndarray    # (3,)
    eps: float

    @classmethod
    def from_json(cls, sc):
        """Costruisce lo Scaler dal dizionario letto da scaler.json (load_scaler)."""
        if sc["mode"] != "standardization_arcsinh":
            raise ValueError(f"mode '{sc['mode']}' non supportato (atteso standardization_arcsinh)")
        out = cls(*(np.asarray(sc[k], dtype=np.float64)
                    for k in ("mean", "var", "target_mean", "target_var")), eps=float(sc["eps"]))
        if out.feature_mean.shape != (N_FEATURES,) or out.target_mean.shape != (N_INDICES,):
            raise ValueError(f"scaler.json: attese {N_FEATURES} feature e {N_INDICES} target, trovate "
                             f"{out.feature_mean.shape} e {out.target_mean.shape}")
        return out

    # Feature: ultimo asse = colonne dei file. Il futuro usa le prime 18 (x_fut),
    # quindi si prendono le statistiche delle prime n colonne.
    def _feature_stats(self, x):
        n = x.shape[-1]
        if n > N_FEATURES:
            raise ValueError(f"ultimo asse di {n} colonne: si normalizzano solo le {N_FEATURES} "
                             "feature grezze, prima di aggiungere le maschere (window_sample con scaler)")
        return self.feature_mean[:n], self.feature_var[:n]

    def features(self, x):
        """Feature in input: (..., 21) storia oppure (..., 18) futuro."""
        return forward(x, *self._feature_stats(x), self.eps)

    def features_inverse(self, x):
        """Inversa di features (serve per i controlli e per leggere gli input)."""
        return inverse(x, *self._feature_stats(x), self.eps)

    def history_indices_inverse(self, x):
        """Indici della storia (..., 3) NDVI, GNDVI, EVI dalla scala normalizzata a quella originale.

        Usa le statistiche delle FEATURE 18-20 (come sono normalizzati in input), non quelle
        dei target. Serve perché nel formato riempito gli indici non stanno più alle colonne
        dei file, quindi features_inverse non saprebbe quali statistiche usare.
        """
        if x.shape[-1] != N_INDICES:
            raise ValueError(f"indici della storia di forma {tuple(x.shape)}: attesa (..., {N_INDICES})")
        return inverse(x, self.feature_mean[INDICES], self.feature_var[INDICES], self.eps)

    # Target: ultimo asse = indice (NDVI, GNDVI, EVI), come y e y_mask del Batch (B, 3, 3).
    # Al massimo 3 dimensioni: un array a 4 dimensioni è una previsione e va passato
    # a predictions_inverse (qui le statistiche finirebbero sull'asse dei quantili).
    def _check_targets(self, y):
        if y.ndim > 3 or y.shape[-1] != N_INDICES:
            raise ValueError(f"target di forma {tuple(y.shape)}: attesa (..., {N_INDICES} indici) con al "
                             "massimo 3 dimensioni, es. (B, 3, 3). Per le previsioni usa predictions_inverse")

    def targets(self, y):
        """Target (..., 3) dalla scala originale a quella normalizzata."""
        self._check_targets(y)
        return forward(y, self.target_mean, self.target_var, self.eps)

    def targets_inverse(self, y):
        """Target (..., 3) dalla scala normalizzata a quella originale."""
        self._check_targets(y)
        return inverse(y, self.target_mean, self.target_var, self.eps)

    # Previsioni: (B, step, indice, quantile), come pred del modello. L'indice è il
    # PENULTIMO asse. Si richiedono esattamente 4 dimensioni perché y (B, 3, 3) ha le
    # stesse ultime due lunghezze e verrebbe trasformato sull'asse sbagliato senza errori.
    def _check_predictions(self, pred):
        if pred.ndim != 4 or pred.shape[-2:] != (N_INDICES, N_QUANTILES):
            raise ValueError(f"previsioni di forma {tuple(pred.shape)}: attesa (B, step, "
                             f"{N_INDICES} indici, {N_QUANTILES} quantili), es. (B, 3, 3, 3)")

    def predictions(self, pred):
        """Previsioni (B, 3, 3, 3) dalla scala originale a quella normalizzata (es. baseline)."""
        self._check_predictions(pred)
        return forward(pred, self.target_mean[:, None], self.target_var[:, None], self.eps)

    def predictions_inverse(self, pred):
        """Previsioni del modello (B, 3, 3, 3) riportate in scala originale per le metriche."""
        self._check_predictions(pred)
        return inverse(pred, self.target_mean[:, None], self.target_var[:, None], self.eps)
