"""Mattoni del training (src/training/train.py): passo, epoca, loss di valutazione, fit, predict."""

import numpy as np
import pytest
import torch

from conftest import WINDOWS
from src.data import collate_windows, window_sample
from src.training.losses import pinball_loss
from src.models.network import RecurrentQuantileModel
from src.training.train import eval_loss, fit, predict, train_epoch, train_step

QUANTILES = [0.1, 0.5, 0.9]


def _batch(area, scaler):
    arrays, meta = area
    return collate_windows([window_sample(arrays, meta, i, "id", scaler=scaler) for i in range(len(WINDOWS))])


def _model(scaler):
    torch.manual_seed(0)
    return RecurrentQuantileModel(scaler, QUANTILES, hidden_size=16, dropout=0.0)


def test_overfit_su_dati_finti(area, scaler):
    """Sanity check di overfit senza DATA/: su 2 finestre finte la loss scende sotto
    il 5% di quella iniziale (stessa soglia del comando overfit sui dati veri)."""
    batch, model = _batch(area, scaler), _model(scaler)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = [train_step(model, batch, optimizer, QUANTILES) for _ in range(300)]
    assert losses[-1] < 0.05 * losses[0]


def test_train_step_restituisce_la_loss_prima_dell_aggiornamento(area, scaler):
    batch, model = _batch(area, scaler), _model(scaler)
    with torch.no_grad():
        before = pinball_loss(model(batch), batch.y, batch.y_mask, QUANTILES).item()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    assert train_step(model, batch, optimizer, QUANTILES) == pytest.approx(before)


def test_epoca_e_valutazione_su_un_loader(area, scaler):
    """train_epoch e eval_loss: media pesata per finestre; con lr 0 coincidono con la loss del batch."""
    batch, model = _batch(area, scaler), _model(scaler)
    with torch.no_grad():
        expected = pinball_loss(model(batch), batch.y, batch.y_mask, QUANTILES).item()
    loader = [batch]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    assert train_epoch(model, loader, optimizer, QUANTILES, "cpu") == pytest.approx(expected)
    assert eval_loss(model, loader, QUANTILES, "cpu") == pytest.approx(expected)
    assert not model.training     # eval_loss lascia il modello in eval (niente dropout)


def test_input_nan_si_ferma(area, scaler):
    """Un NaN in input rende NaN la previsione: lo ferma già masked_mean nella loss."""
    batch, model = _batch(area, scaler), _model(scaler)
    batch.x_hist[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        train_step(model, batch, torch.optim.Adam(model.parameters()), QUANTILES)


class _InfiniteModel(torch.nn.Module):
    """Modello finto che prevede +inf: la loss è infinita (masked_mean non controlla inf)."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, batch):
        return self.weight * torch.full((len(batch.y), 3, 3, 3), float("inf"))


def test_loss_infinita_si_ferma(area, scaler):
    model = _InfiniteModel()
    with pytest.raises(FloatingPointError, match="loss non finita"):
        train_step(model, _batch(area, scaler), torch.optim.Adam(model.parameters()), QUANTILES)


def test_fit_storia_per_epoca(area, scaler):
    """fit: una riga per epoca con train, ogni loader di validation, lr e secondi;
    la validation a fine epoca coincide con eval_loss sullo stesso modello."""
    batch, model = _batch(area, scaler), _model(scaler)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    history = fit(model, [batch], {"val-zone": [batch]}, optimizer, 3, QUANTILES, "cpu")
    assert [row["epoca"] for row in history] == [1, 2, 3]
    assert set(history[0]) == {"epoca", "train", "val-zone", "lr", "secondi"}
    assert history[-1]["val-zone"] == pytest.approx(eval_loss(model, [batch], QUANTILES, "cpu"))
    assert history[-1]["val-zone"] < history[0]["val-zone"]


def test_predict_in_scala_originale(area, scaler):
    """predict = previsione del modello riportata con predictions_inverse, in NumPy;
    a modello non allenato la mediana è l'ultimo valore osservato in scala ORIGINALE."""
    from src.data import last_clear_sky
    batch, model = _batch(area, scaler), _model(scaler)
    pred = predict(model, [batch], scaler, "cpu")
    assert pred.shape == (len(WINDOWS), 3, 3, 3)
    with torch.no_grad():
        expected = scaler.predictions_inverse(model(batch)).numpy()
    np.testing.assert_allclose(pred, expected)
    arrays, meta = area
    for w in range(len(WINDOWS)):
        last = last_clear_sky(window_sample(arrays, meta, w, "id")["x_hist"])     # (3,) scala originale
        np.testing.assert_allclose(pred[w, :, :, 1], np.broadcast_to(last, (3, 3)), rtol=1e-5)


class _ConstantModel(torch.nn.Module):
    """Modello finto con un solo peso w: prevede w × 10 in ogni uscita (B, 3, 3, 3)."""
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(float(weight)))

    def forward(self, batch):
        return self.weight * torch.full((len(batch.y), 3, 3, 3), 10.0)


@pytest.mark.parametrize("max_grad_norm, expected_weight", [(None, -5.0), (1.0, -9.0), (10.0, -5.0)])
def test_gradient_clipping_calcolato_a_mano(area, scaler, max_grad_norm, expected_weight):
    """Caso a mano. Con w = -10 la previsione è -100, sotto ogni target vero: per ogni uscita
    la pinball vale q × (y - p), quindi la derivata rispetto a p è -q. La loss è la media su
    target validi e quantili, e la media di -q su 0.1, 0.5, 0.9 è -0,5; siccome p = 10 w, il
    gradiente di w è 10 × (-0,5) = -5. Con SGD e lr 1 il passo è w - gradiente:
    - senza clipping: w = -10 + 5 = -5;
    - clipping a 1: la norma 5 supera 1, il gradiente diventa -1 e w = -10 + 1 = -9;
    - clipping a 10: la norma 5 è sotto 10, il gradiente non cambia e w = -5."""
    model = _ConstantModel(-10.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    train_step(model, _batch(area, scaler), optimizer, QUANTILES, max_grad_norm)
    assert model.weight.item() == pytest.approx(expected_weight)


@pytest.mark.parametrize("max_grad_norm", [0.0, -1.0])
def test_gradient_clipping_non_positivo_si_ferma(area, scaler, max_grad_norm):
    model = _ConstantModel(-10.0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        train_step(model, _batch(area, scaler), torch.optim.SGD(model.parameters(), lr=1.0),
                   QUANTILES, max_grad_norm)


class _SqrtModel(torch.nn.Module):
    """Modello finto che prevede sqrt(w) × 10: con w = 0 la loss è finita ma la derivata di
    sqrt in 0 è infinita, quindi il gradiente non è finito."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, batch):
        return torch.sqrt(self.weight) * torch.full((len(batch.y), 3, 3, 3), 10.0)


def test_gradiente_non_finito_si_ferma_prima_di_aggiornare(area, scaler):
    model = _SqrtModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        train_step(model, _batch(area, scaler), optimizer, QUANTILES, max_grad_norm=1.0)
    assert model.weight.item() == 0.0      # nessun aggiornamento
