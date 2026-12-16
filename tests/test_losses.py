"""pinball_loss (src/training/losses.py): valori calcolati a mano, gradiente e batch senza target."""

import pytest
import torch

from src.training.losses import pinball_loss

QUANTILES = [0.1, 0.5, 0.9]


def test_valore_calcolato_a_mano():
    """y = 1 ovunque; previsioni 0.9 / 1.0 / 1.3 per i quantili 0.1 / 0.5 / 0.9.
    err = y - pred = 0.1, 0, -0.3; pinball = max(q·err, (q-1)·err):
    q=0.1 -> max(0.01, -0.09) = 0.01; q=0.5 -> 0; q=0.9 -> max(-0.27, 0.03) = 0.03.
    Media sui 3 quantili (uguale per tutti i 9 target): 0.04 / 3."""
    y = torch.ones(1, 3, 3)
    pred = torch.tensor([0.9, 1.0, 1.3]).expand(1, 3, 3, 3)
    loss = pinball_loss(pred, y, torch.zeros(1, 3, 3, dtype=torch.bool), QUANTILES)
    assert loss.item() == pytest.approx(0.04 / 3)


def test_sotto_e_sovra_stima_pesate_q_e_1_meno_q():
    """Stesso errore 0.2: sotto-stimare costa q·0.2, sovra-stimare (1-q)·0.2."""
    y = torch.ones(1, 3, 3)
    no_mask = torch.zeros(1, 3, 3, dtype=torch.bool)
    for q in QUANTILES:
        under = pinball_loss(torch.full((1, 3, 3, 1), 0.8), y, no_mask, [q])
        over = pinball_loss(torch.full((1, 3, 3, 1), 1.2), y, no_mask, [q])
        assert under.item() == pytest.approx(q * 0.2)
        assert over.item() == pytest.approx((1 - q) * 0.2)


def test_target_nan_esclusi_e_gradiente_finito():
    """Target 0..17 con 3 mancanti (NaN), pred = 0: la pinball del quantile q vale q·t,
    quindi la media è (0.1+0.5+0.9)/3 · media dei validi = 0.5 · 124/15."""
    y = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
    y_mask = torch.zeros(2, 3, 3, dtype=torch.bool)
    y_mask[0, 0, 0] = y_mask[1, 2, 0] = y_mask[1, 1, 2] = True
    y[y_mask] = float("nan")
    pred = torch.zeros(2, 3, 3, 3, requires_grad=True)
    loss = pinball_loss(pred, y, y_mask, QUANTILES)
    assert loss.item() == pytest.approx(0.5 * 124 / 15)
    loss.backward()
    assert torch.isfinite(pred.grad).all(), "gradiente NaN con target NaN"
    assert not pred.grad[y_mask].any(), "gradiente diverso da 0 su un target mancante"
    assert pred.grad[~y_mask].abs().sum() > 0, "gradiente nullo sui target validi"


def test_batch_tutto_mancante_loss_zero_senza_nan():
    y = torch.full((2, 3, 3), float("nan"))
    pred = torch.zeros(2, 3, 3, 3, requires_grad=True)
    loss = pinball_loss(pred, y, torch.ones(2, 3, 3, dtype=torch.bool), QUANTILES)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(pred.grad).all() and not pred.grad.any()


def test_numero_di_quantili_sbagliato():
    with pytest.raises(ValueError):
        pinball_loss(torch.zeros(1, 3, 3, 2), torch.ones(1, 3, 3), torch.zeros(1, 3, 3, dtype=torch.bool),
                     QUANTILES)


# --- 9 uscite diverse, forme, modello --------------------------------------

def _distinct_case():
    """Un caso con un valore diverso per ogni step s, indice k e quantile q (B = 1).

    y[s, k] = 0.1·(3s + k), cioè 0.0 ... 0.8;
    pred[s, k, q] = y[s, k] + (s + 1)·d[q], con d = (-0.2, +0.1, +0.3) per q = 0.1, 0.5, 0.9.
    Errore err = y - pred = -(s + 1)·d[q], quindi pinball = max(q·err, (q - 1)·err):
      q=0.1: err = +0.2(s+1) -> 0.1·0.2(s+1) = 0.02(s+1)
      q=0.5: err = -0.1(s+1) -> 0.5·0.1(s+1) = 0.05(s+1)
      q=0.9: err = -0.3(s+1) -> 0.1·0.3(s+1) = 0.03(s+1)
    Media sui 3 quantili per target: 0.10(s+1)/3, cioè 1/30, 2/30, 3/30 per gli step 0, 1, 2.
    Il target (s=2, k=1) manca: y NaN e pred enorme (100), che non deve contare.
    Media sugli 8 target validi: (3·1 + 3·2 + 2·3)/30 / 8 = 15/240 = 0.0625.
    """
    y = (0.1 * torch.arange(9, dtype=torch.float32)).reshape(1, 3, 3)
    d = torch.tensor([-0.2, 0.1, 0.3])
    step = torch.arange(1, 4, dtype=torch.float32)[None, :, None, None]       # (1, 3, 1, 1): s + 1
    pred = y[..., None] + step * d
    y_mask = torch.zeros(1, 3, 3, dtype=torch.bool)
    y_mask[0, 2, 1] = True
    y[y_mask] = float("nan")
    pred[0, 2, 1] = 100.0
    return pred, y, y_mask


def test_valore_a_mano_con_nove_uscite_diverse():
    pred, y, y_mask = _distinct_case()
    assert pinball_loss(pred, y, y_mask, QUANTILES).item() == pytest.approx(0.0625)


@pytest.mark.parametrize("swap", [(1, 2), (2, 3), (1, 3)], ids=["step-indice", "indice-quantile", "step-quantile"])
def test_assi_scambiati_cambiano_il_risultato(swap):
    """Se il modello mettesse gli assi in un altro ordine, la loss cambierebbe: il caso
    a mano sopra se ne accorge (con valori uguali per tutti i target non succederebbe)."""
    pred, y, y_mask = _distinct_case()
    swapped = pred.transpose(*swap)
    assert pinball_loss(swapped, y, y_mask, QUANTILES).item() != pytest.approx(0.0625)


@pytest.mark.parametrize("y_shape", [(3, 3), (4, 1, 3), (1, 3, 3), (4, 3, 3, 1)])
def test_forma_di_y_sbagliata(y_shape):
    """Prima del controllo queste forme passavano per broadcasting e davano 0.5 senza errori."""
    pred = torch.zeros(4, 3, 3, 3)
    with pytest.raises(ValueError, match="non corrisponde a pred"):
        pinball_loss(pred, torch.ones(y_shape), torch.zeros(4, 3, 3, dtype=torch.bool), QUANTILES)


def test_maschera_di_forma_sbagliata():
    with pytest.raises(ValueError, match="y_mask"):
        pinball_loss(torch.zeros(4, 3, 3, 3), torch.ones(4, 3, 3), torch.zeros(3, 3, dtype=torch.bool), QUANTILES)


def test_loss_sull_uscita_del_modello(area, scaler):
    """Con il modello vero: la loss è uno scalare finito e, a modello non allenato
    (mediana = persistenza, q0.1 e q0.9 a -ln 2 e +ln 2), coincide con la stessa
    previsione costruita a mano da last_observed_targets."""
    import math
    from src.data import collate_windows, last_observed_targets, window_sample
    from src.models.network import RecurrentQuantileModel

    arrays, meta = area
    batch = collate_windows([window_sample(arrays, meta, i, "id", scaler=scaler) for i in range(2)])
    torch.manual_seed(0)
    model = RecurrentQuantileModel(scaler, QUANTILES, hidden_size=8)
    loss = pinball_loss(model(batch), batch.y, batch.y_mask, QUANTILES)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.requires_grad

    last = last_observed_targets(batch, scaler)[:, None, :, None]                 # (B, 1, 3, 1)
    by_hand = (last + torch.tensor([-math.log(2), 0.0, math.log(2)])).expand(-1, 3, -1, -1)
    assert loss.item() == pytest.approx(pinball_loss(by_hand, batch.y, batch.y_mask, QUANTILES).item())
