"""Modello a due rami e quantili ordinati (src/models/network.py)."""

import itertools
import math

import pytest
import torch

from conftest import WINDOWS
from src.data import (CLEAR_SKY_COL, HIST_INPUT_INDICES, N_FUT_INPUT, N_HIST_INPUT, collate_windows,
                      last_observed_targets, window_sample)
from src.training.losses import pinball_loss
from src.models.network import (RNN_CELLS, HistoryAttention, HistoryFCN, MLPQuantileModel, RecurrentQuantileModel,
                        TemporalConvNet, _last_passes, build_model,
                        _causal_pad, ordered_quantiles)

QUANTILES = [0.1, 0.5, 0.9]
SOFTPLUS_ONE = math.log(math.e - 1)    # softplus(SOFTPLUS_ONE) = 1


def _batch(area, scaler, windows=range(len(WINDOWS))):
    """Batch del modello (riempito e normalizzato) con le finestre indicate dell'area finta."""
    arrays, meta = area
    return collate_windows([window_sample(arrays, meta, i, "id", scaler=scaler) for i in windows])


def _model(scaler, seed=0, **options):
    torch.manual_seed(seed)
    return RecurrentQuantileModel(scaler, QUANTILES, hidden_size=8, **options).eval()


def _randomize_head(model, seed=1):
    """Pesi casuali anche nell'ultimo strato (che parte da zero), per vedere l'effetto degli input."""
    torch.manual_seed(seed)
    torch.nn.init.normal_(model.head[-1].weight, std=0.5)
    return model


# --- ordered_quantiles: casi calcolati a mano ----------------------------------------

def test_quantili_ordinati_calcolati_a_mano():
    # mediana 0.2; softplus(0) = ln 2 sotto, softplus(SOFTPLUS_ONE) = 1 sopra
    raw = torch.tensor([0.0, 0.2, SOFTPLUS_ONE])
    expected = torch.tensor([0.2 - math.log(2), 0.2, 1.2])
    torch.testing.assert_close(ordered_quantiles(raw, center=1), expected)


def test_quantili_ordinati_con_cinque_livelli():
    # center = 2: le distanze si sommano verso l'esterno (q0 = m - sp(a0) - sp(a1))
    raw = torch.tensor([SOFTPLUS_ONE, SOFTPLUS_ONE, 1.0, 0.0, SOFTPLUS_ONE])
    expected = torch.tensor([-1.0, 0.0, 1.0, 1.0 + math.log(2), 2.0 + math.log(2)])
    torch.testing.assert_close(ordered_quantiles(raw, center=2), expected)


def test_quantili_mai_incrociati_anche_con_valori_estremi():
    torch.manual_seed(0)
    q = ordered_quantiles(torch.randn(1000, 3) * 50, center=1)
    assert (q[:, 0] <= q[:, 1]).all() and (q[:, 1] <= q[:, 2]).all()


def test_distanze_con_exp_a_mano():
    # Con exp: mediana 0.2; exp(0) = 1 sotto, exp(ln 0.5) = 0.5 sopra
    raw = torch.tensor([0.0, 0.2, math.log(0.5)])
    expected = torch.tensor([-0.8, 0.2, 0.7])
    torch.testing.assert_close(ordered_quantiles(raw, center=1, gap_activation="exp"), expected)
    q = ordered_quantiles(torch.randn(1000, 3) * 5, center=1, gap_activation="exp")
    assert (q[:, 0] < q[:, 1]).all() and (q[:, 1] < q[:, 2]).all()
    with pytest.raises(ValueError, match="gap_activation"):
        ordered_quantiles(raw, center=1, gap_activation="relu")


def test_exp_parte_da_un_intervallo_largo_1_invece_di_ln2(scaler):
    # Con la testa a zero: distanza softplus(0) = ln 2 contro exp(0) = 1.
    raw = torch.zeros(3)
    assert ordered_quantiles(raw, 1)[2].item() == pytest.approx(math.log(2))
    assert ordered_quantiles(raw, 1, "exp")[2].item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="gap_activation"):
        _model(scaler, gap_activation="relu")


# --- Modello --------------------------------------------------------------------------

@pytest.mark.parametrize("cell, num_layers, bidirectional",
                         list(itertools.product(["gru", "lstm", "rnn"], [1, 2], [False, True])))
def test_forma_e_ordine_dei_quantili(area, scaler, cell, num_layers, bidirectional):
    model = _randomize_head(_model(scaler, cell=cell, num_layers=num_layers,
                                   bidirectional_future=bidirectional))
    pred = model(_batch(area, scaler))
    assert pred.shape == (len(WINDOWS), 3, 3, len(QUANTILES))
    assert (pred[..., 0] <= pred[..., 1]).all() and (pred[..., 1] <= pred[..., 2]).all()


@pytest.mark.parametrize("history, future", list(itertools.permutations(RNN_CELLS, 2)))
def test_coppie_miste_forward_backward(area, scaler, history, future):
    batch = _batch(area, scaler)
    cfg = {"quantiles": QUANTILES, "model": {
        "cell": "gru", "cell_pair": f"{history}/{future}", "hidden_size": 8, "num_layers": 2,
        "dropout": 0.0, "bidirectional_future": True, "horizon_scale_days": 30.0,
    }}
    model = _randomize_head(build_model(cfg, scaler))
    assert isinstance(model.history_rnn, RNN_CELLS[history])
    assert isinstance(model.future_rnn, RNN_CELLS[future])
    pred = model(batch)
    assert pred.shape == (len(WINDOWS), 3, 3, len(QUANTILES))
    pinball_loss(pred, batch.y, batch.y_mask, QUANTILES).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_non_allenato_prevede_la_persistenza(area, scaler):
    # ultimo strato a zero: mediana = ultimo valore osservato, q0.1 e q0.9 a -ln 2 e +ln 2
    batch = _batch(area, scaler)
    pred = _model(scaler)(batch)
    last = last_observed_targets(batch, scaler)[:, None, :].expand(-1, 3, -1)   # (B, 3, 3)
    torch.testing.assert_close(pred[..., 1], last)
    torch.testing.assert_close(pred[..., 0], last - math.log(2))
    torch.testing.assert_close(pred[..., 2], last + math.log(2))


@pytest.mark.parametrize("cell, bidirectional", [("gru", False), ("lstm", False), ("gru", True)])
def test_il_padding_non_cambia_la_previsione(area, scaler, cell, bidirectional):
    # la finestra 1 è più corta della 0: nel batch insieme ha padding in coda, da sola no
    model = _randomize_head(_model(scaler, cell=cell, bidirectional_future=bidirectional))
    alone = model(_batch(area, scaler, windows=[1]))
    together = model(_batch(area, scaler))
    torch.testing.assert_close(together[1:], alone)


def test_il_futuro_dopo_l_ultimo_target_non_conta_in_avanti(area, scaler):
    # solo in avanti: il giorno del target vede il meteo fino a quel giorno, non oltre
    batch = _batch(area, scaler)
    model = _randomize_head(_model(scaler))
    before = model(batch)
    last_target = int(batch.target_pos[0, -1])
    batch.x_fut[0, last_target + 1:] += 10.0
    torch.testing.assert_close(model(batch), before)


def test_la_storia_cambia_la_previsione(area, scaler):
    # controllo che il ramo della storia sia collegato: cambiare un giorno di meteo cambia l'uscita
    batch = _batch(area, scaler)
    model = _randomize_head(_model(scaler))
    before = model(batch)
    batch.x_hist[0, 0, 0] += 5.0
    assert not torch.allclose(model(batch)[0], before[0])


def test_gradiente_finito_su_tutti_i_parametri(area, scaler):
    batch = _batch(area, scaler)
    model = _model(scaler).train()
    pinball_loss(model(batch), batch.y, batch.y_mask, QUANTILES).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.head[-1].weight.grad.abs().sum() > 0    # l'ultimo strato (a zero) impara


def test_rifiuta_un_batch_grezzo(area, scaler):
    arrays, meta = area
    raw = collate_windows([window_sample(arrays, meta, i, "id") for i in range(len(WINDOWS))])
    with pytest.raises(ValueError, match="riempito e normalizzato"):
        _model(scaler)(raw)


@pytest.mark.parametrize("options, message", [
    ({"cell": "transformer"}, "model.cell"),
    ({"num_layers": 0}, "num_layers"),
])
def test_opzioni_sbagliate(scaler, options, message):
    with pytest.raises(ValueError, match=message):
        RecurrentQuantileModel(scaler, QUANTILES, **options)


@pytest.mark.parametrize("quantiles", [[0.9, 0.5, 0.1], [0.1, 0.9]])
def test_quantili_sbagliati(scaler, quantiles):
    with pytest.raises(ValueError, match="quantiles"):
        RecurrentQuantileModel(scaler, quantiles)


# --- Varianti: TCN, cross-attention, ramo convoluzionale ------------------------------

VARIANTS = [
    {"history_encoder": "tcn"},
    {"history_encoder": "tcn", "cell": "lstm"},
    {"attention": True},
    {"fcn_history": True},
    {"history_encoder": "tcn", "attention": True, "fcn_history": True, "bidirectional_future": True},
    {"gap_activation": "exp"},                                   # distanze con exp
]


@pytest.mark.parametrize("options", VARIANTS)
def test_varianti_forma_e_ordine(area, scaler, options):
    model = _randomize_head(_model(scaler, **options))
    pred = model(_batch(area, scaler))
    assert pred.shape == (len(WINDOWS), 3, 3, len(QUANTILES))
    assert (pred[..., 0] <= pred[..., 1]).all() and (pred[..., 1] <= pred[..., 2]).all()


@pytest.mark.parametrize("options", VARIANTS)
def test_varianti_non_allenate_prevedono_la_persistenza(area, scaler, options):
    batch = _batch(area, scaler)
    pred = _model(scaler, **options)(batch)
    last = last_observed_targets(batch, scaler)[:, None, :].expand(-1, 3, -1)
    torch.testing.assert_close(pred[..., 1], last)


@pytest.mark.parametrize("options", VARIANTS)
def test_varianti_il_padding_non_cambia_la_previsione(area, scaler, options):
    model = _randomize_head(_model(scaler, **options))
    alone = model(_batch(area, scaler, windows=[1]))
    together = model(_batch(area, scaler))
    torch.testing.assert_close(together[1:], alone)


@pytest.mark.parametrize("options", VARIANTS)
def test_varianti_gradiente_finito(area, scaler, options):
    batch = _batch(area, scaler)
    model = _model(scaler, **options).train()
    pinball_loss(model(batch), batch.y, batch.y_mask, QUANTILES).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@pytest.mark.parametrize("options", [{"history_encoder": "tcn"}, {"attention": True},
                                     {"fcn_history": True}])
def test_varianti_la_storia_cambia_la_previsione(area, scaler, options):
    batch = _batch(area, scaler)
    model = _randomize_head(_model(scaler, **options))
    before = model(batch)
    batch.x_hist[0, 0, 0] += 5.0
    assert not torch.allclose(model(batch)[0], before[0])


def test_attenzione_calcolata_a_mano():
    # H = 2, proiezioni = identità (bias 0), scala sqrt(2). Storia di 3 giorni, 2 veri.
    # q = [1, 0]; k = v = [[ln4 * sqrt2, 0], [0, 0], [100, 100]] -> punteggi [ln 4, 0, (padding)]
    # pesi = softmax([ln 4, 0]) = [4/5, 1/5, 0]; contesto = 4/5 * v0 + 1/5 * v1
    attention = HistoryAttention(query_size=2, hidden_size=2)
    for layer in (attention.to_query, attention.to_key):
        torch.nn.init.eye_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    v0 = math.log(4) * math.sqrt(2)
    history = torch.tensor([[[v0, 0.0], [0.0, 0.0], [100.0, 100.0]]])
    context, weights = attention(torch.tensor([[[1.0, 0.0]]]), history, torch.tensor([2]))
    torch.testing.assert_close(weights, torch.tensor([[[0.8, 0.2, 0.0]]]))
    torch.testing.assert_close(context, torch.tensor([[[0.8 * v0, 0.0]]]))


def test_attenzione_pesi_sommano_a_uno_e_ignorano_il_padding():
    torch.manual_seed(0)
    attention = HistoryAttention(query_size=6, hidden_size=4)
    hist_len = torch.tensor([5, 2, 7])
    _, weights = attention(torch.randn(3, 3, 6), torch.randn(3, 7, 4), hist_len)
    torch.testing.assert_close(weights.sum(-1), torch.ones(3, 3))
    for b, n in enumerate(hist_len.tolist()):
        assert (weights[b, :, n:] == 0).all()


def test_tcn_causale_il_futuro_non_cambia_il_passato():
    # cambiare il giorno 6 non cambia le uscite dei giorni 0-5
    torch.manual_seed(0)
    tcn = TemporalConvNet(n_inputs=3, hidden_size=4, dropout=0.0).eval()
    x = torch.randn(2, 10, 3)
    before = tcn(x)
    x[:, 6] += 10.0
    after = tcn(x)
    torch.testing.assert_close(after[:, :6], before[:, :6])
    assert not torch.allclose(after[:, 6:], before[:, 6:])


def test_padding_causale_calcolato_a_mano():
    x = torch.tensor([[[1.0, 2.0, 3.0]]])
    torch.testing.assert_close(_causal_pad(x, 2), torch.tensor([[[0.0, 0.0, 1.0, 2.0, 3.0]]]))


def test_fcn_media_sui_soli_giorni_veri_calcolata_a_mano():
    # convoluzioni ridotte a identità (kernel con 1 al centro, bias 0) su 1 canale:
    # la media sui 2 giorni veri di [2, 4, 100] è 3 (il 100 è padding e non conta)
    fcn = HistoryFCN(n_inputs=1, hidden_size=1)
    for conv in fcn.convs:
        torch.nn.init.zeros_(conv.weight)
        torch.nn.init.zeros_(conv.bias)
        with torch.no_grad():
            conv.weight[0, 0, (conv.kernel_size[0] - 1) // 2] = 1.0
    out = fcn(torch.tensor([[[2.0], [4.0], [100.0]]]), torch.tensor([2]))
    torch.testing.assert_close(out, torch.tensor([[3.0]]))


def test_history_encoder_sbagliato(scaler):
    with pytest.raises(ValueError, match="history_encoder"):
        RecurrentQuantileModel(scaler, QUANTILES, history_encoder="transformer")


# --- MLP non ricorrente (model.type = mlp) --------------------------------------------

def _mlp(scaler, seed=0, **options):
    torch.manual_seed(seed)
    return MLPQuantileModel(scaler, QUANTILES, hidden_size=8, **options).eval()


@pytest.mark.parametrize("num_layers", [1, 2])
def test_mlp_forma_ordine_e_padding(area, scaler, num_layers):
    model = _randomize_head(_mlp(scaler, num_layers=num_layers))
    together = model(_batch(area, scaler))
    assert together.shape == (len(WINDOWS), 3, 3, len(QUANTILES))
    assert (together[..., 0] <= together[..., 1]).all() and (together[..., 1] <= together[..., 2]).all()
    torch.testing.assert_close(together[1:], model(_batch(area, scaler, windows=[1])))


def test_mlp_non_allenato_prevede_la_persistenza(area, scaler):
    batch = _batch(area, scaler)
    last = last_observed_targets(batch, scaler)[:, None, :].expand(-1, 3, -1)
    torch.testing.assert_close(_mlp(scaler)(batch)[..., 1], last)


def test_mlp_gradiente_finito_e_il_futuro_conta(area, scaler):
    batch = _batch(area, scaler)
    model = _mlp(scaler).train()
    pinball_loss(model(batch), batch.y, batch.y_mask, QUANTILES).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    model = _randomize_head(_mlp(scaler))
    before = model(batch)
    batch.x_fut[0, 0, 0] += 5.0
    assert not torch.allclose(model(batch)[0], before[0])


def test_mlp_feature_calcolate_a_mano(area, scaler):
    # media del futuro fino al target = somma dei giorni 0..target_pos / (target_pos + 1)
    batch = _batch(area, scaler, windows=[0])
    features = _mlp(scaler).features(batch)                     # (1, 3, 56)
    assert features.shape == (1, 3, 56)
    pos = int(batch.target_pos[0, 0])
    expected_mean = batch.x_fut[0, :pos + 1].mean(dim=0)
    torch.testing.assert_close(features[0, 0, -N_FUT_INPUT:], expected_mean)
    torch.testing.assert_close(features[0, 0, 10:10 + N_FUT_INPUT], batch.x_fut[0, pos])


def test_ultimi_passaggi_calcolati_a_mano():
    # storia di 6 giorni, clear-sky nei giorni 1, 3 e 4: indici = 10 * giorno + colonna
    x_hist = torch.zeros(1, 6, N_HIST_INPUT)
    for day in (1, 3, 4):
        x_hist[0, day, CLEAR_SKY_COL] = 1
        x_hist[0, day, HIST_INPUT_INDICES] = torch.tensor([10.0 * day, 10.0 * day + 1, 10.0 * day + 2])
    expected = torch.tensor([[10.0, 11.0, 12.0, 30.0, 31.0, 32.0, 40.0, 41.0, 42.0]])
    torch.testing.assert_close(_last_passes(x_hist), expected)


def test_ultimi_passaggi_si_ferma_se_non_sono_tre():
    x_hist = torch.zeros(1, 4, N_HIST_INPUT)
    x_hist[0, 2, CLEAR_SKY_COL] = 1
    with pytest.raises(ValueError, match="clear-sky"):
        _last_passes(x_hist)


def test_build_model_sceglie_il_tipo(scaler):
    cfg = {"quantiles": QUANTILES, "model": {"cell": "gru", "hidden_size": 8, "num_layers": 1, "dropout": 0.0,
                                             "bidirectional_future": False, "horizon_scale_days": 30}}
    assert isinstance(build_model(cfg, scaler), RecurrentQuantileModel)      # senza type: la rete base
    cfg["model"]["type"] = "mlp"
    assert isinstance(build_model(cfg, scaler), MLPQuantileModel)
    cfg["model"]["type"] = "cnn"
    with pytest.raises(ValueError, match="model.type"):
        build_model(cfg, scaler)


# --- Ablazioni: senza residuo, senza orizzonte, fusione per concatenazione ------------

ABLATIONS = [{"residual": False}, {"horizon_input": False}, {"fusion": "concat"},
             {"fusion": "concat", "cell": "lstm", "num_layers": 2, "bidirectional_future": True}]


@pytest.mark.parametrize("options", ABLATIONS)
def test_ablazioni_forma_ordine_padding_e_gradiente(area, scaler, options):
    model = _randomize_head(_model(scaler, **options))
    together = model(_batch(area, scaler))
    assert together.shape == (len(WINDOWS), 3, 3, len(QUANTILES))
    assert (together[..., 0] <= together[..., 1]).all() and (together[..., 1] <= together[..., 2]).all()
    torch.testing.assert_close(together[1:], model(_batch(area, scaler, windows=[1])))
    batch = _batch(area, scaler)
    model.train()
    pinball_loss(model(batch), batch.y, batch.y_mask, QUANTILES).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_senza_residuo_non_allenato_prevede_zero(area, scaler):
    # testa a zero e niente persistenza: mediana 0 (la media dei target normalizzati), q0.1 e q0.9 a -+ln 2
    pred = _model(scaler, residual=False)(_batch(area, scaler))
    torch.testing.assert_close(pred[..., 1], torch.zeros_like(pred[..., 1]))
    torch.testing.assert_close(pred[..., 2], torch.full_like(pred[..., 2], math.log(2)))


def test_fusione_concat_la_storia_arriva_alla_testa(area, scaler):
    batch = _batch(area, scaler)
    model = _randomize_head(_model(scaler, fusion="concat"))
    before = model(batch)
    batch.x_hist[0, 0, 0] += 5.0
    assert not torch.allclose(model(batch)[0], before[0])


@pytest.mark.parametrize("options, message", [
    ({"fusion": "somma"}, "model.fusion"),
    ({"horizon_scale_days": 0}, "horizon_scale_days"),
])
def test_ablazioni_opzioni_sbagliate(scaler, options, message):
    with pytest.raises(ValueError, match=message):
        RecurrentQuantileModel(scaler, QUANTILES, **options)


@pytest.mark.parametrize("quantiles", [[-0.1, 0.5, 1.2], [0.1, 0.5, 0.5, 0.9]])
def test_quantili_fuori_da_zero_uno_o_ripetuti(scaler, quantiles):
    with pytest.raises(ValueError, match="quantiles"):
        RecurrentQuantileModel(scaler, quantiles)


def test_rifiuta_un_batch_con_colonne_sbagliate(area, scaler):
    batch = _batch(area, scaler)
    batch.x_fut = batch.x_fut[..., :-1]
    with pytest.raises(ValueError, match="colonne"):
        _model(scaler)(batch)
