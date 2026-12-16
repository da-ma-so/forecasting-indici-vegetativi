"""Modello: rete ricorrente a due rami (storia -> futuro) che prevede i quantili.

Previsione: pred (B, 3, 3, Q) = [finestra, step, indice, quantile], nella scala dei
target normalizzati (come batch.y). Le metriche la riportano in scala originale con
Scaler.predictions_inverse (docs/interfaccia-dati.md).

Architettura (motivazione in docs/modello.md):
1. ramo storia: una rete ricorrente legge la storia giornaliera x_hist (B, T_h, 27);
   il suo stato all'ultimo giorno VERO (hist_len, non il padding) riassume la finestra;
2. ramo futuro: una seconda rete ricorrente parte da quello stato e legge il futuro
   x_fut (B, T_f, 23), cioè meteo (già con rumore) e calendario fino ai target;
   si prende la sua uscita nei 3 giorni dei target (target_pos): (B, 3, H);
3. testa: un piccolo MLP, condiviso dai 3 step, riceve quell'uscita più i giorni
   dall'ultimo passaggio osservato al target (orizzonte, /30) e dà 3 indici x Q valori;
4. residuo sulla persistenza: la testa prevede la VARIAZIONE rispetto all'ultimo valore
   osservato (last_observed_targets), che poi si riaggiunge. La persistenza spiega già
   molto (R² NDVI su train 0,76 allo step 1): il modello impara solo la correzione;
5. quantili ordinati per costruzione (ordered_quantiles): q0.1 <= q0.5 <= q0.9 sempre.

L'ultimo strato della testa parte da pesi nulli: il modello non allenato prevede come
mediana esattamente la persistenza, e il training parte dalla baseline invece che dal caso.

Opzioni (sezione model di config.yaml), da confrontare nel tuning:
cell = gru | lstm | rnn, num_layers, bidirectional_future (il futuro è tutto noto
in input, quindi leggerlo anche all'indietro è lecito), hidden_size, dropout.
Variante con feature extra (Köppen, tipo coltura).

Varianti dell'architettura (spente di default, si confrontano con la rete base sulla
validation; spiegazione in docs/training.md):
- history_encoder = rnn | tcn: chi legge la storia. rnn = la rete ricorrente di cell
  (la base); tcn = rete convoluzionale temporale (convoluzioni causali dilatate con
  connessioni residue, slide 06), il cui stato all'ultimo giorno vero diventa lo stato
  iniziale del ramo futuro;
- attention: nel giorno di ogni target la rete guarda tutti i giorni della storia e ne
  fa una media pesata (cross-attention, slide 09): softmax(q k^T / sqrt(H)) v, con q dal
  ramo futuro e k, v dalle uscite della storia; i giorni di padding hanno peso 0;
- fcn_history: ramo convoluzionale in parallelo sulla storia (stile GRU-FCN, slide 06):
  3 convoluzioni 1D (kernel 8, 5, 3) e media sui giorni veri, aggiunta all'ingresso della testa.
Le due aggiunte entrano solo nella testa, il cui ultimo strato parte da zero: anche con
le varianti il modello non allenato prevede la persistenza.

Ablazioni (una scelta della base tolta o cambiata, per misurare quanto conta):
- residual = false: la rete prevede il valore e non la variazione sull'ultimo osservato;
- horizon_input = false: la testa non riceve i giorni dall'ultimo passaggio al target;
- fusion = concat: fusione intermedia "classica": i due rami lavorano separati (il futuro
  parte da uno stato nullo) e lo stato finale della storia si concatena all'uscita del
  futuro prima della testa, invece di diventare lo stato iniziale del futuro (fusion = state).

Modello di confronto non ricorrente (type = mlp, MLPQuantileModel): un MLP sui riassunti
di lunghezza fissa della finestra, gli stessi tipi di informazione della quantile
regression (ultimi 3 passaggi, orizzonte, stagione e meteo fino al target), con lo
stesso residuo sulla persistenza e gli stessi quantili ordinati. Serve a misurare quanto
conta leggere la storia giorno per giorno rispetto a una rete non lineare sui riassunti.
"""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.data import (CLEAR_SKY_COL, HIST_INPUT_INDICES, N_CLEAR_SKY, N_FUT_INPUT, N_HIST_INPUT,
                      N_INDICES, N_STEPS, days_to_targets, last_observed_targets)

RNN_CELLS = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}
HISTORY_ENCODERS = ("rnn", "tcn")
MODEL_TYPES = ("rnn", "mlp")
FUSIONS = ("state", "concat")
# Funzione che rende positive le distanze tra quantili vicini (ordered_quantiles). softplus è
# la scelta del modello finale; exp è l'alternativa provata (docs/modello.md).
GAP_ACTIVATIONS = {"softplus": nn.functional.softplus, "exp": torch.exp}
MEDIAN = 0.5

# TCN: due convoluzioni causali per blocco, dilatazione raddoppiata a ogni blocco.
# Campo ricettivo = 1 + 2 * (kernel - 1) * somma(dilatazioni) = 1 + 2 * 2 * 63 = 253 giorni,
# più della storia più lunga (126 giorni): l'ultimo giorno vede tutta la storia.
TCN_KERNEL = 3
TCN_DILATIONS = (1, 2, 4, 8, 16, 32)
# Ramo convoluzionale stile GRU-FCN: tre convoluzioni con kernel decrescenti.
FCN_KERNELS = (8, 5, 3)


def ordered_quantiles(raw, center, gap_activation="softplus"):
    """Quantili in ordine crescente a partire da valori liberi: (..., Q) -> (..., Q).

    raw[..., center] è il quantile centrale (la mediana). Gli altri valori diventano
    distanze positive con softplus e si sommano andando verso l'esterno:
        q[center]     = raw[center]
        q[center - 1] = q[center] - softplus(raw[center - 1])
        q[center + 1] = q[center] + softplus(raw[center + 1])   e così via.
    Ogni distanza è > 0, quindi i quantili non si possono incrociare qualunque cosa
    produca la rete. Con Q = 3 e center = 1: [m - sp(a), m, m + sp(b)].
    gap_activation: chiave di GAP_ACTIVATIONS; con "exp" le distanze sono exp(raw).
    """
    if gap_activation not in GAP_ACTIVATIONS:
        raise ValueError(f"model.gap_activation = {gap_activation!r}: usa uno tra {list(GAP_ACTIVATIONS)}")
    gaps = GAP_ACTIVATIONS[gap_activation](raw)
    mid = raw[..., center:center + 1]
    below = mid - gaps[..., :center].flip(-1).cumsum(-1).flip(-1)
    above = mid + gaps[..., center + 1:].cumsum(-1)
    return torch.cat([below, mid, above], dim=-1)


class RecurrentQuantileModel(nn.Module):
    """Rete ricorrente a due rami con residuo sulla persistenza (descrizione nel modulo).

    scaler: Scaler di train, serve a last_observed_targets per riportare l'ultimo valore
        osservato nella scala dei target normalizzati (non è un parametro allenabile).
    quantiles: livelli in ordine crescente, con 0.5 (config.yaml: quantiles).
    """

    def __init__(self, scaler, quantiles, cell="gru", hidden_size=64, num_layers=1,
                 dropout=0.0, bidirectional_future=False, horizon_scale_days=30.0,
                 history_encoder="rnn", attention=False, fcn_history=False,
                 residual=True, horizon_input=True, fusion="state", gap_activation="softplus",
                 future_cell=None):
        super().__init__()
        _check_options(quantiles, cell, num_layers, history_encoder, horizon_scale_days)
        future_cell = cell if future_cell is None else future_cell
        if future_cell not in RNN_CELLS:
            raise ValueError(f"cella del futuro {future_cell!r}: usa una tra {list(RNN_CELLS)}")
        if fusion not in FUSIONS:
            raise ValueError(f"model.fusion = {fusion!r}: usa uno tra {list(FUSIONS)}")
        self.residual, self.horizon_input, self.fusion = residual, horizon_input, fusion
        ordered_quantiles(torch.zeros(1), 0, gap_activation)   # si ferma subito se l'opzione è sbagliata
        self.gap_activation = gap_activation
        self.scaler = scaler
        self.n_quantiles = len(quantiles)
        self.center = list(quantiles).index(MEDIAN)
        self.horizon_scale_days = horizon_scale_days
        self.n_directions = 2 if bidirectional_future else 1
        self.num_layers = num_layers
        self.history_encoder = history_encoder
        self.future_is_lstm = future_cell == "lstm"
        recurrent_dropout = dropout if num_layers > 1 else 0.0   # PyTorch lo applica solo tra strati
        if history_encoder == "rnn":
            self.history_rnn = RNN_CELLS[cell](N_HIST_INPUT, hidden_size, num_layers,
                                               batch_first=True, dropout=recurrent_dropout)
        else:
            self.history_tcn = TemporalConvNet(N_HIST_INPUT, hidden_size, dropout)
            self.tcn_to_state = nn.Linear(hidden_size, hidden_size)
        self.future_rnn = RNN_CELLS[future_cell](
            N_FUT_INPUT, hidden_size, num_layers, batch_first=True,
            dropout=recurrent_dropout, bidirectional=bidirectional_future)
        future_size = hidden_size * self.n_directions
        self.attention = HistoryAttention(future_size, hidden_size) if attention else None
        self.fcn = HistoryFCN(N_HIST_INPUT, hidden_size) if fcn_history else None
        head_input = future_size + (1 if horizon_input else 0)              # +1: orizzonte in giorni
        head_input += hidden_size if fusion == "concat" else 0             # stato finale della storia
        head_input += hidden_size if attention else 0                       # contesto dell'attenzione
        head_input += hidden_size if fcn_history else 0                     # riassunto delle convoluzioni
        self.head = nn.Sequential(
            nn.Linear(head_input, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, N_INDICES * self.n_quantiles),
        )
        nn.init.zeros_(self.head[-1].weight)   # all'inizio: mediana = persistenza
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch):
        """batch: Batch riempito e normalizzato (WindowDataset con scaler) -> (B, 3, 3, Q)."""
        _check_batch(batch)
        history_out, history_state = self._encode_history(batch)    # (B, T_h, H), stato finale
        initial = history_state if self.fusion == "state" else None   # concat: futuro da stato nullo
        at_targets = self._read_future(batch, initial)              # (B, 3, H * direzioni)
        features = [at_targets]
        if self.horizon_input:
            horizon = days_to_targets(batch).to(at_targets.dtype) / self.horizon_scale_days
            features.append(horizon[..., None])
        if self.fusion == "concat":
            last_layer = (history_state[0] if isinstance(history_state, tuple) else history_state)[-1]   # (B, H)
            features.append(last_layer[:, None, :].expand(-1, at_targets.shape[1], -1))
        if self.attention is not None:
            context, _ = self.attention(at_targets, history_out, batch.hist_len)   # (B, 3, H)
            features.append(context)
        if self.fcn is not None:
            summary = self.fcn(batch.x_hist, batch.hist_len)                       # (B, H)
            features.append(summary[:, None, :].expand(-1, at_targets.shape[1], -1))
        raw = self.head(torch.cat(features, dim=-1))                           # (B, 3, 3 * Q)
        if not self.residual:          # ablazione: il valore stesso, nella scala dei target normalizzati
            return ordered_quantiles(raw.view(*raw.shape[:2], N_INDICES, -1), self.center, self.gap_activation)
        return quantiles_on_persistence(raw, batch, self.scaler, self.center, self.gap_activation)

    def _encode_history(self, batch):
        """Legge la storia: uscite giorno per giorno (B, T_h, H) e stato all'ultimo giorno vero.

        Lo stato ha forma (strati, B, H), o (h, c) per LSTM, ed è lo stato iniziale del futuro.
        Con la rete ricorrente, pack_padded_sequence la fa fermare a hist_len per ogni finestra:
        i giorni di padding in coda non entrano nello stato (out[:, -1] sarebbe sbagliato senza
        errori). Con la TCN le convoluzioni sono causali: il giorno t vede solo i giorni <= t,
        quindi il padding in coda non cambia l'uscita all'ultimo giorno vero.
        """
        total = batch.x_hist.shape[1]
        if self.history_encoder == "rnn":
            out, state = self.history_rnn(_pack(batch.x_hist, batch.hist_len))
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=total)
            return out, state
        out = self.history_tcn(batch.x_hist)                                  # (B, T_h, H)
        rows = torch.arange(len(out), device=out.device)
        last = out[rows, batch.hist_len.to(out.device) - 1]                    # (B, H)
        h = torch.tanh(self.tcn_to_state(last))     # nello stesso intervallo (-1, 1) degli stati ricorrenti
        h = h[None].expand(self.num_layers, -1, -1).contiguous()               # (strati, B, H)
        return out, h

    def _read_future(self, batch, history_state):
        """Uscita del ramo futuro nei 3 giorni dei target: (B, 3, H * direzioni).

        history_state None = stato iniziale nullo (fusion = concat)."""
        initial = None
        if history_state is not None:
            h, c = history_state if isinstance(history_state, tuple) else (history_state, None)
            # La LSTM richiede anche c. Se l'encoder produce solo h, c parte da zero.
            if self.future_is_lstm:
                initial = (h, torch.zeros_like(h) if c is None else c)
            else:
                initial = h
            initial = _repeat_directions(initial, self.n_directions)
        out, _ = self.future_rnn(_pack(batch.x_fut, batch.fut_len), initial)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=batch.x_fut.shape[1])
        rows = torch.arange(len(out), device=out.device)[:, None]                # (B, 1)
        return out[rows, batch.target_pos]


def quantiles_on_persistence(raw, batch, scaler, center, gap_activation="softplus"):
    """Uscita della testa (B, 3, 3 * Q) -> quantili (B, 3, 3, Q) attorno alla persistenza.

    I valori liberi diventano variazioni ordinate (ordered_quantiles) e si sommano
    all'ultimo valore osservato: con la testa a zero la mediana è la persistenza.
    """
    raw = raw.view(*raw.shape[:2], N_INDICES, -1)                           # (B, 3, 3, Q)
    delta = ordered_quantiles(raw, center, gap_activation)
    last = last_observed_targets(batch, scaler)                             # (B, 3)
    return last[:, None, :, None] + delta


class MLPQuantileModel(nn.Module):
    """MLP non ricorrente sui riassunti della finestra, per confronto con la rete ricorrente.

    Per ogni step, l'ingresso (2 * 23 + 10 = 56 valori) è:
    - i 3 indici degli ultimi N_CLEAR_SKY passaggi clear-sky della storia (9 valori,
      uguali nei 3 step): livello e tendenza;
    - i giorni dall'ultimo passaggio al target, / horizon_scale_days: l'orizzonte;
    - la riga del futuro nel giorno del target (meteo e calendario, quindi la stagione);
    - la media del futuro dal primo giorno al target (il meteo fino a quel giorno).
    Poi num_layers strati Linear -> ReLU -> Dropout e l'ultimo strato a zero, con lo
    stesso residuo sulla persistenza e gli stessi quantili ordinati della rete ricorrente.
    Il padding non entra mai: si leggono solo giorni <= target_pos < fut_len.
    """

    def __init__(self, scaler, quantiles, hidden_size=64, num_layers=1, dropout=0.0,
                 horizon_scale_days=30.0):
        super().__init__()
        _check_options(quantiles, "gru", num_layers, horizon_scale_days=horizon_scale_days)
        self.scaler = scaler
        self.center = list(quantiles).index(MEDIAN)
        self.horizon_scale_days = horizon_scale_days
        layers, size = [], N_CLEAR_SKY * N_INDICES + 1 + 2 * N_FUT_INPUT
        for _ in range(num_layers):
            layers += [nn.Linear(size, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden_size
        layers.append(nn.Linear(size, N_INDICES * len(quantiles)))
        self.head = nn.Sequential(*layers)
        nn.init.zeros_(self.head[-1].weight)   # all'inizio: mediana = persistenza
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch):
        """batch: Batch riempito e normalizzato -> (B, 3, 3, Q)."""
        _check_batch(batch)
        return quantiles_on_persistence(self.head(self.features(batch)), batch, self.scaler, self.center)

    def features(self, batch):
        """Riassunti di lunghezza fissa per ogni step: (B, 3, 56)."""
        n_steps = batch.target_pos.shape[1]
        past = _last_passes(batch.x_hist)[:, None, :].expand(-1, n_steps, -1)        # (B, 3, 9)
        horizon = days_to_targets(batch).to(batch.x_fut.dtype)[..., None] / self.horizon_scale_days
        rows = torch.arange(len(batch.x_fut), device=batch.x_fut.device)[:, None]   # (B, 1)
        at_target = batch.x_fut[rows, batch.target_pos]                             # (B, 3, 23)
        running_sum = batch.x_fut.cumsum(dim=1)[rows, batch.target_pos]             # (B, 3, 23)
        mean_to_target = running_sum / (batch.target_pos + 1)[..., None].to(running_sum.dtype)
        return torch.cat([past, horizon, at_target, mean_to_target], dim=-1)


def build_model(cfg, scaler):
    """Costruisce il modello con le opzioni della sezione model di config.yaml."""
    m = cfg["model"]
    model_type = m.get("type", "rnn")
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model.type = {model_type!r}: usa uno tra {list(MODEL_TYPES)}")
    if model_type == "mlp":
        if "cell_pair" in m:
            raise ValueError("model.cell_pair richiede una rete ricorrente")
        if m.get("gap_activation", "softplus") != "softplus":
            raise ValueError("model.gap_activation vale solo per la rete ricorrente: l'MLP usa softplus")
        return MLPQuantileModel(scaler, cfg["quantiles"], hidden_size=m["hidden_size"],
                                num_layers=m["num_layers"], dropout=m["dropout"],
                                horizon_scale_days=m["horizon_scale_days"])
    # Le varianti hanno un valore di default: le configurazioni e i checkpoint salvati prima
    # che esistessero (senza queste chiavi) ricostruiscono la rete base.
    history_cell = future_cell = m["cell"]
    if "cell_pair" in m:
        pair = m["cell_pair"]
        cells = pair.split("/") if isinstance(pair, str) else []
        if len(cells) != 2 or any(cell not in RNN_CELLS for cell in cells):
            raise ValueError(f"model.cell_pair = {pair!r}: usa 'passato/futuro' con {list(RNN_CELLS)}")
        history_cell, future_cell = cells
    return RecurrentQuantileModel(
        scaler, cfg["quantiles"], cell=history_cell, future_cell=future_cell, hidden_size=m["hidden_size"],
        num_layers=m["num_layers"], dropout=m["dropout"],
        bidirectional_future=m["bidirectional_future"], horizon_scale_days=m["horizon_scale_days"],
        history_encoder=m.get("history_encoder", "rnn"), attention=m.get("attention", False),
        fcn_history=m.get("fcn_history", False), residual=m.get("residual", True),
        horizon_input=m.get("horizon_input", True), fusion=m.get("fusion", "state"),
        gap_activation=m.get("gap_activation", "softplus"))


# --- Blocchi delle varianti -----------------------------------------------------------

class TemporalConvNet(nn.Module):
    """TCN sulla storia: (B, T, C_in) -> (B, T, H), uscita causale giorno per giorno.

    Ogni blocco ha due convoluzioni causali dilatate (kernel TCN_KERNEL) con ReLU e dropout,
    più una connessione residua (convoluzione 1x1 se cambia il numero di canali).
    Causale: il padding si mette solo a sinistra, (kernel - 1) * dilatazione giorni, così il
    giorno t non vede mai i giorni dopo t (né il padding in coda).
    """

    def __init__(self, n_inputs, hidden_size, dropout):
        super().__init__()
        self.blocks = nn.ModuleList(
            _TemporalBlock(n_inputs if i == 0 else hidden_size, hidden_size, d, dropout)
            for i, d in enumerate(TCN_DILATIONS))

    def forward(self, x):
        x = x.transpose(1, 2)                  # Conv1d vuole (B, canali, giorni)
        for block in self.blocks:
            x = block(x)
        return x.transpose(1, 2)


class _TemporalBlock(nn.Module):
    """Un blocco della TCN: relu(conv(conv(x)) + residuo), con convoluzioni causali."""

    def __init__(self, n_inputs, n_outputs, dilation, dropout):
        super().__init__()
        self.left_pad = (TCN_KERNEL - 1) * dilation
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, TCN_KERNEL, dilation=dilation)
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, TCN_KERNEL, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else nn.Identity()

    def forward(self, x):                                       # (B, C, T)
        out = self.dropout(torch.relu(self.conv1(_causal_pad(x, self.left_pad))))
        out = self.dropout(torch.relu(self.conv2(_causal_pad(out, self.left_pad))))
        return torch.relu(out + self.residual(x))


class HistoryAttention(nn.Module):
    """Cross-attention dal giorno di ogni target verso i giorni della storia.

    query (B, S, D) = uscita del ramo futuro nei giorni dei target;
    history (B, T, H) = uscite della storia giorno per giorno.
    q = W_q query, k = W_k history, v = history; pesi = softmax(q k^T / sqrt(H)) sui giorni,
    con i giorni t >= hist_len (padding) esclusi (punteggio -inf, quindi peso 0).
    Restituisce il contesto (B, S, H) = media pesata delle uscite e i pesi (B, S, T).
    """

    def __init__(self, query_size, hidden_size):
        super().__init__()
        self.to_query = nn.Linear(query_size, hidden_size)
        self.to_key = nn.Linear(hidden_size, hidden_size)
        self.scale = hidden_size ** 0.5

    def forward(self, query, history, hist_len):
        q = self.to_query(query)                                        # (B, S, H)
        k = self.to_key(history)                                        # (B, T, H)
        scores = q @ k.transpose(1, 2) / self.scale                     # (B, S, T)
        padding = ~_valid_days(hist_len, history.shape[1], history.device)    # (B, T)
        scores = scores.masked_fill(padding[:, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return weights @ history, weights


class HistoryFCN(nn.Module):
    """Ramo convoluzionale stile GRU-FCN sulla storia: (B, T, C_in) -> (B, H).

    Tre convoluzioni 1D (kernel FCN_KERNELS, padding "same") con ReLU, poi la media sui
    giorni veri (global average pooling con maschera). Dopo ogni strato i giorni di padding
    si rimettono a 0, come lo zero-padding della convoluzione: così la previsione non dipende
    da quanto padding c'è in coda. Niente batch normalization: le statistiche
    mescolerebbero giorni veri e padding.
    """

    def __init__(self, n_inputs, hidden_size):
        super().__init__()
        sizes = [n_inputs] + [hidden_size] * len(FCN_KERNELS)
        self.convs = nn.ModuleList(
            nn.Conv1d(c_in, c_out, k, padding="same")
            for c_in, c_out, k in zip(sizes[:-1], sizes[1:], FCN_KERNELS))

    def forward(self, x, hist_len):
        valid = _valid_days(hist_len, x.shape[1], x.device)[:, None, :].to(x.dtype)   # (B, 1, T)
        out = x.transpose(1, 2) * valid
        for conv in self.convs:
            out = torch.relu(conv(out)) * valid
        return out.sum(-1) / valid.sum(-1)                                   # (B, H)


# --- Funzioni di supporto -----------------------------------------------------------

def _pack(x, lengths):
    """Sequenze con padding in coda -> PackedSequence (le lunghezze devono stare su CPU)."""
    return pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)


def _repeat_directions(state, n_directions):
    """Stato della storia come stato iniziale del futuro, ripetuto per ogni direzione.

    Lo stato di PyTorch ha forma (strati * direzioni, B, H), ordinato per strato e poi per
    direzione: con il futuro bidirezionale ogni strato riceve lo stesso stato due volte.
    """
    if isinstance(state, tuple):                       # LSTM: (h, c)
        return tuple(_repeat_directions(s, n_directions) for s in state)
    return state.repeat_interleave(n_directions, dim=0)


def _last_passes(x_hist):
    """Indici dei passaggi clear-sky della storia riempita, dal più vecchio: (B, T, 27) -> (B, 9).

    Ogni finestra ha esattamente N_CLEAR_SKY giorni clear-sky nella storia (il padding non
    lo è mai): se non è così si ferma, perché le colonne cambierebbero significato.
    """
    clear = x_hist[..., CLEAR_SKY_COL] == 1                                    # (B, T)
    counts = clear.sum(-1)
    if bool((counts != N_CLEAR_SKY).any()):
        raise ValueError(f"giorni clear-sky nella storia: {sorted(set(counts.tolist()))}, "
                         f"attesi esattamente {N_CLEAR_SKY} per finestra")
    day = torch.arange(clear.shape[1], device=x_hist.device)
    days = torch.where(clear, day, torch.full_like(day, -1)).topk(N_CLEAR_SKY, dim=-1).values
    days = days.flip(-1)                                                        # dal più vecchio
    rows = torch.arange(len(x_hist), device=x_hist.device)[:, None]
    return x_hist[rows, days][..., HIST_INPUT_INDICES].flatten(1)              # (B, 3 * 3)


def _causal_pad(x, left):
    """Zeri solo a sinistra sull'asse dei giorni: (B, C, T) -> (B, C, T + left)."""
    return nn.functional.pad(x, (left, 0))


def _valid_days(hist_len, total, device):
    """Maschera dei giorni veri della storia: (B, T), True per t < hist_len."""
    return torch.arange(total, device=device)[None, :] < hist_len.to(device)[:, None]


def _check_options(quantiles, cell, num_layers, history_encoder="rnn", horizon_scale_days=30.0):
    """Controlli sulla configurazione, con un messaggio che dice cosa usare."""
    if not all(0 < q < 1 for q in quantiles) or len(set(quantiles)) != len(quantiles):
        raise ValueError(f"quantiles = {quantiles}: servono livelli diversi tra loro, strettamente tra 0 e 1")
    if not (math.isfinite(horizon_scale_days) and horizon_scale_days > 0):
        raise ValueError(f"model.horizon_scale_days = {horizon_scale_days}: deve essere un numero positivo")
    if history_encoder not in HISTORY_ENCODERS:
        raise ValueError(f"model.history_encoder = {history_encoder!r}: usa uno tra "
                         f"{list(HISTORY_ENCODERS)}")
    if cell not in RNN_CELLS:
        raise ValueError(f"model.cell = {cell!r}: usa uno tra {sorted(RNN_CELLS)}")
    if num_layers < 1:
        raise ValueError(f"model.num_layers = {num_layers}: serve almeno 1 strato")
    if list(quantiles) != sorted(quantiles) or MEDIAN not in quantiles:
        raise ValueError(f"quantiles = {quantiles}: servono livelli in ordine crescente con "
                         f"{MEDIAN} (il quantile centrale da cui si costruiscono gli altri)")


def _check_batch(batch):
    """Il modello accetta solo il formato del modello: riempito (27 / 23 colonne) e normalizzato."""
    if not (batch.filled and batch.normalized):
        raise ValueError("il modello vuole un batch riempito e normalizzato: usa WindowDataset "
                         "con lo scaler di train (o window_sample(..., scaler=scaler))")
    widths = (batch.x_hist.shape[-1], batch.x_fut.shape[-1], batch.target_pos.shape[-1])
    if widths != (N_HIST_INPUT, N_FUT_INPUT, N_STEPS):
        raise ValueError(f"batch con colonne storia/futuro e target {widths}: attese "
                         f"{(N_HIST_INPUT, N_FUT_INPUT, N_STEPS)}")
