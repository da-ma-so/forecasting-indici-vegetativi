"""scaler.json di train e controllo di src/data/scaler.py (comando `scaler`).

- report_scaler: per ogni variabile media e deviazione standard del file, media calcolata
  sui dati di train (il file deve corrispondere ai dati) e cosa succede ai valori dopo i
  due passi di standardization_arcsinh:
      z = (x - mean) / sqrt(var + eps)     standardizzazione
      y = arcsinh(z)                       compressione delle code
- check_scaler: verifica inversa(diretta(x)) = x su tutte le finestre degli split.
Risultati commentati in docs/interfaccia-dati.md.
"""

import numpy as np
import torch

from src.data import FEATURE_NAMES, INDEX_NAMES, N_FUT_FEATURES, N_INDICES, list_areas, load_area

# Tolleranze del controllo di andata e ritorno, in deviazioni standard della variabile.
# float32 ha circa 7 cifre significative: per pressure (circa 1017 hPa, dev. st. 6,8)
# un solo arrotondamento vale già circa 1e-5 dev. st., quindi 1e-4 lascia margine.
ROUNDTRIP_TOL = {np.float32: 1e-4, np.float64: 1e-10}

# Previsioni finte per il controllo dell'asse: target normalizzati più questi scarti,
# uno per quantile (0.1, 0.5, 0.9). Il quantile centrale coincide con il target.
FAKE_QUANTILE_OFFSETS = (-0.3, 0.0, 0.3)
MEDIAN = 1

# Soglia dei valori "estremi" nella tabella di report_scaler (in deviazioni standard).
TAIL = 3


def load_values(data_dir, split, dtype):
    """Tutti i valori grezzi di uno split, per i controlli sullo scaler.

    Restituisce (storia, futuro, target): storia (giorni, 21) e futuro (giorni, 18)
    concatenano i giorni di tutte le finestre; target ha forma (finestre, 3, 3).
    """
    hist, fut, targets = [], [], []
    for area in list_areas(data_dir, split):
        arrays, _ = load_area(data_dir, split, area)
        hist.extend(np.asarray(h, dtype=dtype) for h in arrays["history"])
        fut.extend(np.asarray(f, dtype=dtype)[:, :N_FUT_FEATURES] for f in arrays["future"])
        targets.append(np.asarray(arrays["target"], dtype=dtype))
    return np.concatenate(hist), np.concatenate(fut), np.concatenate(targets)


def report_scaler(data_dir, sc, scaler, scaler_split):
    """Stampa il contenuto di scaler.json e l'effetto della trasformazione su train.

    sc: dizionario letto da scaler.json; scaler: lo Scaler costruito da sc;
    scaler_split: lo split da cui viene il file (sempre train).
    """
    print(f"scaler.json di {scaler_split}: mode = {sc['mode']}, eps = {sc['eps']}, "
          f"min_value = {sc['min_value']}, max_value = {sc['max_value']}")
    print(f"  {len(sc['mean'])} feature con mean/var, {len(sc['target_mean'])} target con "
          f"target_mean/target_var")
    hist, _, targets = load_values(data_dir, "train", np.float64)
    targets = targets.reshape(-1, N_INDICES)
    print(f"  dati di train: {len(hist)} giorni di storia, {len(targets)} valori di target per indice\n")
    # Una riga per variabile: (nome, valori grezzi, valori normalizzati, media, dev. st.)
    hist_norm, targets_norm = scaler.features(hist), scaler.targets(targets)
    feature_sd = np.sqrt(scaler.feature_var + scaler.eps)
    target_sd = np.sqrt(scaler.target_var + scaler.eps)
    rows = [(name, hist[:, j], hist_norm[:, j], scaler.feature_mean[j], feature_sd[j])
            for j, name in enumerate(FEATURE_NAMES)]
    rows += [(f"target {name}", targets[:, k], targets_norm[:, k], scaler.target_mean[k], target_sd[k])
             for k, name in enumerate(INDEX_NAMES)]

    print(f"  {'variabile':34s} {'media file':>10s} {'media dati':>10s} {'dev.st.':>8s} | "
          f"{'z min':>6s} {'z max':>6s} {f'|z|>{TAIL}':>6s} | "
          f"{'y min':>6s} {'y max':>6s} {f'|y|>{TAIL}':>6s} {'dev.st. y':>9s}")
    for name, x, y, mean, sd in rows:
        valid = ~np.isnan(x)                      # i NaN non contano (restano NaN anche dopo)
        x, y = x[valid], y[valid]
        z = np.sinh(y)                            # sola standardizzazione, prima dell'arcsinh
        print(f"  {name:34s} {mean:10.3f} {x.mean():10.3f} {sd:8.3f} | "
              f"{z.min():6.2f} {z.max():6.2f} {np.mean(np.abs(z) > TAIL):6.2%} | "
              f"{y.min():6.2f} {y.max():6.2f} {np.mean(np.abs(y) > TAIL):6.2%} {y.std():9.2f}")
    print("\n  z = solo standardizzazione, y = standardizzazione + arcsinh (quello che vede il modello)")
    _report_arcsinh_limits(data_dir, scaler)


def _report_arcsinh_limits(data_dir, scaler, splits=("train", "id")):
    """Cosa NON si conserva con la scala normalizzata (docs/interfaccia-dati.md).

    1. La media: l'inversa della media normalizzata non è la media vera (i quantili, mediana
       compresa, invece si conservano perché la trasformazione è monotona).
    2. Il peso degli indici nella pinball normalizzata: un errore in scala originale vale
       circa errore / dev. st. del target, quindi l'indice con dev. st. più piccola pesa di più.
    """
    print("\n  Limiti della scala arcsinh (target):")
    for split in splits:
        targets = load_values(data_dir, split, np.float64)[2].reshape(-1, N_INDICES)
        back = scaler.targets_inverse(scaler.targets(targets).mean(axis=0))
        # quantili: "inverted_cdf" sceglie un valore osservato, quindi senza interpolazione
        # l'inversa del quantile normalizzato deve coincidere col quantile originale
        levels = [0.1, 0.5, 0.9]
        q_back = scaler.targets_inverse(np.quantile(scaler.targets(targets), levels, axis=0, method="inverted_cdf"))
        q_diff = np.abs(q_back - np.quantile(targets, levels, axis=0, method="inverted_cdf")).max()
        print(f"    {split:5s} quantili 0.1/0.5/0.9: inversa dei quantili normalizzati - quantili veri = "
              f"{q_diff:.1e} al massimo")
        print(f"    {split:5s} media vera " + " ".join(f"{n} {v:.3f}" for n, v in zip(INDEX_NAMES, targets.mean(0)))
              + " | inversa della media normalizzata " + " ".join(f"{n} {v:.3f}" for n, v in zip(INDEX_NAMES, back)))
    weight = 1 / np.sqrt(scaler.target_var + scaler.eps)
    print("    peso nella pinball normalizzata (1/dev. st., in % del totale): "
          + ", ".join(f"{n} {w:.0%}" for n, w in zip(INDEX_NAMES, weight / weight.sum())))



def _roundtrip_error(x, back, sd):
    """Errore massimo |inversa(diretta(x)) - x| in dev. st.; i NaN devono restare NaN."""
    if not np.array_equal(np.isnan(x), np.isnan(back)):
        raise AssertionError("la trasformazione ha cambiato la posizione dei NaN")
    return float(np.nanmax(np.abs(back - x) / sd))


def check_scaler(data_dir, scaler, splits):
    """Controllo di src/data/scaler.py su tutte le finestre degli split indicati.

    Per float32 (come il modello) e float64 verifica che:
    1. inversa(diretta(x)) = x per storia (21 feature), futuro (18) e target (3),
       entro ROUNDTRIP_TOL, con i NaN nelle stesse posizioni;
    2. predictions_inverse usi l'asse giusto: con previsioni finte (target normalizzati
       più FAKE_QUANTILE_OFFSETS sui 3 quantili) il quantile 0.5 torna uguale al target e i
       quantili restano in ordine (la trasformazione è monotona);
    3. NumPy e torch diano lo stesso risultato.
    """
    feature_sd = np.sqrt(scaler.feature_var + scaler.eps)
    target_sd = np.sqrt(scaler.target_var + scaler.eps)
    print(f"  {'split':6s} {'tipo':8s} {'storia':>9s} {'futuro':>9s} {'target':>9s} "
          f"{'q 0.5':>9s} {'torch':>9s}  quantili in ordine")
    for split in splits:
        for dtype in (np.float32, np.float64):
            hist, fut, targets = load_values(data_dir, split, dtype)
            tol = ROUNDTRIP_TOL[dtype]

            # 1. andata e ritorno
            err_hist = _roundtrip_error(hist, scaler.features_inverse(scaler.features(hist)), feature_sd)
            err_fut = _roundtrip_error(fut, scaler.features_inverse(scaler.features(fut)),
                                       feature_sd[:N_FUT_FEATURES])
            targets_norm = scaler.targets(targets)
            err_target = _roundtrip_error(targets, scaler.targets_inverse(targets_norm), target_sd)

            # 2. previsioni (finestre, step, indice, quantile)
            offsets = np.array(FAKE_QUANTILE_OFFSETS, dtype=dtype)
            pred = scaler.predictions_inverse(targets_norm[..., None] + offsets)
            err_median = _roundtrip_error(targets, pred[..., MEDIAN], target_sd)
            ordered = bool(np.all(np.diff(pred, axis=-1) > 0))

            # 3. torch contro NumPy (stesso dtype)
            t_back = scaler.targets_inverse(scaler.targets(torch.from_numpy(targets))).numpy()
            err_torch = _roundtrip_error(scaler.targets_inverse(targets_norm), t_back, target_sd)

            errors = (err_hist, err_fut, err_target, err_median, err_torch)
            print(f"  {split:6s} {np.dtype(dtype).name:8s} " + " ".join(f"{e:9.1e}" for e in errors)
                  + f"  {'ok' if ordered else 'NO'}")
            if max(errors) > tol or not ordered:
                raise AssertionError(f"{split}, {np.dtype(dtype).name}: controllo fallito (tolleranza {tol})")
    print("\n  errori massimi in deviazioni standard della variabile; "
          f"tolleranza {ROUNDTRIP_TOL[np.float32]} (float32), {ROUNDTRIP_TOL[np.float64]} (float64)")
    print("  controlli ok")

