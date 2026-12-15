"""Analisi esplorativa del dataset.

Si lancia con `python -m src.main eda`: stampa le tabelle e salva i grafici in
docs/figure/eda/. Le conclusioni sono in docs/analisi-dataset.md.

Tutto in scala originale (dati grezzi, nessuna normalizzazione). train = tutto lo
split dei docenti, validation compresa (scelta di Dario). Gli altri split
servono solo per confrontare le distribuzioni: non si sceglie niente in base a loro.

Per ogni finestra si tiene una riga di "riassunto" (collect_split): target, indici
osservati nei 3 passaggi clear-sky della storia, date, lunghezze, meteo medio di
storia e futuro. Per le relazioni tra feature meteo si usa un campione di giorni.
"""

import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.reporting.style import (BLUES, DIVERGING, SPLIT_COLOR, SPLIT_STYLE, TEXT, TEXT2,
                                add_title, colormap, density, hide_spines, pyplot,
                                split_legend, style_axes)
from src.data import (EOBS, INDEX_NAMES, INDICES, N_CLEAR_SKY, N_INDICES, N_STEPS, SHORT_NAMES,
                      SPLITS, TIME_VARYING, WIND, list_areas, load_area)

METEO_NAMES = SHORT_NAMES[TIME_VARYING]  # wind, 7 meteo E-OBS, 3 nubi
# Le stesse colonne come lista di indici. Selezionare con una lista crea una copia (in
# ordine di memoria diverso da una slice): NumPy somma i valori nello stesso ordine di
# quando sono stati fatti i grafici in docs/figure/eda/, che così restano identici fino
# all'ultima cifra. Con la slice le medie in float32 cambierebbero nell'ultima cifra.
METEO_COLS = list(range(TIME_VARYING.start, TIME_VARYING.stop))
STEPS = range(1, N_STEPS + 1)            # step dei target come appaiono nei nomi delle colonne (1-3)
MONTH_LETTERS = list("GFMAMGLASOND")  # iniziali dei mesi per gli assi


@dataclass
class EdaData:
    """Dati comuni a tutti i grafici: riassunto per finestra e campione di giorni di train."""
    df: pd.DataFrame        # una riga per finestra, tutti gli split (collect_split)
    days: np.ndarray        # campione di giorni di train, colonne TIME_VARYING
    by: dict                # {split: righe di df di quello split}
    train: pd.DataFrame     # righe di train

    @classmethod
    def build(cls, df, days):
        by = {s: df[df["split"] == s] for s in SPLITS}
        return cls(df=df, days=days, by=by, train=by["train"])


# --- Raccolta dei dati -------------------------------------------------------

def _days(timestamps):
    """Lista di timestamp (stringhe) -> array di giorni (datetime64[D])."""
    return np.array([str(t)[:10] for t in timestamps], dtype="datetime64[D]")


def collect_split(data_dir, split, day_sample=2000, seed=0):
    """Riassunto per finestra di uno split (DataFrame) e campione di giorni di storia.

    Colonne del DataFrame (una riga per finestra):
    - y_<indice>_<step>: target (step 1-3); obs_<indice>_<k>: indice osservato nel
      passaggio clear-sky k (1-3) della storia; last_<indice> = obs_<indice>_3
    - gap_<step>: giorni dall'ultimo passaggio osservato al target dello step
    - obs_gap_1, obs_gap_2: giorni tra i passaggi osservati; tgt_gap_1, tgt_gap_2: tra i target
    - hist_len, fut_len: giorni di storia e futuro
    - h_<feature>, f_<feature>: media (senza NaN) del meteo in storia e futuro
    - month, doy: mese e giorno dell'anno del primo target; climate, area; cube: minicubo (csv)
    - wind_zero: quota dei giorni di storia con vento esattamente 0; hist_month: AAAA-MM di inizio
    Il campione di giorni (array giorni x 11, colonne TIME_VARYING) serve per le relazioni tra feature meteo:
    al massimo `day_sample` giorni di storia per area, scelti a caso.
    Terzo risultato: Series minicubo -> quota dei suoi giorni di storia DISTINTI con vento 0
    (le finestre dello stesso minicubo si sovrappongono: ogni giorno conta una volta).
    """
    rng = np.random.default_rng(seed)
    rows, days = [], []
    cube_wind_zero = {}   # minicubo -> {giorno: vento == 0}
    for area in list_areas(data_dir, split):
        arrays, meta = load_area(data_dir, split, area)
        recs = meta["metadata_records"]
        area_days = []
        for i, h in enumerate(arrays["history"]):
            idx = h[:, INDICES]
            obs_pos = np.flatnonzero(~np.isnan(idx).any(1))  # i 3 giorni clear-sky
            h_days = _days(arrays["history_timestamps"][i])
            cube_wind_zero.setdefault(recs[i]["csv"], {}).update(zip(h_days.tolist(), h[:, WIND] == 0))
            t_days = _days(arrays["target_timestamps"][i])
            obs_days = h_days[obs_pos]
            y = arrays["target"][i]
            f = arrays["future"][i]
            r = {"area": area, "cube": recs[i]["csv"], "climate": recs[i]["climate"],
                 "wind_zero": float((h[:, WIND] == 0).mean()),  # vento esattamente 0 (sospetto mancante)
                 "hist_month": str(h_days[0])[:7],
                 "hist_len": len(h), "fut_len": len(f),
                 "month": int(str(t_days[0])[5:7]),
                 "doy": int((t_days[0] - t_days[0].astype("datetime64[Y]")).astype(int)) + 1}
            for k, name in enumerate(INDEX_NAMES):
                for s in range(N_STEPS):
                    r[f"y_{name}_{s + 1}"] = y[s, k]
                for c in range(N_CLEAR_SKY):
                    r[f"obs_{name}_{c + 1}"] = idx[obs_pos[c], k]
                r[f"last_{name}"] = idx[obs_pos[-1], k]
            for s in range(N_STEPS):
                r[f"gap_{s + 1}"] = int((t_days[s] - obs_days[-1]).astype(int))
            for c in range(N_CLEAR_SKY - 1):
                r[f"obs_gap_{c + 1}"] = int((obs_days[c + 1] - obs_days[c]).astype(int))
            for s in range(N_STEPS - 1):
                r[f"tgt_gap_{s + 1}"] = int((t_days[s + 1] - t_days[s]).astype(int))
            h_meteo, f_meteo = h[:, METEO_COLS], f[:, METEO_COLS]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # media di una colonna tutta NaN -> NaN
                hm = np.nanmean(h_meteo, 0)
                fm = np.nanmean(f_meteo, 0)
            for k, name in enumerate(METEO_NAMES):
                r[f"h_{name}"] = hm[k]
                r[f"f_{name}"] = fm[k]
            rows.append(r)
            area_days.append(h_meteo)
        all_days = np.concatenate(area_days)
        take = rng.choice(len(all_days), min(day_sample, len(all_days)), replace=False)
        days.append(all_days[take])
    cube_zero = pd.Series({cube: np.mean(list(d.values())) for cube, d in cube_wind_zero.items()})
    return pd.DataFrame(rows), np.concatenate(days), cube_zero


# --- Tabelle -------------------------------------------------------------------

def table_lengths(df):
    """Giorni di storia e futuro, distanze tra passaggi: mediana [min, max] per split."""
    out = {}
    for split, d in df.groupby("split", sort=False):
        out[split] = {c: f"{d[c].median():.0f} [{d[c].min()}, {d[c].max()}]"
                      for c in ("hist_len", "fut_len", "obs_gap_1", "tgt_gap_1", "gap_1", "gap_3")}
    return pd.DataFrame(out).T


def table_indices(df):
    """Media e deviazione standard dei target per split e indice (tutti gli step)."""
    out = {}
    for split, d in df.groupby("split", sort=False):
        for name in INDEX_NAMES:
            v = d[[f"y_{name}_{s}" for s in STEPS]].to_numpy().ravel()
            out.setdefault(split, {})[name] = f"{v.mean():.3f} ± {v.std():.3f}"
    return pd.DataFrame(out).T


def table_persistence(df):
    """Forza della persistenza (prevedere l'ultimo valore osservato), per split, indice e step.

    MAE della persistenza; R2 = 1 - MSE(persistenza) / varianza del target;
    rapporto std(variazione) / std(target): se < 1 la variazione è più piccola del
    livello, quindi può convenire far prevedere al modello la variazione.
    """
    rows = []
    for split, d in df.groupby("split", sort=False):
        for name in INDEX_NAMES:
            last = d[f"last_{name}"].to_numpy()
            for s in STEPS:
                y = d[f"y_{name}_{s}"].to_numpy()
                err = y - last
                rows.append({"split": split, "indice": name, "step": s,
                             "MAE": np.abs(err).mean(),
                             "R2": 1 - (err ** 2).mean() / y.var(),
                             "std_var/std_y": err.std() / y.std()})
    return pd.DataFrame(rows)


def table_trend(df):
    """La tendenza della storia continua nel futuro? Correlazione tra la variazione
    osservata (ultimo - primo passaggio) e la variazione futura (target - ultimo)."""
    out = {}
    for split, d in df.groupby("split", sort=False):
        for name in INDEX_NAMES:
            past = d[f"obs_{name}_3"] - d[f"obs_{name}_1"]
            out.setdefault(split, {})[name] = np.corrcoef(past, d[f"y_{name}_3"] - d[f"last_{name}"])[0, 1]
    return pd.DataFrame(out).T


def spearman_table(df):
    """Correlazioni di Spearman su train: predittori (righe) contro livello e variazione
    dei target (colonne). Livello = media dei 3 step; variazione = livello - ultimo osservato."""
    d = df[df["split"] == "train"]
    pred = {}
    for name in INDEX_NAMES:
        pred[f"ultimo {name}"] = d[f"last_{name}"]
    for name in INDEX_NAMES:
        pred[f"tendenza {name}"] = d[f"obs_{name}_3"] - d[f"obs_{name}_1"]
    for name in METEO_NAMES:
        pred[f"storia {name}"] = d[f"h_{name}"]
    for name in METEO_NAMES:
        pred[f"futuro {name}"] = d[f"f_{name}"]
    pred["giorno anno sin"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    pred["giorno anno cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    pred["giorni al target"] = d[["gap_1", "gap_2", "gap_3"]].mean(1)
    tgt = {}
    for name in INDEX_NAMES:
        tgt[f"livello {name}"] = d[[f"y_{name}_{s}" for s in STEPS]].mean(1)
    for name in INDEX_NAMES:
        tgt[f"variazione {name}"] = tgt[f"livello {name}"] - d[f"last_{name}"]
    all_ = pd.concat([pd.DataFrame(pred), pd.DataFrame(tgt)], axis=1)
    corr = all_.corr(method="spearman")  # coppie con NaN escluse riga per riga
    return corr.loc[list(pred), list(tgt)]


# Tabelle della sezione 8 (vento a 0), che motivano l'esclusione di wind dall'input del
# modello (EXCLUDED_INPUTS in src/data/columns.py).

# Il vento nei file è arrotondato all'intero (m/s; il valore positivo più piccolo è 1):
# uno 0 isolato può essere una vera giornata di calma (< 0,5 m/s). Sotto questa quota di
# giorni a 0 un minicubo ha solo "zeri isolati"; da questa quota in su "un periodo a 0".
CALM_ZERO_SHARE = 0.10


def table_zero_wind_cubes(cube_zero):
    """Minicubi per split secondo la quota dei loro giorni di storia con vento 0.

    cube_zero: {split: Series minicubo -> quota di giorni distinti con vento 0}
    (collect_wind_cubes). Gruppi: "mai 0"; "zeri isolati" (sotto CALM_ZERO_SHARE,
    plausibili giorni di calma); "periodo a 0" (da CALM_ZERO_SHARE in su, ma non tutti);
    "tutto a 0" (dato mancante per tutto il minicubo). Se "periodo a 0" è quasi vuoto,
    il dato mancante riguarda minicubi interi e non si recupera dalle altre finestre.
    """
    rows = {}
    for split, z in cube_zero.items():
        rows[split] = {"minicubi": len(z), "mai 0": int((z == 0).sum()),
                       "zeri isolati": int(((z > 0) & (z < CALM_ZERO_SHARE)).sum()),
                       "periodo a 0": int(((z >= CALM_ZERO_SHARE) & (z < 1)).sum()),
                       "tutto a 0": int((z == 1).sum())}
    return pd.DataFrame(rows).T


def table_zero_wind_climate(df):
    """% di finestre con vento a 0 in tutta la storia, per clima di Köppen (righe) e split.

    Se la quota dipende molto dal clima, la maschera del vento indica la regione più
    che il dato mancante. Colonna "finestre train": per leggere il peso di ogni clima.
    """
    zero = df.assign(all_zero=100 * (df["wind_zero"] == 1))
    tab = zero.pivot_table(index="climate", columns="split", values="all_zero", aggfunc="mean")
    tab = tab[[s for s in SPLITS if s in tab.columns]].round(0)
    tab.insert(0, "finestre train", df[df["split"] == "train"]["climate"].value_counts())
    return tab.sort_values("finestre train", ascending=False)


def wind_change_spearman(df, index="NDVI"):
    """Spearman tra il meteo medio del futuro e la variazione dell'indice (step 3 - ultimo),
    sulle finestre di train con vento sempre positivo: quanto è informativo il vento
    rispetto alle altre variabili meteo, calcolate allo stesso modo."""
    d = df[(df["split"] == "train") & (df["wind_zero"] == 0)]
    change = d[f"y_{index}_3"] - d[f"last_{index}"]
    return len(d), {name: d[f"f_{name}"].corr(change, method="spearman") for name in METEO_NAMES[:EOBS.stop]}


def imputation_tables(days):
    """Relazioni tra feature meteo nei giorni di train (per l'imputazione).

    r2: quanto ogni feature meteo E-OBS (EOBS, colonne 1-7) si ricostruisce con una regressione
        lineare dalle altre feature meteo e nubi dello stesso giorno (solo giorni completi).
        wind è escluso dai predittori: in train vale spesso 0 per un dato mancante (grafico 14);
    co_missing[i, j]: % dei giorni senza la feature i in cui manca anche la j.
    """
    eobs_names = METEO_NAMES[EOBS]
    complete = days[~np.isnan(days).any(1)]
    r2 = {}
    for j, name in zip(range(EOBS.start, EOBS.stop), eobs_names):
        X = np.delete(complete, [WIND, j], 1)  # senza wind e senza la feature stessa
        A = np.c_[X, np.ones(len(X))]
        y = complete[:, j]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2[name] = 1 - ((A @ coef - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    nan = np.isnan(days[:, EOBS])
    n = len(eobs_names)
    co = np.full((n, n), np.nan)
    for i in range(n):
        if nan[:, i].any():
            co[i] = 100 * nan[nan[:, i]].mean(0)
    return pd.Series(r2), pd.DataFrame(co, index=eobs_names, columns=eobs_names)


# --- Grafici: una funzione per grafico, elencate in FIGURES ---------------------

def fig_01_lengths(data):
    """Lunghezze di storia e futuro."""
    plt = pyplot()
    by = data.by
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, col, label in zip(axes, ("hist_len", "fut_len"), ("giorni di storia", "giorni di futuro")):
        density(ax, {s: by[s][col].to_numpy(float) for s in SPLITS}, bins=np.arange(8.5, 130, 5))
        ax.set_xlabel(label, fontsize=9, color=TEXT2)
        style_axes(ax)
    axes[0].set_ylabel("densità", fontsize=9, color=TEXT2)
    split_legend(axes[1])
    add_title(fig, "Lunghezza delle finestre in giorni")
    return fig


def fig_02_cadence(data):
    """Cadenza dei passaggi clear-sky."""
    plt = pyplot()
    by = data.by
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    gap_cols = ("obs_gap_1", "obs_gap_2", "tgt_gap_1", "tgt_gap_2")
    gaps = {s: np.concatenate([by[s][c].to_numpy(float) for c in gap_cols]) for s in SPLITS}
    density(axes[0], gaps, bins=np.arange(2.5, 60, 5))
    axes[0].set_xlabel("giorni tra due passaggi clear-sky consecutivi", fontsize=9, color=TEXT2)
    axes[0].set_ylabel("densità", fontsize=9, color=TEXT2)
    width = 0.2
    for j, s in enumerate(SPLITS):
        med = [by[s][f"gap_{k}"].median() for k in STEPS]
        bars = axes[1].bar(np.arange(N_STEPS) + (j - 1.5) * width, med, width * 0.9, color=SPLIT_COLOR[s], label=s)
        axes[1].bar_label(bars, fmt="%.0f", fontsize=7, color=TEXT2, padding=1)
    axes[1].set_xticks(range(N_STEPS), [f"step {k}" for k in STEPS])
    axes[1].set_ylabel("giorni (mediana)", fontsize=9, color=TEXT2)
    axes[1].set_title("dall'ultimo passaggio osservato al target", fontsize=9, color=TEXT2)
    for ax in axes:
        style_axes(ax)
    split_legend(axes[1], ncols=2)
    add_title(fig, "Cadenza dei passaggi clear-sky")
    return fig


def fig_03_index_distribution(data):
    """Distribuzione dei target."""
    plt = pyplot()
    by = data.by
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, name in zip(axes, INDEX_NAMES):
        vals = {s: by[s][[f"y_{name}_{k}" for k in STEPS]].to_numpy().ravel() for s in SPLITS}
        lo, hi = np.nanpercentile(np.concatenate(list(vals.values())), [0.5, 99.5])
        density(ax, vals, bins=np.linspace(lo, hi, 50))
        ax.set_xlabel(name, fontsize=9, color=TEXT2)
        style_axes(ax)
    axes[0].set_ylabel("densità", fontsize=9, color=TEXT2)
    split_legend(axes[0])
    add_title(fig, "Distribuzione dei target (scala originale)")
    return fig


def fig_04_weather_distribution(data):
    """Distribuzione del meteo (box 5-25-50-75-95 percentile), un pannello per feature."""
    plt = pyplot()
    by = data.by
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.5))
    for ax, name in zip(axes.flat, METEO_NAMES):
        values = [by[s][f"h_{name}"].dropna().to_numpy() for s in SPLITS]
        bp = ax.boxplot(values, whis=(5, 95), showfliers=False, widths=0.6, patch_artist=True,
                        medianprops={"color": TEXT, "lw": 1.5})
        for patch, s in zip(bp["boxes"], SPLITS):
            patch.set_facecolor(SPLIT_COLOR[s])
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, 5), SPLITS, fontsize=7)
        ax.set_title(name, fontsize=9, color=TEXT)
        style_axes(ax)
    axes.flat[-1].axis("off")
    add_title(fig, "Meteo e nubi: media della storia di ogni finestra, per split",
              "Box: 25-75 percentile, linea: mediana, baffi: 5-95 percentile.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    return fig


def fig_05_index_relations(data):
    """Relazioni tra i 3 indici (train)."""
    plt = pyplot()
    d = data.train
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (a, b) in zip(axes, (("NDVI", "GNDVI"), ("NDVI", "EVI"), ("GNDVI", "EVI"))):
        x, y = d[f"y_{a}_1"].to_numpy(), d[f"y_{b}_1"].to_numpy()
        ax.hexbin(x, y, gridsize=60, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        ax.set_xlabel(a, fontsize=9, color=TEXT2)
        ax.set_ylabel(b, fontsize=9, color=TEXT2)
        ax.set_title(f"r = {np.corrcoef(x, y)[0, 1]:.3f}", fontsize=9, color=TEXT)
        style_axes(ax, grid_axis=None)
    add_title(fig, "Relazioni tra i 3 indici (train, target dello step 1)",
              "Colore: numero di finestre (scala log).")
    return fig


def fig_06_spearman(data):
    """Correlazioni di Spearman (train)."""
    plt = pyplot()
    df = data.df
    corr = spearman_table(df)
    fig, ax = plt.subplots(figsize=(7.5, 10))
    ax.imshow(corr.to_numpy(), cmap=colormap("div", DIVERGING), vmin=-1, vmax=1, aspect="auto")
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.65 else TEXT)
    ax.set_xticks(range(corr.shape[1]), corr.columns, rotation=30, ha="left", fontsize=8)
    ax.set_yticks(range(corr.shape[0]), corr.index, fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, colors=TEXT2)
    # righe: ultimo, tendenza (3 + 3), meteo della storia e del futuro (11 + 11), calendario;
    # colonne: livello (3) e variazione (3). Linee bianche tra i gruppi.
    for y in np.cumsum([N_INDICES, N_INDICES, len(METEO_NAMES), len(METEO_NAMES)]) - 0.5:
        ax.axhline(y, color="white", lw=3)
    ax.axvline(N_INDICES - 0.5, color="white", lw=3)
    hide_spines(ax)
    add_title(fig, "Correlazione di Spearman con i target (train)",
              "Livello = media dei 3 step; variazione = livello - ultimo osservato. "
              "Meteo = media su storia o futuro. Blu positivo, rosso negativo.")
    return fig


def fig_07_persistence(data):
    """Persistenza: target contro ultimo osservato (train, NDVI)."""
    plt = pyplot()
    d = data.train
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    x = d["last_NDVI"].to_numpy()
    for ax, s in zip(axes, STEPS):
        y = d[f"y_NDVI_{s}"].to_numpy()
        ax.hexbin(x, y, gridsize=60, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        lim = (np.percentile(x, 0.5), np.percentile(x, 99.5))
        ax.plot(lim, lim, color=TEXT2, lw=1, ls="--")
        r2 = 1 - ((y - x) ** 2).mean() / y.var()
        ax.set_title(f"step {s}: R² persistenza = {r2:.2f}", fontsize=9, color=TEXT)
        ax.set_xlabel("ultimo NDVI osservato", fontsize=9, color=TEXT2)
        style_axes(ax, grid_axis=None)
    axes[0].set_ylabel("NDVI target", fontsize=9, color=TEXT2)
    add_title(fig, "Persistenza: il target somiglia all'ultimo valore osservato? (train, NDVI)",
              "Linea tratteggiata: target = ultimo osservato.")
    return fig


def fig_08_persistence_error(data):
    """Errore della persistenza per step e split, e contro i giorni di distanza."""
    plt = pyplot()
    df, by = data.df, data.by
    pers = table_persistence(df)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    width = 0.2
    p = pers[pers["indice"] == "NDVI"]
    for j, s in enumerate(SPLITS):
        v = p[p["split"] == s]["MAE"].to_numpy()
        bars = axes[0].bar(np.arange(N_STEPS) + (j - 1.5) * width, v, width * 0.9, color=SPLIT_COLOR[s], label=s)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=6, color=TEXT2, padding=1)
    axes[0].set_xticks(range(N_STEPS), [f"step {k}" for k in STEPS])
    axes[0].set_ylabel("MAE della persistenza (NDVI)", fontsize=9, color=TEXT2)
    split_legend(axes[0], ncols=2)
    bins = np.arange(0, 75, 5)
    for s in SPLITS:
        g = np.concatenate([by[s][f"gap_{k}"].to_numpy() for k in STEPS])
        e = np.concatenate([np.abs(by[s][f"y_NDVI_{k}"] - by[s]["last_NDVI"]).to_numpy() for k in STEPS])
        idx = np.digitize(g, bins)
        mids, vals = [], []
        for b in range(1, len(bins)):
            m = idx == b
            if m.sum() >= 50:
                mids.append(bins[b - 1] + 2.5)
                vals.append(e[m].mean())
        axes[1].plot(mids, vals, color=SPLIT_COLOR[s], ls=SPLIT_STYLE[s], lw=2, marker="o", ms=4, label=s)
    axes[1].set_xlabel("giorni dall'ultimo passaggio osservato", fontsize=9, color=TEXT2)
    axes[1].set_ylabel("errore medio |target - ultimo|", fontsize=9, color=TEXT2)
    for ax in axes:
        style_axes(ax)
    add_title(fig, "Errore della persistenza (NDVI)", "A destra: classi di 5 giorni con almeno 50 casi.")
    return fig


def fig_09_change(data):
    """Distribuzione della variazione (target - ultimo osservato)."""
    plt = pyplot()
    by = data.by
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, s_ in zip(axes, STEPS):
        vals = {s: (by[s][f"y_NDVI_{s_}"] - by[s]["last_NDVI"]).to_numpy() for s in SPLITS}
        density(ax, vals, bins=np.linspace(-0.4, 0.4, 60))
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel(f"variazione NDVI allo step {s_}", fontsize=9, color=TEXT2)
        style_axes(ax)
    axes[0].set_ylabel("densità", fontsize=9, color=TEXT2)
    split_legend(axes[0])
    add_title(fig, "Variazione dell'NDVI rispetto all'ultimo valore osservato")
    return fig


def fig_10_seasonality(data):
    """Stagionalità per clima (train)."""
    plt = pyplot()
    by, d = data.by, data.train
    clim_counts = d["climate"].value_counts()
    top = [c for c in clim_counts.index if c != "unknown"][:6]
    clim_colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for c, col in zip(top, clim_colors):
        m = d[d["climate"] == c].groupby("month")["y_NDVI_1"].median()
        axes[0].plot(m.index, m.to_numpy(), color=col, lw=2, marker="o", ms=3,
                     label=f"{c} ({clim_counts[c]:,})".replace(",", "."))
    axes[0].set_title("train, per clima di Köppen (6 più frequenti)", fontsize=9, color=TEXT2)
    axes[0].legend(frameon=False, fontsize=7, ncols=2, labelcolor=TEXT)
    for s in SPLITS:
        m = by[s].groupby("month")["y_NDVI_1"].median()
        axes[1].plot(m.index, m.to_numpy(), color=SPLIT_COLOR[s], ls=SPLIT_STYLE[s], lw=2,
                     marker="o", ms=3, label=s)
    axes[1].set_title("per split", fontsize=9, color=TEXT2)
    split_legend(axes[1])
    for ax in axes:
        ax.set_xticks(range(1, 13), MONTH_LETTERS)
        ax.set_ylabel("NDVI mediano", fontsize=9, color=TEXT2)
        style_axes(ax)
    add_title(fig, "Stagionalità: NDVI mediano per mese del target",
              "Mesi senza finestre non hanno punto (i dati coprono soprattutto la stagione vegetativa).")
    return fig


def fig_11_windows_per_month(data):
    """Quante finestre per mese (copertura stagionale)."""
    plt = pyplot()
    by = data.by
    fig, ax = plt.subplots(figsize=(9, 3))
    width = 0.2
    for j, s in enumerate(SPLITS):
        share = by[s]["month"].value_counts(normalize=True).reindex(range(1, 13), fill_value=0) * 100
        ax.bar(np.arange(1, 13) + (j - 1.5) * width, share.to_numpy(), width * 0.9, color=SPLIT_COLOR[s], label=s)
    ax.set_xticks(range(1, 13), MONTH_LETTERS)
    ax.set_ylabel("% delle finestre", fontsize=9, color=TEXT2)
    style_axes(ax)
    split_legend(ax, ncols=4)
    add_title(fig, "Mese del primo target: quante finestre per mese")
    return fig


def fig_12_weather_change(data):
    """Meteo futuro e variazione dell'NDVI (train): classi di quantili."""
    plt = pyplot()
    d = data.train
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    delta = (d[[f"y_NDVI_{k}" for k in STEPS]].mean(1) - d["last_NDVI"]).to_numpy()
    for ax, name in zip(axes, ("rainfall", "t_avg", "solar_irr", "humidity")):
        x = d[f"f_{name}"].to_numpy()
        ok = np.isfinite(x)
        qs = np.unique(np.nanpercentile(x[ok], np.linspace(0, 100, 11)))
        idx = np.clip(np.digitize(x[ok], qs[1:-1]), 0, len(qs) - 2)
        mids = [np.median(x[ok][idx == b]) for b in range(len(qs) - 1)]
        med = [np.median(delta[ok][idx == b]) for b in range(len(qs) - 1)]
        q25 = [np.percentile(delta[ok][idx == b], 25) for b in range(len(qs) - 1)]
        q75 = [np.percentile(delta[ok][idx == b], 75) for b in range(len(qs) - 1)]
        ax.fill_between(mids, q25, q75, color="#cce3fd", lw=0)
        ax.plot(mids, med, color="#257de0", lw=2, marker="o", ms=4)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel(f"{name} medio nel futuro", fontsize=9, color=TEXT2)
        style_axes(ax)
    axes[0].set_ylabel("variazione NDVI", fontsize=9, color=TEXT2)
    add_title(fig, "Il meteo futuro spiega la variazione dell'NDVI? (train)",
              "10 classi di uguale numerosità; linea: mediana, fascia: 25-75 percentile.")
    return fig


def fig_13_imputation(data):
    """Relazioni tra feature meteo per l'imputazione (train)."""
    plt = pyplot()
    days = data.days
    r2, co = imputation_tables(days)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    bars = axes[0].barh(r2.index[::-1], r2.to_numpy()[::-1], color="#257de0", height=0.6)
    axes[0].bar_label(bars, fmt="%.2f", fontsize=8, color=TEXT2, padding=2)
    axes[0].set_xlim(0, 1.1)
    axes[0].set_title("R² dalle altre feature dello stesso giorno", fontsize=9, color=TEXT2)
    style_axes(axes[0], grid_axis="x")
    axes[1].imshow(co.to_numpy(), cmap=colormap("blu", BLUES), vmin=0, vmax=100)
    for i in range(len(co)):
        for j in range(len(co)):
            v = co.iat[i, j]
            if np.isfinite(v):
                axes[1].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                             color="white" if v > 60 else TEXT)
    axes[1].set_xticks(range(len(co)), co.columns, rotation=30, ha="right", fontsize=7)
    axes[1].set_yticks(range(len(co)), co.index, fontsize=7)
    axes[1].tick_params(length=0, colors=TEXT2)
    axes[1].set_title("% dei giorni senza la riga in cui manca anche la colonna", fontsize=9, color=TEXT2)
    hide_spines(axes[1])
    add_title(fig, "Meteo: si può ricostruire una feature mancante dalle altre? (train)",
              "R² da regressione lineare sui giorni completi (meteo e nubi, senza wind). "
              "Campione di giorni per area.")
    return fig


def fig_14_zero_wind(data):
    """Vento esattamente 0: probabile dato mancante scritto come 0."""
    plt = pyplot()
    by = data.by
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for s in SPLITS:
        m = by[s].groupby("hist_month")["wind_zero"].agg(["mean", "size"])
        m = m[m["size"] >= 100]
        x = pd.to_datetime(m.index)
        ax.plot(x, 100 * m["mean"].to_numpy(), color=SPLIT_COLOR[s], ls=SPLIT_STYLE[s], lw=2,
                marker="o", ms=3, label=s)
    ax.set_ylabel("% giorni con vento = 0", fontsize=9, color=TEXT2)
    ax.set_ylim(0, 100)
    style_axes(ax)
    split_legend(ax, ncols=4)
    add_title(fig, "Vento esattamente 0: frequente solo in train (probabile mancante scritto come 0)",
              "Mese di inizio della storia; mesi con almeno 100 finestre.")
    return fig


# Grafici nell'ordine in cui si salvano: (nome del file, funzione che crea la figura).
FIGURES = [
    ("01_lunghezze.png", fig_01_lengths),
    ("02_cadenza.png", fig_02_cadence),
    ("03_dist_indici.png", fig_03_index_distribution),
    ("04_dist_meteo.png", fig_04_weather_distribution),
    ("05_corr_indici.png", fig_05_index_relations),
    ("06_correlazioni.png", fig_06_spearman),
    ("07_persistenza.png", fig_07_persistence),
    ("08_errore_persistenza.png", fig_08_persistence_error),
    ("09_variazione.png", fig_09_change),
    ("10_stagionalita.png", fig_10_seasonality),
    ("11_finestre_per_mese.png", fig_11_windows_per_month),
    ("12_meteo_variazione.png", fig_12_weather_change),
    ("13_imputazione.png", fig_13_imputation),
    ("14_vento_zero.png", fig_14_zero_wind),
]


def make_figures(df, days, out_dir):
    """Salva tutti i grafici di FIGURES in out_dir. Restituisce la lista dei file."""
    plt = pyplot()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = EdaData.build(df, days)
    files = []
    for name, make in FIGURES:
        fig = make(data)
        path = out_dir / name
        fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        files.append(path)
    return files


def run(data_dir, out_dir):
    """Raccoglie i dati di tutti gli split, stampa le tabelle e salva i grafici."""
    frames, train_days, cube_zero = [], None, {}
    for split in SPLITS:
        df, days, cube_zero[split] = collect_split(data_dir, split)
        df.insert(0, "split", split)
        frames.append(df)
        if split == "train":
            train_days = days
    df = pd.concat(frames, ignore_index=True)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print("Finestre per split:", dict(Counter(df["split"])))
    print("\n1) Lunghezze e distanze in giorni: mediana [min, max]")
    print("   obs_gap = tra passaggi osservati; tgt_gap = tra target; gap_k = dall'ultimo osservato al target k")
    print(table_lengths(df).to_string())
    print("\n2) Target: media ± deviazione standard (tutti gli step)")
    print(table_indices(df).to_string())
    print("\n   Correlazione tra indici (train, step 1): ")
    t = df[df["split"] == "train"]
    print(t[[f"y_{n}_1" for n in INDEX_NAMES]].corr().round(3).to_string())
    print("\n3) Persistenza (prevedere l'ultimo valore osservato)")
    pers = table_persistence(df)
    print(pers.pivot_table(index=["split", "indice"], columns="step", values=["MAE", "R2", "std_var/std_y"],
                           sort=False).round(3).to_string())
    print("\n   Tendenza: correlazione tra variazione passata (ultimo - primo) e futura (step 3 - ultimo)")
    print(table_trend(df).round(3).to_string())
    print("\n4) Spearman con livello e variazione dei target (train), predittori più forti")
    corr = spearman_table(df)
    for col in corr.columns:
        top = corr[col].abs().sort_values(ascending=False).head(5).index
        print(f"   {col:18s}: " + ", ".join(f"{i} {corr.at[i, col]:+.2f}" for i in top))
    print("\n5) Stagionalità: NDVI mediano (step 1) per mese, train per clima")
    d = df[df["split"] == "train"]
    tab = d.pivot_table(index="climate", columns="month", values="y_NDVI_1", aggfunc="median").round(2)
    tab.insert(0, "finestre", d["climate"].value_counts())
    print(tab.sort_values("finestre", ascending=False).to_string())
    print("\n   % finestre per mese del primo target")
    print((df.groupby("split", sort=False)["month"].value_counts(normalize=True).unstack(fill_value=0) * 100)
          .sort_index(axis=1).round(1).to_string())
    print("\n6) Imputazione: R² di ogni feature meteo dalle altre dello stesso giorno (train)")
    r2, co = imputation_tables(train_days)
    print("   " + ", ".join(f"{k} {v:.2f}" for k, v in r2.items()))
    print("   % dei giorni senza la riga in cui manca anche la colonna")
    print(co.round(0).to_string())

    print("\n7) Target anomali: % dei target (tutti gli step) fuori dal range tipico della vegetazione")
    for split, d in df.groupby("split", sort=False):
        nd = d[[f"y_NDVI_{k}" for k in STEPS]].to_numpy()
        ev = d[[f"y_EVI_{k}" for k in STEPS]].to_numpy()
        drop = (nd < 0.05) & (d[["last_NDVI"]].to_numpy() > 0.3)
        print(f"   {split:6s}: NDVI < 0.05 {100 * (nd < 0.05).mean():4.1f}%, NDVI < 0 {100 * (nd < 0).mean():4.1f}%, "
              f"EVI < 0 {100 * (ev < 0).mean():4.1f}%, EVI > 1 {100 * (ev > 1).mean():4.2f}%; "
              f"crollo (target NDVI < 0.05 con ultimo > 0.3) {100 * drop.mean():4.1f}%")

    print("\n8) Vento esattamente 0 (probabile dato mancante scritto come 0)")
    for split, d in df.groupby("split", sort=False):
        w = d["wind_zero"]
        print(f"   {split:6s}: {100 * w.mean():5.1f}% dei giorni, {100 * (w == 1).mean():5.1f}% delle finestre "
              f"con vento 0 in tutti i giorni")
    print(f"\n   Minicubi per quota di giorni di storia con vento 0 (zeri isolati: sotto il "
          f"{CALM_ZERO_SHARE:.0%}, il vento è arrotondato all'intero)")
    print(table_zero_wind_cubes(cube_zero).to_string())
    print("\n   % finestre con vento 0 in tutta la storia, per clima di Koppen (NaN: clima assente nello split)")
    print(table_zero_wind_climate(df).to_string())
    n, rho = wind_change_spearman(df)
    print(f"\n   Spearman tra meteo medio del futuro e variazione NDVI (step 3 - ultimo), "
          f"{n} finestre di train con vento positivo:")
    print("   " + ", ".join(f"{k} {v:+.2f}" for k, v in rho.items()))

    files = make_figures(df, train_days, out_dir)
    print(f"\nGrafici salvati in {out_dir} ({len(files)} file)")
    return df
