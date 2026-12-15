"""Nomi, gruppi di colonne e forme dei dati: l'unico posto in cui sono scritti.

Tutto il resto del codice usa queste costanti invece di numeri scritti a mano, così
se cambia una colonna (o si aggiunge una feature) si modifica solo questo file.
Spiegazione per esteso in docs/interfaccia-dati.md.
"""

# --- Feature e target dei file (ordine uguale a "feature_names" / "target_names") ---

FEATURE_NAMES = [
    "wind", "humidity", "solar_irradiance", "rainfall", "pressure",
    "avg_temperature", "min_temperature", "max_temperature",                 # 0-7  meteo E-OBS
    "thick_clouds", "thin_clouds", "clouds_shadows",                         # 8-10 nubi
    "day_of_year",                                                           # 11
    "day_of_year_fourier_sin_1", "day_of_year_fourier_cos_1",
    "day_of_year_fourier_sin_2", "day_of_year_fourier_cos_2",
    "day_of_year_fourier_sin_3", "day_of_year_fourier_cos_3",                # 12-17 Fourier
    "target_history_avg_NDVI_clear_sky", "target_history_avg_GNDVI_clear_sky",
    "target_history_avg_EVI_clear_sky",                                      # 18-20 indici passati
]
TARGET_NAMES = ["avg_NDVI_clear_sky", "avg_GNDVI_clear_sky", "avg_EVI_clear_sky"]
INDEX_NAMES = ["NDVI", "GNDVI", "EVI"]  # nomi brevi, stesso ordine dei target
NDVI = INDEX_NAMES.index("NDVI")        # posizione dell'NDVI sull'asse degli indici

# Nomi brevi delle feature che variano nel tempo (colonne 0-10), per tabelle e grafici.
SHORT_NAMES = ["wind", "humidity", "solar_irr", "rainfall", "pressure", "t_avg", "t_min",
               "t_max", "thick_cl", "thin_cl", "shadows"]

# --- Gruppi di colonne (slice sull'ultimo asse di storia e futuro) -----------------

WEATHER = slice(0, 8)        # wind + 7 meteo E-OBS
WIND = 0
EOBS = slice(1, 8)           # le 7 meteo E-OBS: le uniche feature con NaN nei file
CLOUDS = slice(8, 11)
TIME_VARYING = slice(0, 11)  # meteo e nubi: le feature che cambiano giorno per giorno
CALENDAR = slice(11, 18)
DAY_OF_YEAR = 11
INDICES = slice(18, 21)      # indici passati (solo storia, validi nei giorni clear-sky)

N_FEATURES = len(FEATURE_NAMES)   # 21
# Nel futuro le colonne degli indici sono sempre NaN (sono ciò che si prevede):
# x_fut tiene solo le colonne prima degli indici.
N_FUT_FEATURES = INDICES.start    # 18

# --- Forme dei target e della previsione -------------------------------------------

N_STEPS = 3          # passaggi clear-sky futuri da prevedere
N_INDICES = len(INDEX_NAMES)   # 3: NDVI, GNDVI, EVI
N_QUANTILES = 3      # 0.1, 0.5, 0.9 (ordine di config.yaml)
N_CLEAR_SKY = 3      # passaggi clear-sky osservati nella storia di ogni finestra

# --- Formato riempito: l'input del modello ---------------------------
#
# Feature dei file che NON entrano nel modello. Restano nel formato grezzo,
# in FEATURE_NAMES e nello Scaler: si tolgono solo dal formato riempito.
# - wind: in train vale 0 (dato mancante) nel 53% dei giorni, a minicubi interi e quasi
#   solo in clima mediterraneo, quindi la sua maschera indicherebbe la regione più che il
#   vento; nel futuro lo 0 non si riconosce perché il rumore dei docenti è già sommato;
#   ed è poco informativo (Spearman -0,03 con la variazione dell'NDVI).
# - day_of_year: ricavabile esattamente da sin_1/cos_1 di Fourier e discontinuo a capodanno.
EXCLUDED_INPUTS = (WIND, DAY_OF_YEAR)

# Colonne dei file (indici in FEATURE_NAMES) che vanno al modello, nell'ordine dei file.
HIST_INPUT_FEATURES = [j for j in range(N_FEATURES) if j not in EXCLUDED_INPUTS]      # 19
FUT_INPUT_FEATURES = [j for j in range(N_FUT_FEATURES) if j not in EXCLUDED_INPUTS]   # 16
# Feature che possono mancare (NaN nei file) e hanno una colonna di maschera: le 7 E-OBS.
MISSING_COLS = [j for j in range(WEATHER.start, WEATHER.stop) if j not in EXCLUDED_INPUTS]
N_MISSING = len(MISSING_COLS)                                                          # 7
# Feature in input che non mancano mai (nubi e Fourier): check_batch lo verifica.
ALWAYS_OBSERVED = [j for j in FUT_INPUT_FEATURES if j not in MISSING_COLS]


def input_position(col):
    """Posizione nel formato riempito (x_hist e x_fut) della colonna `col` dei file.

    Le colonne escluse spostano le altre: per esempio NDVI della storia (colonna 18 dei
    file) nel formato riempito è alla 16. Il modello deve usare sempre questa funzione
    o le costanti qui sotto, mai i numeri dei file.
    """
    if col in EXCLUDED_INPUTS:
        raise ValueError(f"la colonna {col} ({FEATURE_NAMES[col]}) non è nell'input del modello "
                         f"(EXCLUDED_INPUTS)")
    return HIST_INPUT_FEATURES.index(col)


# Layout del formato riempito:
# x_hist: 19 feature | 7 maschere E-OBS | 1 colonna "giorno clear-sky" = 27
# x_fut:  16 feature | 7 maschere E-OBS                                = 23
N_HIST_INPUT_FEATURES = len(HIST_INPUT_FEATURES)
N_FUT_INPUT_FEATURES = len(FUT_INPUT_FEATURES)
N_HIST_INPUT = N_HIST_INPUT_FEATURES + N_MISSING + 1                                  # 27
N_FUT_INPUT = N_FUT_INPUT_FEATURES + N_MISSING                                        # 23
HIST_MASK_COLS = slice(N_HIST_INPUT_FEATURES, N_HIST_INPUT_FEATURES + N_MISSING)       # 19-25
CLEAR_SKY_COL = N_HIST_INPUT_FEATURES + N_MISSING                                      # 26
FUT_MASK_COLS = slice(N_FUT_INPUT_FEATURES, N_FUT_INPUT_FEATURES + N_MISSING)          # 16-22
HIST_INPUT_INDICES = slice(input_position(INDICES.start), input_position(INDICES.stop - 1) + 1)  # 16-18

# Nomi delle colonne del formato riempito, per tabelle, grafici e debug del modello.
HIST_INPUT_NAMES = ([FEATURE_NAMES[j] for j in HIST_INPUT_FEATURES]
                    + [f"missing_{FEATURE_NAMES[j]}" for j in MISSING_COLS] + ["clear_sky"])
FUT_INPUT_NAMES = ([FEATURE_NAMES[j] for j in FUT_INPUT_FEATURES]
                   + [f"missing_{FEATURE_NAMES[j]}" for j in MISSING_COLS])
assert len(HIST_INPUT_NAMES) == N_HIST_INPUT and len(FUT_INPUT_NAMES) == N_FUT_INPUT
