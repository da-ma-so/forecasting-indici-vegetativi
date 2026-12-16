"""Dati del progetto: lettura dei file, validation, interfaccia del batch, dataset.

Moduli (ognuno con un solo compito):
- columns.py:    nomi delle feature, gruppi di colonne e forme (unico posto in cui sono scritti)
- files.py:      cartelle degli split e lettura dei file .npz / .json / scaler.json
- validation.py: validation ricavata da train e suo file versionato
- batch.py:      campione, formato riempito, Batch, collate e controlli
- targets.py:    maschera dei target: media sui soli target validi per loss e metriche
- dataset.py:    Dataset PyTorch completo per split
- history.py:    giorni clear-sky, ultimo valore osservato e giorni ai target
- weather_fill.py: riempimento del meteo mancante con la media unica o del mese
- scaler.py:     normalizzazione standardization_arcsinh e inversa; si importa
                 da `src.data.scaler`

Tutti i nomi pubblici si importano direttamente da `src.data`, per esempio
`from src.data import window_sample, FEATURE_NAMES`: chi usa i dati non deve sapere
in quale file si trovano. Responsabile: Dario.
"""

from src.data.batch import (Batch, OPTIONAL_SAMPLE_KEYS, REQUIRED_SAMPLE_KEYS, SAMPLE_KEYS,
                            check_batch, collate_windows, fill_values_from_scaler, window_sample)
from src.data.columns import (ALWAYS_OBSERVED, CALENDAR, CLEAR_SKY_COL, CLOUDS, DAY_OF_YEAR, EOBS,
                              EXCLUDED_INPUTS, FEATURE_NAMES, FUT_INPUT_FEATURES, FUT_INPUT_NAMES,
                              FUT_MASK_COLS, HIST_INPUT_FEATURES, HIST_INPUT_INDICES,
                              HIST_INPUT_NAMES, HIST_MASK_COLS, INDEX_NAMES, INDICES, MISSING_COLS,
                              N_CLEAR_SKY, N_FEATURES, N_FUT_FEATURES, N_FUT_INPUT,
                              N_FUT_INPUT_FEATURES, N_HIST_INPUT, N_HIST_INPUT_FEATURES, N_INDICES,
                              N_MISSING, N_QUANTILES, N_STEPS, NDVI, SHORT_NAMES, TARGET_NAMES,
                              TIME_VARYING, WEATHER, WIND, input_position)
from src.data.dataset import VALIDATION, WindowDataset, make_loader
from src.data.history import clear_sky_rows, days_to_targets, last_clear_sky, last_observed_targets
from src.data.targets import BATCH_AXIS, INDEX_AXIS, QUANTILE_AXIS, STEP_AXIS, masked_mean
from src.data.files import (DATASET_SPLITS, EXCLUDED_TRAIN, EXTERNAL, SPLIT_DIRS, SPLITS, TARGET_KEYS,
                            TRAIN_AREAS_FILE, excluded_train_areas, filter_train_areas, has_targets,
                            list_areas, load_area, load_scaler, load_train_records, read_area_list,
                            split_dir, train_areas)
from src.data.validation import (PARTS, TRAIN, UNKNOWN_CLIMATE, VAL_CUBI, VAL_ZONE, VALIDATION_FORMAT,
                                 load_validation, load_validation_labels, save_validation,
                                 validation_labels, validation_part, validation_split,
                                 validation_summary)
from src.data.weather_fill import (DEFAULT_WEATHER_FILL, EOBS_NAMES, N_MONTHS, WEATHER_FILLS, fill_table_for,
                                   monthly_fill_table, monthly_weather_means, train_history_days,
                                   weather_fill_option, window_months)
