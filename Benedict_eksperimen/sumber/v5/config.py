"""
v5 configuration. v5 = v4 + model selection done entirely on VALIDATION data
(feature set -> architecture -> size / weight decay, each averaged over seeds) and a
linear skip connection (LSTNet-style: output = linear(window) + neural correction,
neural head zero-initialized so every model starts as a Ridge-like linear model).
Motivation: in v4 Ridge beat the LSTM on temperature/humidity, richer inputs made the
LSTM overfit (~10k training windows vs ~200k parameters), and the 3-variable input set
was only known to be better from TEST data — v5 re-derives every choice on validation.

v4 notes (still true):

  * 6 of 12 kecamatan had IDENTICAL T/RH/rain: they share one 9 km grid cell of the
    source model (Open-Meteo best_match == ECMWF IFS 9 km for this area; checked for
    2023 in v3/resolution_check_colab.ipynb). They are merged into one client, so FL
    runs on 7 genuinely different zones and test windows are not duplicated.
  * Ridge beat the LSTM on temperature/humidity with only 3 daily inputs. The in-domain
    experiment now also uses pressure, wind, cloud cover and a seasonal (day-of-year)
    encoding; a feature ablation keeps the 3-variable setup for comparison.
  * Open-Meteo files are re-downloaded with units pinned (wind in m/s) and a units
    sidecar, because v1-era files stored wind in km/h (API default).
"""

import os

# ------------------------------------------------------------------ paths
HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(HERE, "data", "raw")
PUBLIC_DIR = os.path.join(HERE, "data", "public_regional")
MODEL_DIR = os.path.join(HERE, "models_saved")
RESULTS_DIR = os.path.join(HERE, "results")
PRED_DIR = os.path.join(RESULTS_DIR, "predictions")

SOURCES = ["open_meteo", "bmkg", "satu_data"]
SOURCE_DIRS = {s: os.path.join(RAW_DATA_DIR, s) for s in SOURCES}

for _d in (MODEL_DIR, RESULTS_DIR, PRED_DIR, PUBLIC_DIR, *SOURCE_DIRS.values()):
    os.makedirs(_d, exist_ok=True)

# ------------------------------------------------------------------ variables
TARGET_VARIABLES = ["temperature", "humidity", "precipitation"]
# Measured variables a source may provide (daily aggregation rule per variable).
EXTRA_VARIABLES = ["surface_pressure", "wind_speed", "cloud_cover"]
ALL_VARIABLES = TARGET_VARIABLES + EXTRA_VARIABLES
AGG = {"temperature": "mean", "humidity": "mean", "precipitation": "sum",
       "surface_pressure": "mean", "wind_speed": "mean", "cloud_cover": "mean"}
# Derived from the date (no QC, never missing).
SEASONAL_FEATURES = ["doy_sin", "doy_cos"]
CANONICAL_FREQ = "D"
UNITS = {"temperature": "°C", "humidity": "%", "precipitation": "mm/day",
         "surface_pressure": "hPa", "wind_speed": "m/s", "cloud_cover": "%"}

# Model inputs per experiment (targets are always TARGET_VARIABLES).
FEATURES_RICH = TARGET_VARIABLES + EXTRA_VARIABLES + SEASONAL_FEATURES
FEATURES_BASE = TARGET_VARIABLES + SEASONAL_FEATURES
# BMKG has no pressure / cloud series in the canonical set -> generalization uses BASE.
FEATURES_IN_DOMAIN = FEATURES_RICH
FEATURES_GENERALIZATION = FEATURES_BASE
# Feature ablation for the in-domain experiment: v3-style 3 variables (no seasonality).
FEATURES_ABLATION = list(TARGET_VARIABLES)

# ------------------------------------------------------------------ quality control
QC_LIMITS = {
    "temperature": (15.0, 40.0),
    "humidity": (30.0, 100.0),
    "precipitation": (0.0, 300.0),
    "surface_pressure": (950.0, 1050.0),
    "wind_speed": (0.0, 40.0),
    "cloud_cover": (0.0, 100.0),
}

# ------------------------------------------------------------------ zones (dedup)
# Open-Meteo series with identical daily T/RH/rain are merged into one zone.
# Name of a merged zone = ZONE_NAMES[<any member>]; otherwise "<first>_zone".
ZONE_NAMES = {"batam_kota": "batam_tengah"}

# ------------------------------------------------------------------ rain modelling
PRECIP_LOG1P = True
RAIN_HEAD = True
RAIN_EVENT_MM = 1.0
RAIN_CLS_WEIGHT = 1.0
RAIN_THRESHOLD_OBJECTIVE = "hss"     # "hss" | "csi" | "f1"

# ------------------------------------------------------------------ windowing
SEQUENCE_LENGTH = 30
FORECAST_HORIZON = 7

# ------------------------------------------------------------------ model / training
BATCH_SIZE = 64
LEARNING_RATE = 0.001
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2
PATIENCE = 10

EPOCHS_CENTRALIZED = 50
EPOCHS_FEDERATED_LOCAL = 5
FEDERATED_ROUNDS = 20
EPOCHS_HYBRID_FINETUNE = 20
HYBRID_FT_LR_FACTOR = 0.1

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
SEEDS = [42, 43, 44, 45, 46]
MODEL_TYPES = ["lstm", "cnn_lstm", "transformer"]

# ------------------------------------------------------------------ model selection (v5)
# Starting spec; every field is re-chosen on VALIDATION by experiments.select_*.
DEFAULT_SPEC = {"model_type": "lstm", "hidden": 64, "weight_decay": 1e-4, "linear_skip": True}
SELECTION = {
    "seeds": [42, 43, 44],                       # validation scores averaged over these
    "feature_sets": {                            # candidates for the in-domain inputs
        "base3": list(TARGET_VARIABLES),
        "base3+season": TARGET_VARIABLES + SEASONAL_FEATURES,
        "rich": TARGET_VARIABLES + EXTRA_VARIABLES + SEASONAL_FEATURES,
    },
    "model_types": MODEL_TYPES,
    "hidden": [32, 64, 128],
    "weight_decay": [0.0, 1e-4, 1e-3],
}

# ------------------------------------------------------------------ experiments
IN_DOMAIN_SOURCES = ["open_meteo"]
GENERALIZATION = {"train": ["open_meteo"], "test": ["bmkg"], "val_days": 183}
HYBRID_FT_MODES = ["public", "pooled"]

KECAMATAN_COORDS = {
    "Batam Kota":      {"lat": 1.0500, "lon": 104.0550},
    "Nongsa":          {"lat": 1.0800, "lon": 104.1200},
    "Bengkong":        {"lat": 1.0650, "lon": 104.0350},
    "Batu Ampar":      {"lat": 1.0400, "lon": 104.0250},
    "Lubuk Baja":      {"lat": 1.0550, "lon": 104.0200},
    "Sei Beduk":       {"lat": 1.0200, "lon": 104.0400},
    "Sekupang":        {"lat": 1.0700, "lon": 103.9700},
    "Batu Aji":        {"lat": 1.0100, "lon": 104.0000},
    "Sagulung":        {"lat": 1.0000, "lon": 104.0150},
    "Galang":          {"lat": 0.7800, "lon": 104.2300},
    "Bulang":          {"lat": 0.8500, "lon": 104.2700},
    "Belakang Padang": {"lat": 1.0200, "lon": 103.9200},
}
PUBLIC_POINTS = {
    "Singapore":      {"lat": 1.3600, "lon": 103.9900},
    "Johor Bahru":    {"lat": 1.4900, "lon": 103.7400},
    "Karimun":        {"lat": 1.0000, "lon": 103.4300},
    "Tanjung Pinang": {"lat": 0.9200, "lon": 104.4600},
    "Lagoi Bintan":   {"lat": 1.1800, "lon": 104.3600},
    "Lingga":         {"lat": -0.2100, "lon": 104.6100},
}
OPEN_METEO_START = "2020-01-01"
OPEN_METEO_END = "2025-12-31"
