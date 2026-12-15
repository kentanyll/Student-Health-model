from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "student-lifestyle.csv"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_PATH = PROCESSED_DIR / "df_FE_train.csv"
TEST_PATH = PROCESSED_DIR / "df_FE_test.csv"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PROBAS_DIR = REPORTS_DIR / "probas"   # out-of-fold and test probabilities for stacking
PREDS_DIR = REPORTS_DIR / "preds"     # final predictions

for _dir in (PROCESSED_DIR, FIGURES_DIR, PROBAS_DIR, PREDS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

SEED = 42

TARGET = "Stress_Level"
TARGET_NAMES = ["0", "1"]

TEST_SIZE = 0.2

LGBM_PARAMS = {
    "n_estimators":("int", 800,2000),
    "max_depth": ("int", 5,9),
    "learning_rate": ("float", 0.02, 0.15,True),
    "subsample": ("float", 0.7, 1.0, False),
    "colsample_bytree":("float", 0.6, 1.0, False),
    "num_leaves": ("int", 50, 200),
    "min_child_samples": ("int", 10, 50),
    "reg_alpha": ("float", 1e-4, 1.0, True),
    "reg_lambda": ("float", 1e-4, 1.0, True),
    'verbose':-1,
}

XGB_PARAMS = {
    "n_estimators": ("int",800,2000),
    "max_depth": ("int", 4,8),
    "learning_rate": ("float", 0.02,0.15,True),
    "subsample": ("float", 0.7, 1.0, False),
    "colsample_bytree": ("float", 0.6, 1.0, False),
    "min_child_weight": ("int", 1, 10),
    "reg_alpha": ("float", 1e-4, 1.0, True),
    "reg_lambda":("float", 1e-4, 1.0, True),
    "gamma":  ("float", 0, 0.5, False),
    'verbosity':0,
}

NN_CONFIG = {
    "batch_size": 512,
    "epochs": 120,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 7,
    "n_splits": 10,
    "random_state": SEED,
    "num_workers": 0,  # DataLoader workers don't work inside notebooks; raise this when running from a .py script
}
