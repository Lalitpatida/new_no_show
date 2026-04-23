import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "dataset.csv")

RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
FEATURES_DIR = os.path.join(RESULTS_DIR, "features")
HYPERPARAMS_DIR = os.path.join(RESULTS_DIR, "hyperparameters")

# Create directories
for directory in [RESULTS_DIR, PLOTS_DIR, MODELS_DIR, FEATURES_DIR, HYPERPARAMS_DIR]:
    os.makedirs(directory, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2