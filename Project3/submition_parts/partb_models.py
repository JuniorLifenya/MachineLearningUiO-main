from pathlib import Path
import sys
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from parta_DataModel import Vol_transition_dataset
from data import Kaggle_Data_download
from parta_DataTarget_Feasibility import split_with_purge, count_episodes

model  = data = Vol_transition_dataset



# ================== Chronological split and q from training =========================================

def...






def build_features(model_data, benchmark = "SPY", horizon = 5):
    # Construct causal features from returns and past RV.
    # Return X only.
    ...

def build_target(model_data, q):
    # Use clean past RV to determine eligibility.
    # Use clean future RV to construct y.
    ...

def classifier(model_data, q):
    # Use clean past RV to determine eligibility.
    # Use clean future RV to construct y.
    train_logreg(...)
    train_rf(...)
    train_mlp(...)
    ...
