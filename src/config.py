"""Configuration centrale du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
DATA_LOCAL = ROOT / "data" / "processed.cleveland.data"
DATA_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "heart-disease/processed.cleveland.data")
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "target"]
FEATURES = COLUMNS[:-1]
EXPERIMENT_NAME = "heart-risk-explainable"
RANDOM_STATE = 42
