"""Chemins et constantes du projet, réunis à un seul endroit."""
from pathlib import Path

# Dossier racine du projet (celui qui contient README.md)
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "reddit_posts_all_time.csv"
FIG_DIR = ROOT / "figures"
MODEL_PATH = ROOT / "models" / "model.joblib"

RANDOM_STATE = 42  # pour des résultats reproductibles
