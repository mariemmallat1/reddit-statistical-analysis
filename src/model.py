"""Modèle de prédiction : « ce post sera-t-il dans la moitié la plus populaire ? »."""
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_PATH, RANDOM_STATE

# Variables connues avant la publication.
# On n'utilise PAS "Comments" : le nombre de commentaires n'est connu qu'après
# coup. L'utiliser serait de la « fuite de données » (data leakage).
CATEGORICAL = ["Media_Type", "Sentiment", "Day_of_Week", "Time_of_Day"]
NUMERIC = ["year", "title_length", "title_words"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "top_half"


def _preprocessor():
    """Encode les catégories (one-hot) et standardise les nombres."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])


def make_logistic_regression():
    """Modèle simple et interprétable : notre référence."""
    return Pipeline([
        ("prep", _preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def make_random_forest():
    """Modèle plus flexible, capable de capter des effets non linéaires
    (par exemple l'effet de l'année, qui monte puis redescend)."""
    return Pipeline([
        ("prep", _preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20,
            random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def save_model(model, threshold, path=MODEL_PATH):
    """Sauvegarde le modèle et le seuil de score utilisé pour la cible."""
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "features": FEATURES},
                path, compress=3)


def load_model(path=MODEL_PATH):
    return joblib.load(path)
