"""Chargement, nettoyage et création de variables.

Usage :
    from src.data import load_clean_data
    df = load_clean_data()
"""
import numpy as np
import pandas as pd

from src.config import DATA_PATH

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TIMES = ["Morning", "Afternoon", "Evening", "Night"]


def load_raw_data(path=DATA_PATH):
    """Lit le fichier CSV brut."""
    return pd.read_csv(path, parse_dates=["Timestamp"])


def clean_data(df):
    """Supprime les doublons exacts et les lignes sans score."""
    df = df.drop_duplicates()
    df = df.dropna(subset=["Score"])
    return df.reset_index(drop=True)


def add_features(df):
    """Ajoute les variables utilisées dans l'analyse et le modèle.

    Toutes ces variables sont connues AU MOMENT de la publication :
    on peut donc s'en servir pour prédire le score.
    """
    df = df.copy()
    df["year"] = df["Timestamp"].dt.year
    df["hour"] = df["Timestamp"].dt.hour
    df["is_weekend"] = df["Day_of_Week"].isin(["Saturday", "Sunday"]).astype(int)
    df["title_length"] = df["Text"].str.len()
    df["title_words"] = df["Text"].str.split().str.len()
    df["log_score"] = np.log(df["Score"])
    # Domaine du lien (ex. i.redd.it, www.cnn.com) : utile pour vérifier Media_Type
    df["domain"] = df["URL"].str.extract(r"https?://([^/]+)")[0]
    return df


def add_target(df, threshold=None):
    """Ajoute la cible du modèle : 1 si le score dépasse la médiane, sinon 0.

    Tous les posts du jeu de données sont déjà très populaires. La question
    devient donc : « ce post fera-t-il partie de la moitié la plus populaire ? ».
    """
    df = df.copy()
    if threshold is None:
        threshold = df["Score"].median()
    df["top_half"] = (df["Score"] > threshold).astype(int)
    return df, threshold


def load_clean_data(path=DATA_PATH):
    """Raccourci : lecture + nettoyage + variables, en une seule ligne."""
    return add_features(clean_data(load_raw_data(path)))
