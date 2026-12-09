"""Entraîne le modèle final et le sauvegarde dans models/model.joblib.

Lancer depuis la racine du projet :
    python -m src.train
"""
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE
from src.data import add_target, load_clean_data
from src.model import FEATURES, TARGET, make_random_forest, save_model


def main():
    df = load_clean_data()

    # 1. Séparer AVANT de calculer le seuil, pour que le jeu de test reste « inconnu »
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    train_df, threshold = add_target(train_df)
    test_df, _ = add_target(test_df, threshold)

    # 2. Entraîner
    model = make_random_forest()
    model.fit(train_df[FEATURES], train_df[TARGET])

    # 3. Évaluer sur des posts jamais vus
    proba = model.predict_proba(test_df[FEATURES])[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"Seuil de score (médiane du train) : {threshold:,.0f}")
    print(f"Accuracy test : {accuracy_score(test_df[TARGET], pred):.3f}")
    print(f"ROC AUC test  : {roc_auc_score(test_df[TARGET], proba):.3f}")

    # 4. Ré-entraîner sur toutes les données et sauvegarder pour l'application
    full_df, threshold = add_target(df)
    model.fit(full_df[FEATURES], full_df[TARGET])
    save_model(model, threshold)
    print("Modèle sauvegardé dans models/model.joblib")


if __name__ == "__main__":
    main()
