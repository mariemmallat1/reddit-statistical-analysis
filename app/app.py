"""Petite application de démonstration du modèle.

Lancer depuis la racine du projet :
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))  # pour importer src/
from src.config import MODEL_PATH
from src.data import DAYS, TIMES
from src.model import load_model

st.set_page_config(page_title="Mon post Reddit sera-t-il très populaire ?", page_icon="📈")
st.title("Mon post Reddit sera-t-il très populaire ?")
st.write(
    "Le modèle a été entraîné sur 5 248 posts Reddit déjà très populaires (« top all time »). "
    "Il estime la probabilité qu'un post se classe dans **la moitié la plus populaire** de ces posts."
)

if not MODEL_PATH.exists():
    st.error("Modèle introuvable. Lancez d'abord : `python -m src.train`")
    st.stop()

saved = load_model()
model, threshold = saved["model"], saved["threshold"]

# ── Saisie ───────────────────────────────────────────────────────────────────
title = st.text_input("Titre du post", "Look at this amazing sunset I photographed last night")
col1, col2 = st.columns(2)
with col1:
    media = st.radio("Type de post", ["Image", "Text"],
                     format_func=lambda m: "Image" if m == "Image" else "Lien / texte / vidéo")
    sentiment = st.selectbox("Ton du titre", ["Positive", "Neutral", "Negative"],
                             format_func={"Positive": "Positif", "Neutral": "Neutre", "Negative": "Négatif"}.get)
with col2:
    day = st.selectbox("Jour de publication", DAYS, index=5)
    time_of_day = st.selectbox("Moment de la journée", TIMES, index=1)
    year = st.slider("Année", 2016, 2024, 2020)

post = pd.DataFrame([{
    "Media_Type": media, "Sentiment": sentiment, "Day_of_Week": day,
    "Time_of_Day": time_of_day, "year": year,
    "title_length": len(title), "title_words": len(title.split()),
}])

# ── Prédiction ───────────────────────────────────────────────────────────────
proba = model.predict_proba(post[saved["features"]])[0, 1]
st.metric(f"Probabilité de dépasser {threshold:,.0f} points".replace(",", " "), f"{proba:.0%}")
st.progress(float(proba))

st.caption(
    "Le type de média est le facteur le plus important. Ce modèle ne connaît ni le sujet, "
    "ni le subreddit, ni l'actualité du moment : c'est une démonstration, pas un oracle."
)
