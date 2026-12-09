# Qu'est-ce qui rend un post Reddit très populaire ?

Analyse de **5 248 posts Reddit « top all time »** (2012 à 2024) : exploration des données, tests statistiques et modèle de prédiction, avec une petite application de démonstration.

## Résultats en bref

- **Les images dominent.** À autres variables égales, une image a un score environ **1,8 fois plus élevé** qu'un lien ou un texte (régression sur log(Score), IC 95 % : 1,75 à 1,83).
- **Le sentiment compte peu.** Les titres négatifs ont un score médian 22 % plus bas, mais cet écart tombe à environ 3 % une fois le type de média pris en compte : c'est surtout un effet de confusion.
- **Le jour et l'heure de publication ont très peu d'effet.**
- **Modèle de prédiction** (« ce post sera-t-il dans la moitié la plus populaire ? ») : forêt aléatoire, **AUC 0,89** et **accuracy 0,82** sur des posts jamais vus, contre 0,50 pour une prédiction naïve. Les performances se maintiennent sur des posts publiés après la période d'entraînement.
- **Statistique :** la loi Gamma décrit le mieux le score si l'on ignore la façon dont les posts ont été sélectionnés. Si l'on en tient compte (vraisemblance tronquée), c'est une loi normale tronquée qui l'emporte.

![Évaluation du modèle](figures/03_evaluation.png)

## Ce que montre ce projet

| Compétence | Où la voir |
|---|---|
| Nettoyage et contrôle qualité des données | `notebooks/01_exploration.ipynb`, `src/data.py` |
| Visualisation et analyse exploratoire | `notebooks/01_exploration.ipynb` |
| Tests d'hypothèses, tailles d'effet, régression | `notebooks/02_statistiques.ipynb` |
| Maximum de vraisemblance, lois tronquées | `notebooks/02_statistiques.ipynb` |
| Machine learning : pipeline scikit-learn, validation croisée, éviter la fuite de données | `notebooks/03_modele_prediction.ipynb`, `src/model.py` |
| Interprétation d'un modèle (importance par permutation) | `notebooks/03_modele_prediction.ipynb` |
| Code réutilisable, tests automatiques | `src/`, `tests/` |
| Application de démonstration | `app/app.py` (Streamlit) |

## Structure du projet

```
.
├── data/
│   ├── reddit_posts_all_time.csv    # données brutes
│   └── README.md                    # description des colonnes et limites
├── notebooks/
│   ├── 01_exploration.ipynb         # comprendre les données
│   ├── 02_statistiques.ipynb        # tests statistiques et lois de probabilité
│   └── 03_modele_prediction.ipynb   # modèle de prédiction et interprétation
├── src/
│   ├── config.py                    # chemins et constantes
│   ├── data.py                      # chargement, nettoyage, nouvelles variables
│   ├── model.py                     # définition des modèles
│   └── train.py                     # entraîne et sauvegarde le modèle final
├── app/
│   └── app.py                       # application Streamlit
├── models/model.joblib              # modèle entraîné (utilisé par l'application)
├── figures/                         # graphiques générés par les notebooks
├── tests/test_data.py               # tests automatiques
└── requirements.txt
```

Les notebooks se lisent dans l'ordre 01 → 02 → 03. Chacun se termine par un tableau de résumé.

## Installation et utilisation

```bash
# 1. Créer un environnement et installer les dépendances
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# 2. Explorer les notebooks
jupyter notebook notebooks/

# 3. (Ré)entraîner le modèle
python -m src.train

# 4. Lancer l'application
streamlit run app/app.py

# 5. Lancer les tests
pytest
```

## Données

`data/reddit_posts_all_time.csv` contient pour chaque post : le titre, le score, le nombre de commentaires, la date, le lien, le sentiment du titre, le jour, le moment de la journée et le type de média. Voir [`data/README.md`](data/README.md) pour le détail et la source.

## Limites

- Les données ne contiennent **que des posts déjà très populaires** (score ≥ 36 941). Les conclusions ne s'appliquent pas aux posts ordinaires.
- Le **subreddit** et le **sujet** du post sont absents. Ce sont probablement les facteurs les plus importants, d'où un R² d'environ 0,34 seulement pour la régression.
- La colonne `Media_Type` est grossière : `Text` regroupe aussi les vidéos et les GIF.
- Le sentiment du titre a été calculé automatiquement par la source des données, avec une méthode inconnue.

## Pistes d'amélioration

- Récupérer le subreddit et un type de média plus précis via l'API Reddit.
- Utiliser le texte des titres (TF-IDF ou embeddings) comme variable du modèle.
- Déployer l'application sur Streamlit Community Cloud.
