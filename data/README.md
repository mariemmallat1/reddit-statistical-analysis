# Données

`reddit_posts_all_time.csv` : 5 248 posts Reddit « top all time », publiés entre le 29/08/2012 et le 18/11/2024.

| Colonne | Description |
|---|---|
| `Text` | Titre du post |
| `Score` | Score Reddit (upvotes − downvotes), de 36 941 à 488 955 |
| `Comments` | Nombre de commentaires |
| `Timestamp` | Date et heure de publication |
| `URL` | Lien du post |
| `Sentiment` | Sentiment du titre : `Positive`, `Neutral`, `Negative` |
| `Day_of_Week` | Jour de publication |
| `Time_of_Day` | `Morning`, `Afternoon`, `Evening`, `Night` |
| `Media_Type` | `Image` ou `Text` |

## Source

La source exacte du fichier n'a pas pu être retrouvée (recherche sur Kaggle et sur le web sans correspondance certaine). Les données semblent issues de l'API Reddit (classement « top / all time » de plusieurs subreddits, notamment d'actualité et d'images), avec une colonne de sentiment calculée automatiquement à partir du titre.

## Points d'attention (vérifiés dans `notebooks/01_exploration.ipynb`)

- **Sélection** : seuls les posts au-dessus d'un seuil de popularité sont présents (score min = 36 941). L'échantillon est tronqué à gauche.
- **`Media_Type`** : `Image` correspond presque uniquement aux liens `i.redd.it`. `Text` regroupe les liens d'articles **et** les vidéos ou GIF (`v.redd.it`, `gfycat.com`), ainsi qu'environ la moitié des liens `i.imgur.com`.
- **Doublons** : 16 URL apparaissent deux fois (même article posté dans plusieurs subreddits, avec des scores différents).
- **Sous-reddit** : absent du fichier, alors qu'il explique probablement une grande partie de la variance du score.

Le contenu provient de Reddit et reste soumis à ses conditions d'utilisation. Il est fourni ici uniquement pour permettre la reproduction de l'analyse.
