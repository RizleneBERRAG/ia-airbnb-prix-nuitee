# Projet IA Airbnb : prédire le prix d'une nuitée

Projet de groupe du cours IA / Machine Learning (M2 IPSSI, MIA5 27.1). Un propriétaire veut mettre son logement sur Airbnb et se demande à quel prix le proposer. On a entraîné un modèle sur les annonces publiques de Bordeaux, Lyon, Paris et du Pays Basque, puis on l'a déployé sous forme d'API, avec une WebApp pour l'utiliser.

- WebApp en ligne : https://ia-airbnb-prix-nuitee.streamlit.app
- API en ligne : https://ia-airbnb-api.onrender.com (documentation interactive sur [/docs](https://ia-airbnb-api.onrender.com/docs))

Les deux tournent sur des offres gratuites. L'API s'endort après 15 minutes sans visite : la première estimation peut alors prendre jusqu'à une minute, le temps qu'elle redémarre.

Équipe : Rizlène Berrag, Mathis Penagos, Khalil Jaber. La répartition des tâches (à faire, en cours, fait) est sur notre [tableau Trello](https://trello.com/b/uvYu5A4c).

## Lancer le projet

Python 3.10 ou plus récent. Toutes les commandes se lancent depuis la racine du dépôt.

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt

# 1. Télécharger les données : 47 collectes mensuelles, environ 515 Mo compressés (quelques minutes)
python scripts/download_insideairbnb.py

# 2. Nettoyer les données et réentraîner les modèles (facultatif, le modèle est déjà dans models/, environ 1 min 30)
python train_airbnb.py

# 3. Lancer l'API du modèle (http://localhost:8000, documentation sur /docs)
uvicorn app.api.main:app

# 4. Dans un second terminal, lancer la WebApp (http://localhost:8501)
streamlit run app/app.py
```

Les données ne sont pas dans le dépôt : GitHub refuse les fichiers de plus de 100 Mo, et celui de Paris fait 180 Mo. L'étape 1 les télécharge. Le modèle entraîné, lui, est versionné (20 Mo, voir plus bas), donc l'API et la WebApp marchent sans réentraîner.

Le notebook `notebooks/projet_airbnb_complet.ipynb` détaille toute la démarche avec ses graphiques : exploration, nettoyage, analyse descriptive, comparaison des modèles, analyse des erreurs et limites. Il se lance depuis le dossier `notebooks/`, après l'étape 1.

## Organisation du dépôt

```text
app/api/main.py                  API FastAPI qui sert le modèle
app/app.py                       WebApp Streamlit, qui appelle l'API
train_airbnb.py                  nettoyage, comparaison des modèles, export du meilleur
notebooks/                       démarche détaillée en notebook
figures/                         figure récapitulative affichée dans la WebApp
scripts/download_insideairbnb.py téléchargement des données Inside Airbnb
scripts/build_zones.py           calcul des zones vert / orange / rouge de la carte
models/airbnb_price_model.joblib modèle Random Forest entraîné (20 Mo)
models/model_meta.json           scores des modèles, statistiques par ville, valeurs acceptées
models/zones.json                quartiers de chaque ville avec leur couleur (1 Mo)
render.yaml                      déploiement de l'API sur Render
requirements-api.txt             dépendances de l'API seule
data/                            données (créées par le script, non versionnées)
```

## Les données

Les annonces viennent d'[Inside Airbnb](https://insideairbnb.com/fr/get-the-data/) (licence CC BY 4.0). Le sujet demande toutes les dates possibles : on prend les collectes des 12 derniers mois, d'octobre 2025 à septembre 2026. Inside Airbnb relève les annonces une fois par mois, mais sa page n'affiche que la dernière collecte. Les précédentes restent téléchargeables à la même adresse en changeant la date. On les a trouvées en testant chaque jour de l'année : 12 collectes pour Bordeaux, Lyon et le Pays Basque, et 11 pour Paris, publiée seulement à partir de novembre 2025. Les archives de Bordeaux, Lyon et du Pays Basque remontent jusqu'en 2024, mais 12 mois couvrent déjà toutes les saisons.

| Ville | Collectes | Lignes (toutes collectes) | Lignes avec un prix | Annonces différentes | Lignes gardées | Prix médian |
|---|---:|---:|---:|---:|---:|---:|
| Bordeaux | 12 | 122 022 | 67 978 | 15 441 | 63 885 | 95,00 € |
| Lyon | 12 | 90 838 | 45 066 | 12 119 | 42 615 | 97,27 € |
| Paris | 11 | 694 633 | 348 915 | 100 520 | 327 640 | 191,15 € |
| Pays Basque | 12 | 133 168 | 80 668 | 14 862 | 74 421 | 129,29 € |
| Total | 47 | 1 040 661 | 542 627 | 142 942 | 508 561 | |

Une même annonce revient à chaque collecte : 508 561 lignes gardées pour 103 073 annonces différentes.

## Problèmes rencontrés

Le premier problème est le prix lui-même. Il est stocké en texte (`$75.81`), avec un symbole dollar alors que les montants sont en euros, et il manque dans près d'une ligne sur deux. Sans prix, une ligne ne sert à rien pour entraîner le modèle, donc on les a retirées.

Ce manque n'est pas réparti au hasard : les collectes de décembre 2025, janvier et février 2026 n'ont aucun prix, dans les quatre villes. Inside Airbnb n'a pas publié la colonne ces mois-là. Le modèle ne connaît donc pas l'hiver. La WebApp ne propose que les mois appris (mars à novembre) et l'API refuse les autres, au lieu d'inventer un prix.

Autre surprise : les prix d'octobre et novembre 2025 sont environ 30 % plus bas que ceux de mars à septembre, dans les quatre villes en même temps (Bordeaux : 77 € de prix médian en octobre 2025, 108 € en mars 2026). C'est peut-être la basse saison, ou un changement dans la façon dont Inside Airbnb relève les prix. Les données ne permettent pas de trancher, et le modèle apprend simplement que ces mois-là sont moins chers.

Ensuite, certains prix sont aberrants, jusqu'à 100 666 € la nuit. Comme les prix de Paris n'ont rien à voir avec ceux de Lyon, un seuil unique aurait coupé trop de logements parisiens ou gardé trop d'erreurs ailleurs. On calcule donc les bornes ville par ville.

La colonne `bathrooms` est vide dans toutes les annonces gardées. Le nombre de salles de bain se trouve seulement dans `bathrooms_text`, sous forme de texte (« 1 bath », « 2 baths », « 1 shared bath »), et il faut en extraire le nombre.

Il y a aussi `property_type`, qui compte 87 catégories dont beaucoup très rares.

Le premier modèle Random Forest pesait 169 Mo, trop lourd pour GitHub et donc pour le déploiement. En imposant au moins 3 annonces par feuille d'arbre (`min_samples_leaf=3`) et en compressant le fichier, il est passé à 20 Mo. Avec 12 mois de données, il y a huit fois plus de lignes, et des arbres entraînés sur tout auraient de nouveau fait un modèle énorme. Chaque arbre apprend donc sur 50 000 lignes tirées au hasard (`max_samples`) : la forêt voit toutes les données, le modèle fait 25 Mo et l'API tient dans les 512 Mo de Render (environ 320 Mo utilisés). Monter à 120 000 lignes par arbre donne un modèle de 39 Mo sans meilleur score.

`instant_bookable` est vide partout, cette variable ne sert donc à rien.

Les 47 fichiers complets ne tiendraient pas en mémoire. `train_airbnb.py` ne lit que les 18 colonnes utiles, directement dans les fichiers compressés.

Côté code, avec pandas 3, `groupby().apply()` ne renvoie plus la colonne de regroupement et le script plantait. On a réécrit le filtrage avec `transform`, qui marche avec pandas 2 et 3.

## Nettoyage

Les étapes, dans l'ordre de `train_airbnb.py` :

1. Conversion du prix en nombre (suppression de `$`, `€` et des séparateurs de milliers), puis suppression des annonces sans prix ou à 0 €.
2. Salles de bain : extraction du nombre depuis `bathrooms_text`.
3. Doublons : une annonce peut apparaître une fois par collecte, pas plus. On supprime les doublons sur l'identifiant, la date de collecte et la ville.
4. Superhost et réservation instantanée : passage de `t` / `f` à 1 / 0.
5. Prix aberrants, ville par ville : on garde les prix entre Q1 − 1,5 × IQR et Q3 + 2 × IQR, sans descendre sous 15 € ni dépasser 1 000 €.
6. Types de propriété : on garde les 12 plus fréquents, les autres sont regroupés dans « Other ».
7. Valeurs manquantes restantes : remplacées dans le pipeline du modèle, par la médiane pour les nombres et par la valeur la plus fréquente pour les catégories. Ces valeurs sont calculées sur le jeu d'entraînement seulement, pour ne pas faire fuiter d'information du jeu de test.

## Modélisation

Le modèle prend 16 variables : 13 numériques (voyageurs, chambres, lits, salles de bain, nuits minimum, note, nombre d'avis, disponibilité sur 30 jours, latitude, longitude, superhost, réservation instantanée, mois de la collecte) et 3 catégorielles (ville, type de logement, type de propriété). Les variables numériques sont standardisées et les catégorielles encodées en one-hot.

On garde 20 % des annonces pour le test, et la séparation se fait par annonce (`GroupShuffleSplit` sur `id`, `random_state=42`), pas par ligne. Une annonce revient chaque mois avec presque le même prix : si ses lignes étaient réparties entre entraînement et test, le modèle « reconnaîtrait » l'annonce et le score serait trop optimiste. Ici, toutes les annonces de test sont inconnues du modèle.

| Modèle | R² | RMSE | MAE |
|---|---:|---:|---:|
| Régression linéaire simple (nombre de voyageurs) | 0,234 | 117,56 € | 86,21 € |
| Régression linéaire multiple (16 variables) | 0,471 | 97,69 € | 70,35 € |
| Random Forest (100 arbres, profondeur 16, 3 annonces min. par feuille, 50 000 lignes par arbre) | 0,664 | 77,86 € | 52,18 € |

Le nombre de voyageurs explique à lui seul moins d'un quart des écarts de prix. La régression multiple fait mieux, mais elle suppose que chaque variable joue de façon linéaire, ce qui ne colle pas avec la localisation : la latitude et la longitude n'ont de sens qu'ensemble, quartier par quartier. La Random Forest capte ces effets et se trompe en moyenne de 52 € par nuit. C'est elle que l'API utilise.

### Avant / après : ce qu'apportent les 12 mois de collectes

La première version n'utilisait que la collecte de septembre 2026. Pour mesurer ce qu'apportent les autres mois, `train_airbnb.py` entraîne aussi cet ancien modèle, sur la seule collecte de septembre, et compare les deux sur les mêmes annonces de test, qu'aucun des deux n'a vues :

| Testé sur | Modèle | R² | MAE (erreur moyenne) | Lignes d'entraînement |
|---|---|---:|---:|---:|
| Toute l'année | Avant : septembre 2026 seul | 0,569 | 63,38 € | 48 250 |
| Toute l'année | **Après : 12 collectes mensuelles** | **0,664** | **52,18 €** | 406 989 |
| Septembre 2026 | Avant : septembre 2026 seul | 0,678 | 54,10 € | 48 250 |
| Septembre 2026 | Après : 12 collectes mensuelles | 0,660 | 54,28 € | 406 989 |

Sur l'année, l'erreur moyenne baisse de 11 € (−18 %). L'ancien modèle croyait que les prix de septembre valaient toute l'année. En septembre, les deux font jeu égal : le nouveau modèle ne perd rien sur le mois que l'ancien connaissait par cœur.

Le gain ne vient pas seulement d'octobre et novembre, plus bas que le reste. De mars à septembre, l'erreur moyenne passe de 60,71 € à 53,99 € (−11 %), et le plus gros écart est en été : 67 € d'erreur en juillet et août avant, 54 € après. Le prix suit maintenant la saison : pour le même appartement de 4 voyageurs à Lyon, le modèle conseille 179 € en juillet et 135 € en novembre.

Le notebook détaille la démarche sur la collecte de septembre 2026. Les chiffres ci-dessous en viennent.

Ses erreurs ne sont pas les mêmes partout. Elle se trompe en moyenne de 28 € à Lyon et de 65 € à Paris, où les prix sont plus hauts et plus dispersés. Elle tire aussi les prix vers le milieu : elle surestime les logements à moins de 200 € d'environ 25 €, et sous-estime ceux à plus de 400 € de plus de 100 €. La latitude et la longitude pèsent à elles deux 40 % des décisions du modèle, devant le nombre de chambres (21 %).

## API et WebApp

L'API (`app/api/main.py`, FastAPI) charge le modèle une seule fois au démarrage et propose trois routes :

- `GET /` vérifie que l'API tourne ;
- `GET /options` renvoie les villes et les types de logement que le modèle connaît ;
- `GET /zones?city=Lyon` renvoie les quartiers de la ville au format GeoJSON, avec leur couleur (voir « Carte des zones ») ;
- `POST /predict` reçoit les caractéristiques d'un logement et renvoie le prix conseillé, avec une fourchette de plus ou moins 15 %.

Les entrées sont contrôlées : une capacité de 40 voyageurs, une ville que le modèle n'a jamais vue (Marseille, par exemple) ou un mois sans données (décembre à février) sont refusés avec un message d'erreur, au lieu de renvoyer un prix inventé.

Exemple d'appel :

```bash
curl -X POST https://ia-airbnb-api.onrender.com/predict -H "Content-Type: application/json" -d '{"city": "Lyon", "room_type": "Entire home/apt", "property_type_grp": "Entire rental unit", "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1, "latitude": 45.75957, "longitude": 4.83664}'
```

Réponse : `{"prix": 202.98, "fourchette_basse": 173.0, "fourchette_haute": 233.0, "devise": "€"}`. En local, remplacer l'adresse par `http://localhost:8000`.

La WebApp (`app/app.py`, Streamlit) propose un formulaire, envoie le logement à l'API et affiche le prix. Un second onglet montre la comparaison des modèles et les statistiques par ville. Par défaut, elle cherche l'API sur `http://localhost:8000`. Une autre adresse se règle avec la variable d'environnement `API_URL`, ou dans les secrets Streamlit pour la version en ligne.

## Carte des zones

Sous le formulaire, la WebApp affiche une carte des quartiers de la ville choisie, en trois couleurs : vert (favorable), orange (à surveiller) et rouge (critique). Elle répond à une question que le prix seul ne règle pas : est-ce un bon quartier pour louer sur Airbnb ? Un clic sur la carte place le logement et remplit la latitude et la longitude du formulaire, ce qui évite de les chercher à la main.

La couleur vient de `scripts/build_zones.py`, qui mesure trois choses par quartier sur les annonces nettoyées (mêmes bornes de prix que `train_airbnb.py`) :

- la demande : le nombre médian d'avis laissés sur les 12 derniers mois. Un avis correspond au moins à un séjour, c'est notre mesure des réservations ;
- le prix médian d'une nuitée ;
- la concurrence : le nombre d'annonces dans le quartier.

Chaque indicateur est transformé en rang de 0 à 1 à l'intérieur de sa ville, puis on fait la moyenne : `score = (rang demande + rang prix + (1 - rang concurrence)) / 3`. Les quartiers sont ensuite coupés en trois tiers : le tiers du haut est vert, celui du milieu orange, celui du bas rouge. Les rangs sont calculés ville par ville parce que les prix de Paris écraseraient tout le reste : sans ça, Paris serait entièrement vert et Lyon entièrement rouge. Une couleur veut donc dire « mieux ou moins bien que les autres quartiers de la même ville ».

Un quartier avec moins de 15 annonces reste gris : trop peu de données pour conclure. C'est le cas de beaucoup de petites communes du Pays Basque (108 zones grises sur 158), et de 9 quartiers sur 62 à Bordeaux. Au survol, chaque quartier affiche son nombre d'annonces, son prix médian et une phrase qui explique sa couleur (par exemple, pour le 2e arrondissement de Lyon : « Atout : prix élevés. Point faible : beaucoup de concurrence. »).

Les contours des quartiers sont ceux publiés par Inside Airbnb (`neighbourhoods.geojson`, aux mêmes dates que les annonces), arrondis à 4 décimales (environ 10 m) pour que le fichier reste léger. La carte passe par l'API, comme la prédiction : la WebApp appelle `GET /zones` et dessine le résultat avec folium. Pour recalculer les zones :

```bash
python scripts/download_insideairbnb.py
python scripts/build_zones.py
```

## Mise en ligne

- L'API est hébergée sur [Render](https://render.com) à partir de `render.yaml` : Render installe `requirements-api.txt` puis lance `uvicorn app.api.main:app --host 0.0.0.0 --port $PORT`. Chaque push sur `main` la redéploie.
- La WebApp est hébergée sur [Streamlit Community Cloud](https://streamlit.io/cloud), qui lance `app/app.py` avec Python 3.12. L'adresse de l'API est réglée dans les secrets de l'app (`API_URL = "https://ia-airbnb-api.onrender.com"`).
- `scikit-learn` est figé à la version 1.10.0 dans les deux fichiers de dépendances : un modèle enregistré avec joblib ne se recharge qu'avec la version qui l'a entraîné.
