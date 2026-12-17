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

# 1. Télécharger les données (environ 58 Mo compressés, 260 Mo une fois décompressés)
python scripts/download_insideairbnb.py

# 2. Nettoyer les données et réentraîner les modèles (facultatif, le modèle est déjà dans models/)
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
scripts/build_demande.py         courbe de demande (occupation selon le prix) pour le revenu mensuel
scripts/build_zones.py           calcul des zones vert / orange / rouge de la carte
models/airbnb_price_model.joblib modèle Random Forest entraîné (20 Mo)
models/model_meta.json           scores des modèles, statistiques par ville, valeurs acceptées
models/demande.json              courbe de demande de chaque ville
models/zones.json                quartiers de chaque ville avec leur couleur (1 Mo)
render.yaml                      déploiement de l'API sur Render
requirements-api.txt             dépendances de l'API seule
data/                            données (créées par le script, non versionnées)
```

## Les données

Les annonces viennent d'[Inside Airbnb](https://insideairbnb.com/get-the-data/) (licence CC BY 4.0), dans les dernières versions publiées en septembre 2026 : 110 198 annonces et 90 colonnes au total.

| Ville | Annonces brutes | Annonces gardées | Prix médian | Prix moyen |
|---|---:|---:|---:|---:|
| Bordeaux | 12 063 | 7 280 | 102,82 € | 123,06 € |
| Lyon | 9 201 | 4 790 | 106,50 € | 119,01 € |
| Paris | 77 149 | 41 026 | 207,25 € | 250,05 € |
| Pays Basque | 11 785 | 7 723 | 131,75 € | 166,29 € |
| Total | 110 198 | 60 819 | | |

## Problèmes rencontrés

Le premier problème est le prix lui-même. Il est stocké en texte (`$75.81`), avec un symbole dollar alors que les montants sont en euros, et il manque dans 45 512 annonces, soit 41 %. Sans prix, une annonce ne sert à rien pour entraîner le modèle, donc on les a retirées. C'est la plus grosse perte du nettoyage : il ne reste que 64 686 annonces exploitables.

Ensuite, certains prix sont aberrants, jusqu'à 100 666 € la nuit. Comme les prix de Paris n'ont rien à voir avec ceux de Lyon, un seuil unique aurait coupé trop de logements parisiens ou gardé trop d'erreurs ailleurs. On calcule donc les bornes ville par ville.

La colonne `bathrooms` est vide dans toutes les annonces gardées. Le nombre de salles de bain se trouve seulement dans `bathrooms_text`, sous forme de texte (« 1 bath », « 2 baths », « 1 shared bath »), et il faut en extraire le nombre.

Il y a aussi `property_type`, qui compte 87 catégories dont beaucoup très rares.

Le premier modèle Random Forest pesait 169 Mo, trop lourd pour GitHub et donc pour le déploiement. En imposant au moins 3 annonces par feuille d'arbre (`min_samples_leaf=3`) et en compressant le fichier, il est passé à 20 Mo, avec un score légèrement meilleur : les arbres apprennent moins par cœur les annonces isolées.

Enfin, deux variables prévues au départ ne servent à rien dans cette version des données. `instant_bookable` est vide partout, et toutes les annonces ont été collectées en septembre, donc le mois de collecte ne peut rien dire de la saisonnalité.

Côté code, avec pandas 3, `groupby().apply()` ne renvoie plus la colonne de regroupement et le script plantait. On a réécrit le filtrage avec `transform`, qui marche avec pandas 2 et 3.

## Nettoyage

Les étapes, dans l'ordre de `train_airbnb.py` :

1. Conversion du prix en nombre (suppression de `$`, `€` et des séparateurs de milliers), puis suppression des annonces sans prix ou à 0 €.
2. Salles de bain : extraction du nombre depuis `bathrooms_text`.
3. Doublons : suppression sur l'identifiant de l'annonce, la date de collecte et la ville (aucun trouvé dans cette version des données).
4. Superhost et réservation instantanée : passage de `t` / `f` à 1 / 0.
5. Prix aberrants, ville par ville : on garde les prix entre Q1 − 1,5 × IQR et Q3 + 2 × IQR, sans descendre sous 15 € ni dépasser 1 000 €.
6. Types de propriété : on garde les 12 plus fréquents, les autres sont regroupés dans « Other ».
7. Valeurs manquantes restantes : remplacées dans le pipeline du modèle, par la médiane pour les nombres et par la valeur la plus fréquente pour les catégories. Ces valeurs sont calculées sur le jeu d'entraînement seulement, pour ne pas faire fuiter d'information du jeu de test.

## Modélisation

Le modèle prend 16 variables : 13 numériques (voyageurs, chambres, lits, salles de bain, nuits minimum, note, nombre d'avis, disponibilité sur 30 jours, latitude, longitude, superhost, réservation instantanée, mois) et 3 catégorielles (ville, type de logement, type de propriété). Les variables numériques sont standardisées et les catégorielles encodées en one-hot. On garde 20 % des annonces pour le test (`random_state=42`).

| Modèle | R² | RMSE | MAE |
|---|---:|---:|---:|
| Régression linéaire simple (nombre de voyageurs) | 0,237 | 127,78 € | 94,90 € |
| Régression linéaire multiple (16 variables) | 0,484 | 105,04 € | 76,82 € |
| Random Forest (100 arbres, profondeur 16, 3 annonces min. par feuille) | 0,688 | 81,75 € | 54,87 € |

Le nombre de voyageurs explique à lui seul moins d'un quart des écarts de prix. La régression multiple fait mieux, mais elle suppose que chaque variable joue de façon linéaire, ce qui ne colle pas avec la localisation : la latitude et la longitude n'ont de sens qu'ensemble, quartier par quartier. La Random Forest capte ces effets et se trompe en moyenne de 55 € par nuit. C'est elle que l'API utilise.

Ses erreurs ne sont pas les mêmes partout. Elle se trompe en moyenne de 28 € à Lyon et de 65 € à Paris, où les prix sont plus hauts et plus dispersés. Elle tire aussi les prix vers le milieu : elle surestime les logements à moins de 200 € d'environ 25 €, et sous-estime ceux à plus de 400 € de plus de 100 €. La latitude et la longitude pèsent à elles deux 40 % des décisions du modèle, devant le nombre de chambres (21 %).

## API et WebApp

L'API (`app/api/main.py`, FastAPI) charge le modèle une seule fois au démarrage et propose trois routes :

- `GET /` vérifie que l'API tourne ;
- `GET /options` renvoie les villes et les types de logement que le modèle connaît ;
- `POST /revenu` reçoit le même logement que `/predict` et renvoie le revenu du mois pour des prix de -30 % à +30 %, avec le prix qui rapporte le plus (voir « Revenu mensuel ») ;
- `GET /zones?city=Lyon` renvoie les quartiers de la ville au format GeoJSON, avec leur couleur (voir « Carte des zones ») ;
- `POST /predict` reçoit les caractéristiques d'un logement et renvoie le prix conseillé, avec une fourchette de plus ou moins 15 %.

Les entrées sont contrôlées : une capacité de 40 voyageurs ou une ville que le modèle n'a jamais vue (Marseille, par exemple) sont refusées avec un message d'erreur, au lieu de renvoyer un prix inventé.

Exemple d'appel :

```bash
curl -X POST https://ia-airbnb-api.onrender.com/predict -H "Content-Type: application/json" -d '{"city": "Lyon", "room_type": "Entire home/apt", "property_type_grp": "Entire rental unit", "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1, "latitude": 45.75957, "longitude": 4.83664}'
```

Réponse : `{"prix": 202.98, "fourchette_basse": 173.0, "fourchette_haute": 233.0, "devise": "€"}`. En local, remplacer l'adresse par `http://localhost:8000`.

La WebApp (`app/app.py`, Streamlit) propose un formulaire, envoie le logement à l'API et affiche le prix. Un second onglet montre la comparaison des modèles et les statistiques par ville. Par défaut, elle cherche l'API sur `http://localhost:8000`. Une autre adresse se règle avec la variable d'environnement `API_URL`, ou dans les secrets Streamlit pour la version en ligne.

## Revenu mensuel : quel prix rapporte le plus ?

Après le prix conseillé, la WebApp affiche une courbe du revenu du mois selon le prix demandé, de -30 % à +30 % du prix du marché, et indique le prix qui rapporte le plus. Le prix d'une nuitée ne dit pas tout : un prix plus haut rapporte plus par nuit, mais le logement se loue moins souvent. Ce qui compte pour un propriétaire, c'est le revenu sur le mois.

Le calcul est fait par l'API (`POST /revenu`, mêmes entrées que `/predict`) :

```text
revenu du mois = prix x nuits louées        nuits louées = 30 x occupation(prix relatif)
```

La courbe d'occupation vient de `scripts/build_demande.py`, ville par ville :

1. Les nuits louées par an de chaque annonce sont estimées avec la méthode d'Inside Airbnb : avis des 12 derniers mois / 0,5 (environ un voyageur sur deux laisse un avis) x durée du séjour (le nombre de nuits minimum, au moins 3), plafonnées à 255 nuits (70 %).
2. Le prix relatif d'une annonce est son prix divisé par le prix médian des annonces comparables : même quartier, même type de logement, même capacité. À 1,2, l'annonce est 20 % plus chère que ses voisines.
3. On ajuste une droite `occupation = a + b x prix relatif` sur les annonces entre 0,7 et 1,6.

| Ville | Occupation au prix du marché | Effet de +10 % de prix sur l'occupation | Annonces utilisées |
|---|---:|---:|---:|
| Bordeaux | 20 % | -1,2 point | 4 977 |
| Lyon | 26 % | -1,0 point | 3 444 |
| Paris | 21 % | -0,6 point | 26 075 |
| Pays Basque | 16 % | -1,3 point | 4 988 |

L'occupation baisse bien quand le prix monte, dans les quatre villes. Mais elle baisse moins vite que le prix ne monte : dans ces données, augmenter un peu son prix augmente presque toujours le revenu, et le meilleur prix est au-dessus du prix du marché. Sans limite, le calcul conseillerait de doubler le prix à Paris, ce qui n'est pas crédible. Un logement plus cher que ses voisins est souvent aussi plus grand ou mieux équipé, donc son occupation baisse moins que celle d'un même logement dont on augmenterait simplement le prix (biais de confusion). La pente est donc sous-estimée. C'est pour ça qu'on ne cherche le meilleur prix qu'entre -30 % et +30 % du prix du marché, et qu'il faut lire le résultat comme une tendance, pas comme un prix exact. Pour recalculer la courbe :

```bash
python scripts/download_insideairbnb.py
python scripts/build_demande.py
```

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
