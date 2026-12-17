"""
Construit la carte des zones (vert / orange / rouge) affichée dans la WebApp.

Pour chaque quartier de chaque ville, on mesure l'intérêt de la zone pour un
propriétaire qui veut mettre son logement sur Airbnb, avec trois indicateurs :
  - demande     : nombre médian d'avis laissés sur les 12 derniers mois
                  (un avis = au moins un séjour, c'est notre mesure des réservations) ;
  - prix        : prix médian d'une nuitée ;
  - concurrence : nombre d'annonces dans le quartier (beaucoup = plus difficile de se démarquer).

Chaque indicateur est converti en rang de 0 à 1 *à l'intérieur de sa ville*
(sinon Paris serait tout vert et Lyon tout rouge), puis on fait la moyenne :
    score = (rang demande + rang prix + (1 - rang concurrence)) / 3
Les quartiers sont ensuite coupés en trois tiers : vert (favorable),
orange (à surveiller), rouge (critique). Un quartier avec moins de
MIN_ANNONCES annonces reste gris : pas assez de données pour conclure.

Entrées : data/listings*.csv (scripts/download_insideairbnb.py) et les contours
des quartiers publiés par Inside Airbnb (téléchargés ici dans data/raw/geo/).
Sortie  : models/zones.json, lu par l'API (route GET /zones).

Usage (depuis la racine du projet) :
  python scripts/download_insideairbnb.py
  python scripts/build_zones.py
"""
import json
import os

import numpy as np
import pandas as pd
import requests

MIN_ANNONCES = 15
GEO_DIR = "data/raw/geo"
OUT_PATH = "models/zones.json"

# ville : (fichier d'annonces, adresse des contours des quartiers, même date que les annonces)
SOURCES = {
    "Bordeaux": (
        "data/listings.csv",
        "https://data.insideairbnb.com/france/nouvelle-aquitaine/bordeaux/2026-09-17/visualisations/neighbourhoods.geojson",
    ),
    "Lyon": (
        "data/listings-2.csv",
        "https://data.insideairbnb.com/france/auvergne-rhone-alpes/lyon/2026-09-17/visualisations/neighbourhoods.geojson",
    ),
    "Paris": (
        "data/listings-3.csv",
        "https://data.insideairbnb.com/france/ile-de-france/paris/2026-09-16/visualisations/neighbourhoods.geojson",
    ),
    "Pays Basque": (
        "data/listings-4.csv",
        "https://data.insideairbnb.com/france/pyr%C3%A9n%C3%A9es-atlantiques/pays-basque/2026-09-19/visualisations/neighbourhoods.geojson",
    ),
}

COULEURS = {"vert": "#2e9d4f", "orange": "#f0a030", "rouge": "#d64541", "gris": "#b0b0b0"}


def charger_contours(city, url):
    os.makedirs(GEO_DIR, exist_ok=True)
    path = os.path.join(GEO_DIR, f"{city.lower().replace(' ', '_')}_neighbourhoods.geojson")
    if not os.path.exists(path):
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def nettoyer_prix(df):
    """Même nettoyage du prix que train_airbnb.py : texte -> nombre, puis bornes IQR de la ville."""
    prix = (
        df["price"].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace("€", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .pipe(pd.to_numeric, errors="coerce")
    )
    df = df.assign(price_clean=prix)
    df = df[df["price_clean"] > 0]
    q1, q3 = df["price_clean"].quantile([0.25, 0.75])
    iqr = q3 - q1
    basse, haute = max(q1 - 1.5 * iqr, 15.0), min(q3 + 2.0 * iqr, 1000.0)
    return df[df["price_clean"].between(basse, haute)]


def arrondir(coords):
    """Arrondit les coordonnées à 4 décimales (environ 10 m) pour alléger le fichier."""
    if isinstance(coords[0], (int, float)):
        return [round(coords[0], 4), round(coords[1], 4)]
    return [arrondir(c) for c in coords]


def raison(rang_demande, rang_prix, rang_concurrence):
    """Phrase courte qui explique la couleur, à partir du point le plus fort et du plus faible."""
    points = {
        "forte demande": rang_demande,
        "prix élevés": rang_prix,
        "peu de concurrence": 1 - rang_concurrence,
    }
    faiblesses = {
        "forte demande": "demande faible",
        "prix élevés": "prix bas",
        "peu de concurrence": "beaucoup de concurrence",
    }
    fort = max(points, key=points.get)
    faible = min(points, key=points.get)
    return f"Atout : {fort}. Point faible : {faiblesses[faible]}."


def zones_ville(city, csv_path, url):
    df = pd.read_csv(
        csv_path,
        usecols=["neighbourhood_cleansed", "price", "number_of_reviews_ltm"],
        low_memory=False,
    )
    df = nettoyer_prix(df)

    stats = df.groupby("neighbourhood_cleansed").agg(
        nb_annonces=("price_clean", "size"),
        prix_median=("price_clean", "median"),
        avis_12_mois=("number_of_reviews_ltm", "median"),
    )

    assez = stats["nb_annonces"] >= MIN_ANNONCES
    # Rangs calculés seulement entre quartiers qui ont assez d'annonces
    rangs = pd.DataFrame(
        {
            "demande": stats.loc[assez, "avis_12_mois"].rank(pct=True),
            "prix": stats.loc[assez, "prix_median"].rank(pct=True),
            "concurrence": stats.loc[assez, "nb_annonces"].rank(pct=True),
        }
    )
    stats["score"] = (rangs["demande"] + rangs["prix"] + (1 - rangs["concurrence"])) / 3

    # Trois tiers de la ville : le tiers du haut est vert, celui du bas rouge
    s1, s2 = stats.loc[assez, "score"].quantile([1 / 3, 2 / 3])
    stats["couleur"] = np.select(
        [~assez, stats["score"] >= s2, stats["score"] >= s1],
        ["gris", "vert", "orange"],
        default="rouge",
    )

    geo = charger_contours(city, url)
    features = []
    sans_annonce = []
    for feat in geo["features"]:
        nom = feat["properties"]["neighbourhood"]
        if nom not in stats.index:
            sans_annonce.append(nom)
            props = {"quartier": nom, "couleur": "gris", "nb_annonces": 0,
                     "explication": "Aucune annonce avec un prix dans ce quartier."}
        else:
            z = stats.loc[nom]
            props = {
                "quartier": nom,
                "couleur": z["couleur"],
                "nb_annonces": int(z["nb_annonces"]),
                "prix_median": round(float(z["prix_median"]), 2),
                "avis_12_mois": float(z["avis_12_mois"]),
            }
            if z["couleur"] == "gris":
                props["explication"] = f"Moins de {MIN_ANNONCES} annonces : pas assez de données pour conclure."
            else:
                props["score"] = round(float(z["score"]), 3)
                r = rangs.loc[nom]
                props["explication"] = raison(r["demande"], r["prix"], r["concurrence"])
        props["couleur_hex"] = COULEURS[props["couleur"]]
        features.append({
            "type": "Feature",
            "properties": props,
            "geometry": {
                "type": feat["geometry"]["type"],
                "coordinates": arrondir(feat["geometry"]["coordinates"]),
            },
        })

    compte = pd.Series([f["properties"]["couleur"] for f in features]).value_counts().to_dict()
    print(f"[OK] {city} : {len(features)} quartiers {compte}"
          + (f", {len(sans_annonce)} sans annonce" if sans_annonce else ""))
    return {"type": "FeatureCollection", "features": features}


if __name__ == "__main__":
    zones = {city: zones_ville(city, csv, url) for city, (csv, url) in SOURCES.items()}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(zones, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[OK] {OUT_PATH} : {os.path.getsize(OUT_PATH) / 1e6:.2f} Mo")
