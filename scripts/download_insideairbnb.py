"""
Télécharge les fichiers listings.csv.gz d'Inside Airbnb (https://insideairbnb.com/fr/get-the-data/)
pour Bordeaux, Lyon, Paris et le Pays Basque, à toutes les dates de collecte des 12 derniers mois.

Inside Airbnb collecte les annonces une fois par mois, mais sa page n'affiche que la
dernière collecte. Les précédentes restent téléchargeables à la même adresse en changeant
la date : on les a trouvées en testant chaque jour d'octobre 2025 à septembre 2026.
(Bordeaux, Lyon et le Pays Basque remontent jusqu'en 2024 ; Paris seulement à novembre 2025.)

- Tous les fichiers sont gardés compressés dans data/raw/<ville>_<date>_listings.csv.gz :
  train_airbnb.py les lit directement.
- La dernière collecte de chaque ville est aussi décompressée dans data/ sous les noms
  utilisés par le notebook et par scripts/build_zones.py (listings.csv, listings-2.csv...).

Usage (depuis la racine du projet) :
  python scripts/download_insideairbnb.py
"""
import gzip
import os
import shutil

import requests

RAW_DIR = "data/raw"  # fichiers .csv.gz d'origine, toutes dates
DATA_DIR = "data"     # dernière collecte décompressée, pour le notebook et la carte
os.makedirs(RAW_DIR, exist_ok=True)

BASE_URL = "https://data.insideairbnb.com/france"

# ville : (chemin sur Inside Airbnb, dates de collecte, nom du fichier de la dernière collecte)
SOURCES = {
    "bordeaux": (
        "nouvelle-aquitaine/bordeaux",
        ["2025-10-24", "2025-11-21", "2025-12-22", "2026-01-18", "2026-02-19", "2026-03-25",
         "2026-04-23", "2026-05-25", "2026-06-22", "2026-07-18", "2026-08-25", "2026-09-17"],
        "listings.csv",
    ),
    "lyon": (
        "auvergne-rhone-alpes/lyon",
        ["2025-10-24", "2025-11-21", "2025-12-22", "2026-01-18", "2026-02-19", "2026-03-25",
         "2026-04-23", "2026-05-25", "2026-06-22", "2026-07-18", "2026-08-25", "2026-09-17"],
        "listings-2.csv",
    ),
    "paris": (
        "ile-de-france/paris",
        ["2025-11-12", "2025-12-13", "2026-01-17", "2026-02-18", "2026-03-21", "2026-04-19",
         "2026-05-23", "2026-06-16", "2026-07-15", "2026-08-15", "2026-09-16"],
        "listings-3.csv",
    ),
    "pays_basque": (
        "pyr%C3%A9n%C3%A9es-atlantiques/pays-basque",
        ["2025-10-24", "2025-11-23", "2025-12-25", "2026-01-20", "2026-02-25", "2026-03-26",
         "2026-04-24", "2026-05-26", "2026-06-23", "2026-07-20", "2026-08-27", "2026-09-19"],
        "listings-4.csv",
    ),
}


def telecharger(url, chemin):
    if os.path.exists(chemin):
        print(f"[SKIP] Déjà présent : {chemin}")
        return
    print(f"[GET] {url}")
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    tmp = chemin + ".part"  # un téléchargement coupé ne laisse pas de fichier à moitié écrit
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
    os.replace(tmp, chemin)


def download_all():
    for city, (chemin_ville, dates, csv_name) in SOURCES.items():
        for date in dates:
            url = f"{BASE_URL}/{chemin_ville}/{date}/data/listings.csv.gz"
            telecharger(url, os.path.join(RAW_DIR, f"{city}_{date}_listings.csv.gz"))

        # Dernière collecte décompressée, sous le nom attendu par le notebook et la carte
        dernier = os.path.join(RAW_DIR, f"{city}_{dates[-1]}_listings.csv.gz")
        with gzip.open(dernier, "rb") as src, open(os.path.join(DATA_DIR, csv_name), "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"[OK] {city} : {len(dates)} collectes, la dernière ({dates[-1]}) -> data/{csv_name}")


if __name__ == "__main__":
    download_all()
