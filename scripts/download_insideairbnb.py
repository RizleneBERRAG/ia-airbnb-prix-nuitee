"""
Télécharge les fichiers listings.csv.gz d'Inside Airbnb (http://insideairbnb.com/get-the-data/)
pour Bordeaux, Lyon, Paris et le Pays Basque, puis les décompresse dans data/
sous les noms qu'attend train_airbnb.py.

Usage (depuis la racine du projet) :
  python scripts/download_insideairbnb.py
"""
import gzip
import os
import shutil

import requests

RAW_DIR = "data/raw"  # fichiers .csv.gz d'origine
DATA_DIR = "data"     # fichiers décompressés lus par train_airbnb.py
os.makedirs(RAW_DIR, exist_ok=True)

# Dernières données publiées par Inside Airbnb (septembre 2026)
# ville : (url, nom du fichier attendu par train_airbnb.py)
SOURCES = {
    "bordeaux": (
        "https://data.insideairbnb.com/france/nouvelle-aquitaine/bordeaux/2026-09-17/data/listings.csv.gz",
        "listings.csv",
    ),
    "lyon": (
        "https://data.insideairbnb.com/france/auvergne-rhone-alpes/lyon/2026-09-17/data/listings.csv.gz",
        "listings-2.csv",
    ),
    "paris": (
        "https://data.insideairbnb.com/france/ile-de-france/paris/2026-09-16/data/listings.csv.gz",
        "listings-3.csv",
    ),
    "pays_basque": (
        "https://data.insideairbnb.com/france/pyr%C3%A9n%C3%A9es-atlantiques/pays-basque/2026-09-19/data/listings.csv.gz",
        "listings-4.csv",
    ),
}


def download_all():
    for city, (url, csv_name) in SOURCES.items():
        date_tag = url.split("/")[-3]
        gz_path = os.path.join(RAW_DIR, f"{city}_{date_tag}_listings.csv.gz")
        csv_path = os.path.join(DATA_DIR, csv_name)

        if os.path.exists(gz_path):
            print(f"[SKIP] Déjà présent : {gz_path}")
        else:
            print(f"[GET] {url} -> {gz_path}")
            r = requests.get(url, stream=True, timeout=60)
            r.raise_for_status()
            with open(gz_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)

        # Décompression vers le nom lu par train_airbnb.py
        with gzip.open(gz_path, "rb") as src, open(csv_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"[OK] {city} -> {csv_path}")


if __name__ == "__main__":
    download_all()
