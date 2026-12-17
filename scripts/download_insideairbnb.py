"""
Script d'aide pour télécharger l'ensemble des fichiers listings.csv.gz
depuis Inside Airbnb (http://insideairbnb.com/get-the-data/) pour :
- Bordeaux (bordeaux)
- Lyon (lyon)
- Paris (paris)
- Pays Basque (pays-basque)

Usage :
  Renseigne ci-dessous les URLs exactes des dates disponibles sur Inside Airbnb,
  puis lance : python scripts/download_insideairbnb.py
"""
import os
import requests

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Exemple de structure d'URL Inside Airbnb (remplacer/compléter avec toutes les dates affichées sur le site)
URLS = {
    "bordeaux": [
        # "https://data.insideairbnb.com/france/nouvelle-aquitaine/bordeaux/2026-09-19/data/listings.csv.gz",
    ],
    "lyon": [
        # "https://data.insideairbnb.com/france/auvergne-rhone-alpes/lyon/2026-09-19/data/listings.csv.gz",
    ],
    "paris": [
        # "https://data.insideairbnb.com/france/ile-de-france/paris/2026-09-19/data/listings.csv.gz",
    ],
    "pays_basque": [
        # "https://data.insideairbnb.com/france/nouvelle-aquitaine/pays-basque/2026-09-19/data/listings.csv.gz",
    ],
}

def download_all():
    for city, urls in URLS.items():
        for url in urls:
            date_tag = url.split("/")[-3]
            out_path = os.path.join(OUTPUT_DIR, f"{city}_{date_tag}_listings.csv.gz")
            if os.path.exists(out_path):
                print(f"[SKIP] Déjà présent : {out_path}")
                continue
            print(f"[GET] {url} -> {out_path}")
            r = requests.get(url, stream=True, timeout=60)
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
            print(f"[OK] {out_path}")

if __name__ == "__main__":
    download_all()
