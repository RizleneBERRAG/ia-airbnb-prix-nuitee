"""
API du modèle de prix Airbnb.

Elle charge le modèle entraîné par train_airbnb.py (Random Forest) et renvoie
le prix conseillé pour une nuitée à partir des caractéristiques d'un logement.

Lancement (depuis la racine du projet) :
    uvicorn app.api.main:app --reload

Documentation interactive : http://localhost:8000/docs
"""
import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, "models", "airbnb_price_model.joblib")
META_PATH = os.path.join(BASE_DIR, "models", "model_meta.json")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        f"Modèle introuvable : {MODEL_PATH}. Lance d'abord : python train_airbnb.py"
    )

# Chargés une seule fois au démarrage, pas à chaque requête
model = joblib.load(MODEL_PATH)
with open(META_PATH, encoding="utf-8") as f:
    meta = json.load(f)

# Carte des zones (scripts/build_zones.py). Facultative : sans elle, seule la route /zones est indisponible
ZONES_PATH = os.path.join(BASE_DIR, "models", "zones.json")
zones = None
if os.path.exists(ZONES_PATH):
    with open(ZONES_PATH, encoding="utf-8") as f:
        zones = json.load(f)

app = FastAPI(
    title="API prix Airbnb",
    description="Prédit le prix d'une nuitée Airbnb (Bordeaux, Lyon, Paris, Pays Basque).",
    version="1.0",
)


class Logement(BaseModel):
    """Caractéristiques envoyées par la WebApp (mêmes noms que les colonnes du modèle)."""

    city: str = Field(..., examples=["Lyon"])
    room_type: str = Field(..., examples=["Entire home/apt"])
    property_type_grp: str = Field(..., examples=["Entire rental unit"])
    accommodates: int = Field(..., ge=1, le=16, description="Nombre de voyageurs")
    bedrooms: int = Field(..., ge=0, le=10)
    beds: int = Field(..., ge=1, le=16)
    bathrooms: float = Field(..., ge=0.5, le=10)
    minimum_nights: int = Field(2, ge=1, le=365)
    review_scores_rating: float = Field(4.7, ge=1, le=5)
    number_of_reviews: int = Field(25, ge=0)
    availability_30: int = Field(15, ge=0, le=30)
    latitude: float
    longitude: float
    host_is_superhost: bool = False
    instant_bookable: bool = False
    scrape_month: int = Field(9, ge=1, le=12, description="Mois de référence (saisonnalité)")


class Prediction(BaseModel):
    prix: float
    fourchette_basse: float
    fourchette_haute: float
    devise: str = "€"


@app.get("/")
def accueil():
    """Permet de vérifier que l'API tourne."""
    return {"statut": "ok", "modele": "Random Forest", "villes": meta["cities"]}


@app.get("/options")
def options():
    """Valeurs acceptées pour les listes déroulantes de la WebApp."""
    return {
        "villes": meta["cities"],
        "types_logement": meta["room_types"],
        "types_propriete": meta["property_types"],
        "coordonnees_villes": meta["city_coords"],
    }


@app.get("/zones")
def zones_ville(city: str):
    """Quartiers de la ville au format GeoJSON, avec leur couleur (vert, orange, rouge ou gris)."""
    if zones is None:
        raise HTTPException(
            status_code=503,
            detail="Carte des zones absente. Lance : python scripts/build_zones.py",
        )
    if city not in zones:
        raise HTTPException(
            status_code=404,
            detail=f"Ville inconnue : '{city}'. Valeurs possibles : {list(zones)}",
        )
    return zones[city]


@app.post("/predict", response_model=Prediction)
def predire(logement: Logement):
    # Le modèle n'a appris que ces valeurs : on refuse le reste plutôt que de prédire n'importe quoi
    for champ, valeurs in [
        ("city", meta["cities"]),
        ("room_type", meta["room_types"]),
        ("property_type_grp", meta["property_types"]),
    ]:
        if getattr(logement, champ) not in valeurs:
            raise HTTPException(
                status_code=422,
                detail=f"{champ} inconnu : '{getattr(logement, champ)}'. Valeurs possibles : {valeurs}",
            )

    # Les collectes de décembre à février n'ont pas de prix : le modèle n'a pas appris ces mois-là
    mois_appris = sorted(int(m) for m in meta.get("prix_median_par_mois", {}).get(logement.city, {}))
    if mois_appris and logement.scrape_month not in mois_appris:
        raise HTTPException(
            status_code=422,
            detail=f"scrape_month {logement.scrape_month} non appris pour {logement.city}. "
                   f"Mois possibles : {mois_appris}",
        )

    donnees = logement.model_dump()
    # Le modèle attend des 0/1 pour ces deux colonnes (voir train_airbnb.py)
    donnees["host_is_superhost_bin"] = int(donnees.pop("host_is_superhost"))
    donnees["instant_bookable_bin"] = int(donnees.pop("instant_bookable"))

    prix = float(model.predict(pd.DataFrame([donnees]))[0])
    return Prediction(
        prix=round(prix, 2),
        fourchette_basse=round(prix * 0.85),
        fourchette_haute=round(prix * 1.15),
    )
