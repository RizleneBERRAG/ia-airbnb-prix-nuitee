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

# Courbe de demande (scripts/build_demande.py), pour la route /revenu. Facultative elle aussi
DEMANDE_PATH = os.path.join(BASE_DIR, "models", "demande.json")
demande = None
if os.path.exists(DEMANDE_PATH):
    with open(DEMANDE_PATH, encoding="utf-8") as f:
        demande = json.load(f)

# On ne cherche le meilleur prix qu'entre -30 % et +30 % du prix du marché :
# au-delà, la courbe de demande n'est plus fiable (voir scripts/build_demande.py)
PLAGE_PRIX = [round(0.70 + 0.05 * i, 2) for i in range(13)]
NUITS_PAR_MOIS = 30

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


class PointRevenu(BaseModel):
    prix: float
    ecart: float = Field(..., description="Écart au prix du marché, en % (-30 à +30)")
    nuits_louees: float
    revenu_mensuel: float


class Revenu(BaseModel):
    prix_marche: float
    revenu_prix_marche: float
    prix_optimal: float
    revenu_optimal: float
    gain_mensuel: float
    occupation_prix_marche: float
    courbe: list[PointRevenu]
    devise: str = "€"


def prix_marche(logement: Logement) -> float:
    """Prix prédit par la Random Forest (le même calcul sert à /predict et à /revenu)."""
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

    donnees = logement.model_dump()
    # Le modèle attend des 0/1 pour ces deux colonnes (voir train_airbnb.py)
    donnees["host_is_superhost_bin"] = int(donnees.pop("host_is_superhost"))
    donnees["instant_bookable_bin"] = int(donnees.pop("instant_bookable"))

    return float(model.predict(pd.DataFrame([donnees]))[0])


@app.post("/predict", response_model=Prediction)
def predire(logement: Logement):
    prix = prix_marche(logement)
    return Prediction(
        prix=round(prix, 2),
        fourchette_basse=round(prix * 0.85),
        fourchette_haute=round(prix * 1.15),
    )


@app.post("/revenu", response_model=Revenu)
def revenu(logement: Logement):
    """Revenu du mois selon le prix demandé, et prix qui rapporte le plus.

    revenu = prix x nuits louées, avec nuits louées = 30 x occupation(prix relatif),
    l'occupation venant de la courbe de demande de la ville (scripts/build_demande.py).
    """
    if demande is None:
        raise HTTPException(
            status_code=503,
            detail="Courbe de demande absente. Lance : python scripts/build_demande.py",
        )
    p0 = prix_marche(logement)
    a, b = demande[logement.city]["a"], demande[logement.city]["b"]

    courbe = []
    for r in PLAGE_PRIX:
        # Occupation bornée entre 2 % et 70 % (le plafond d'Inside Airbnb)
        occupation = min(max(a + b * r, 0.02), 0.70)
        nuits = NUITS_PAR_MOIS * occupation
        courbe.append(PointRevenu(
            prix=round(p0 * r, 2),
            ecart=round((r - 1) * 100),
            nuits_louees=round(nuits, 1),
            revenu_mensuel=round(p0 * r * nuits, 2),
        ))

    marche = next(pt for pt in courbe if pt.ecart == 0)
    meilleur = max(courbe, key=lambda pt: pt.revenu_mensuel)
    return Revenu(
        prix_marche=round(p0, 2),
        revenu_prix_marche=marche.revenu_mensuel,
        prix_optimal=meilleur.prix,
        revenu_optimal=meilleur.revenu_mensuel,
        gain_mensuel=round(meilleur.revenu_mensuel - marche.revenu_mensuel, 2),
        occupation_prix_marche=round(a + b, 4),
        courbe=courbe,
    )
