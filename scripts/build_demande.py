"""
Courbe de demande : comment le taux d'occupation baisse quand le prix monte.

Elle sert à la courbe du revenu mensuel de la WebApp (route POST /revenu de l'API) :
le modèle donne le prix du marché, cette courbe dit combien de nuits on loue
à chaque prix, et le revenu du mois vaut prix x nuits louées.

Méthode, ville par ville :
1. Taux d'occupation estimé de chaque annonce, avec la méthode d'Inside Airbnb :
   nuits louées sur un an = avis des 12 derniers mois / 0,5 x durée du séjour,
   - 0,5 : environ un voyageur sur deux laisse un avis ;
   - durée du séjour : le nombre de nuits minimum, au moins 3 (séjour moyen), au plus 30 ;
   - plafond de 255 nuits par an (70 %), comme Inside Airbnb.
2. Prix relatif de chaque annonce : son prix divisé par le prix médian des annonces
   comparables (même quartier, même type de logement, même capacité, au moins 5 annonces).
   1,2 veut dire « 20 % plus cher que les logements comparables ».
3. Droite occupation = a + b x prix relatif, ajustée sur les annonces entre 0,7 et 1,6.
   b est négatif : plus on est cher par rapport aux voisins, moins on loue.

Limite : un logement plus cher que ses voisins est souvent mieux (plus grand, mieux
équipé). Son occupation baisse donc moins que celle d'un même logement dont on
augmenterait le prix. La pente b est sous-estimée, c'est pourquoi l'API ne cherche
le meilleur prix qu'entre -30 % et +30 % du prix du marché.

Sortie : models/demande.json, lu par l'API.

Usage (depuis la racine du projet) :
  python scripts/download_insideairbnb.py
  python scripts/build_demande.py
"""
import json
import os

import numpy as np
import pandas as pd

OUT_PATH = "models/demande.json"
TAUX_AVIS = 0.5
NUITS_MAX_AN = 255
PLAGE_AJUSTEMENT = (0.7, 1.6)
MIN_COMPARABLES = 5

FICHIERS = {
    "Bordeaux": "data/listings.csv",
    "Lyon": "data/listings-2.csv",
    "Paris": "data/listings-3.csv",
    "Pays Basque": "data/listings-4.csv",
}
COLONNES = ["neighbourhood_cleansed", "room_type", "accommodates", "price",
            "number_of_reviews_ltm", "minimum_nights"]


def prix_nettoye(df):
    """Même nettoyage du prix que train_airbnb.py : texte -> nombre, puis bornes IQR de la ville."""
    prix = pd.to_numeric(
        df["price"].astype(str).str.replace("$", "", regex=False)
        .str.replace("€", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    df = df.assign(prix=prix)
    df = df[df["prix"] > 0]
    q1, q3 = df["prix"].quantile([0.25, 0.75])
    iqr = q3 - q1
    return df[df["prix"].between(max(q1 - 1.5 * iqr, 15.0), min(q3 + 2.0 * iqr, 1000.0))]


def courbe_ville(path):
    df = prix_nettoye(pd.read_csv(path, usecols=COLONNES, low_memory=False))

    sejour = df["minimum_nights"].clip(lower=3, upper=30)
    nuits_an = (df["number_of_reviews_ltm"] / TAUX_AVIS * sejour).clip(upper=NUITS_MAX_AN)
    df["occupation"] = nuits_an / 365

    groupes = df.groupby(["neighbourhood_cleansed", "room_type", "accommodates"])["prix"]
    df["prix_relatif"] = df["prix"] / groupes.transform("median")
    df = df[groupes.transform("size") >= MIN_COMPARABLES]

    ajust = df[df["prix_relatif"].between(*PLAGE_AJUSTEMENT)].dropna(subset=["occupation", "prix_relatif"])
    b, a = np.polyfit(ajust["prix_relatif"], ajust["occupation"], 1)

    # Moyennes par tranche de prix relatif, pour vérifier la droite (README, vidéo)
    tranches = pd.cut(ajust["prix_relatif"], np.arange(0.7, 1.61, 0.1))
    points = ajust.groupby(tranches, observed=True)["occupation"].mean()

    return {
        "a": round(float(a), 4),
        "b": round(float(b), 4),
        "occupation_prix_marche": round(float(a + b), 4),
        "nb_annonces": int(len(ajust)),
        "observe": {f"{t.left:.1f}-{t.right:.1f}": round(float(v), 4) for t, v in points.items()},
    }


if __name__ == "__main__":
    demande = {}
    for city, path in FICHIERS.items():
        demande[city] = courbe_ville(path)
        c = demande[city]
        print(f"[OK] {city} : occupation = {c['a']:.3f} {c['b']:+.3f} x prix relatif "
              f"({c['occupation_prix_marche']:.0%} au prix du marché, {c['nb_annonces']} annonces)")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(demande, f, ensure_ascii=False, indent=2)
    print(f"[OK] {OUT_PATH}")
