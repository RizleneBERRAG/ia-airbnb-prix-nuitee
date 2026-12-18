import glob
import json
import os
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# 1. Chargement de toutes les collectes (Bordeaux, Lyon, Paris, Pays Basque)
# scripts/download_insideairbnb.py range chaque collecte mensuelle dans
# data/raw/<ville>_<date>_listings.csv.gz : on les lit toutes, sans les décompresser.
VILLES = {"bordeaux": "Bordeaux", "lyon": "Lyon", "paris": "Paris", "pays_basque": "Pays Basque"}

# Seules les colonnes utiles sont lues : 47 fichiers complets ne tiendraient pas en mémoire
COLONNES = [
    "id", "last_scraped", "price", "accommodates", "bedrooms", "beds", "bathrooms",
    "bathrooms_text", "minimum_nights", "review_scores_rating", "number_of_reviews",
    "availability_30", "latitude", "longitude", "host_is_superhost", "instant_bookable",
    "room_type", "property_type",
]

dfs = []
for path in sorted(glob.glob("data/raw/*_listings.csv.gz")):
    m = re.match(r"(.+)_(\d{4}-\d{2}-\d{2})_listings\.csv\.gz", os.path.basename(path))
    if not m or m.group(1) not in VILLES:
        continue
    tmp = pd.read_csv(path, usecols=lambda c: c in COLONNES, low_memory=False)
    tmp["city"] = VILLES[m.group(1)]
    tmp["collecte"] = m.group(2)
    dfs.append(tmp)

if not dfs:
    raise FileNotFoundError("Aucune collecte dans data/raw/. Lance d'abord : python scripts/download_insideairbnb.py")

df_raw = pd.concat(dfs, ignore_index=True)
print(f"{len(dfs)} collectes chargées : {df_raw.shape[0]:,} lignes")
print(df_raw.groupby("city")["collecte"].nunique().rename("collectes").to_string())

# 2. Nettoyage du prix cible
def clean_price(series):
    return (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace("€", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .pipe(pd.to_numeric, errors="coerce")
    )

df = df_raw.copy()
df["price_clean"] = clean_price(df["price"])
df = df[df["price_clean"].notnull() & (df["price_clean"] > 0)].copy()

# Le mois de collecte porte maintenant la saisonnalité (12 mois différents au lieu d'un seul)
df["last_scraped_dt"] = pd.to_datetime(df["last_scraped"], errors="coerce")
df["scrape_month"] = df["last_scraped_dt"].dt.month.fillna(pd.to_datetime(df["collecte"]).dt.month).astype(int)

if "bathrooms_text" in df.columns:
    bath_ext = (
        df["bathrooms_text"]
        .astype(str)
        .str.extract(r"(\d+\.?\d*)")[0]
        .pipe(pd.to_numeric, errors="coerce")
    )
    df["bathrooms"] = df["bathrooms"].fillna(bath_ext)

# Une annonce peut apparaître une fois par collecte, pas plus
df = df.drop_duplicates(subset=["id", "collecte", "city"])
df["host_is_superhost_bin"] = (df["host_is_superhost"].astype(str).str.lower() == "t").astype(int)
df["instant_bookable_bin"] = (df["instant_bookable"].astype(str).str.lower() == "t").astype(int)

# 3. Filtrage outliers IQR par ville
# Bornes calculées ville par ville (transform garde la colonne "city", y compris avec pandas 3)
prix_par_ville = df.groupby("city")["price_clean"]
q1 = prix_par_ville.transform(lambda s: s.quantile(0.25))
q3 = prix_par_ville.transform(lambda s: s.quantile(0.75))
iqr = q3 - q1
lower = (q1 - 1.5 * iqr).clip(lower=15.0)
upper = (q3 + 2.0 * iqr).clip(upper=1000.0)

df_clean = df[(df["price_clean"] >= lower) & (df["price_clean"] <= upper)].reset_index(drop=True)
print(f"Dataset nettoyé : {df_clean.shape[0]:,} lignes, {df_clean['id'].nunique():,} annonces différentes")

top_props = df_clean["property_type"].value_counts().head(12).index
df_clean["property_type_grp"] = np.where(
    df_clean["property_type"].isin(top_props), df_clean["property_type"], "Other"
)

df_clean.to_csv("data/processed/airbnb_clean.csv.gz", index=False)

# 4. Modélisation
num_features = [
    "accommodates", "bedrooms", "beds", "bathrooms",
    "minimum_nights", "review_scores_rating", "number_of_reviews",
    "availability_30", "latitude", "longitude",
    "host_is_superhost_bin", "instant_bookable_bin", "scrape_month",
]
cat_features = ["city", "room_type", "property_type_grp"]

# Séparation par annonce, pas par ligne : une annonce revient chaque mois avec presque le même prix.
# Si ses lignes étaient réparties entre entraînement et test, le modèle « reconnaîtrait » l'annonce
# et le score serait trop optimiste. Ici, une annonce de test n'a jamais été vue à l'entraînement.
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
idx_train, idx_test = next(split.split(df_clean, groups=df_clean["id"]))
train, test = df_clean.iloc[idx_train], df_clean.iloc[idx_test]

# Dernière collecte de chaque ville = la situation « actuelle » (septembre 2026)
derniere = df_clean.groupby("city")["collecte"].transform("max") == df_clean["collecte"]
train_dernier = train[derniere.iloc[idx_train].values]
test_dernier = test[derniere.iloc[idx_test].values]

X_train, y_train = train[num_features + cat_features], train["price_clean"]
X_test, y_test = test[num_features + cat_features], test["price_clean"]


def preprocessor():
    return ColumnTransformer(transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_features),
    ])


def random_forest(n_lignes):
    # max_samples : chaque arbre apprend sur 50 000 lignes tirées au hasard. Avec 12 mois de données,
    # des arbres entraînés sur tout feraient un modèle de plusieurs centaines de Mo, trop lourd
    # pour GitHub et pour les 512 Mo de mémoire de Render. La forêt voit quand même toutes les données.
    return RandomForestRegressor(
        n_estimators=100, max_depth=16, min_samples_leaf=3,
        max_samples=min(50_000, n_lignes), random_state=42, n_jobs=-1,
    )


def scores(nom, y_vrai, preds):
    return {
        "Modèle": nom,
        "R2": round(float(r2_score(y_vrai, preds)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_vrai, preds))), 2),
        "MAE": round(float(mean_absolute_error(y_vrai, preds)), 2),
    }


reg_simple = LinearRegression()
med_acc = X_train["accommodates"].median()
reg_simple.fit(X_train[["accommodates"]].fillna(med_acc), y_train)
pred_simple = reg_simple.predict(X_test[["accommodates"]].fillna(med_acc))

pipe_lr = Pipeline([("prep", preprocessor()), ("model", LinearRegression())])
pipe_lr.fit(X_train, y_train)
pred_lr = pipe_lr.predict(X_test)

pipe_rf = Pipeline([("prep", preprocessor()), ("model", random_forest(len(X_train)))])
pipe_rf.fit(X_train, y_train)
pred_rf = pipe_rf.predict(X_test)

results = [
    scores("Régression linéaire simple (accommodates)", y_test, pred_simple),
    scores("Régression linéaire multiple", y_test, pred_lr),
    scores("Random Forest Regressor", y_test, pred_rf),
]
print("\n=== Performances sur le jeu de test (annonces jamais vues, 12 mois) ===")
print(pd.DataFrame(results).to_string(index=False))

# 5. Avant / après : qu'apportent les 12 mois de collectes ?
# « Avant » = l'ancien modèle, entraîné sur la seule collecte de septembre 2026.
# « Après » = le nouveau, entraîné sur les 12 collectes. Les deux sont évalués sur les mêmes
# annonces de test, qu'aucun des deux n'a vues : en septembre seulement, puis sur les 12 mois.
pipe_avant = Pipeline([("prep", preprocessor()), ("model", random_forest(len(train_dernier)))])
pipe_avant.fit(train_dernier[num_features + cat_features], train_dernier["price_clean"])

comparaison = []
for jeu, donnees in [("Septembre 2026", test_dernier), ("12 mois", test)]:
    X_jeu, y_jeu = donnees[num_features + cat_features], donnees["price_clean"]
    for nom, pipe in [("Avant : 1 collecte (septembre 2026)", pipe_avant),
                      ("Après : 12 collectes mensuelles", pipe_rf)]:
        ligne = scores(nom, y_jeu, pipe.predict(X_jeu))
        ligne["Test"] = jeu
        ligne["Lignes d'entraînement"] = int(len(train_dernier) if pipe is pipe_avant else len(train))
        comparaison.append(ligne)

print("\n=== Avant / après l'ajout des 12 mois (Random Forest, mêmes annonces de test) ===")
print(pd.DataFrame(comparaison)[["Test", "Modèle", "R2", "RMSE", "MAE", "Lignes d'entraînement"]].to_string(index=False))

# 6. Sauvegarde
# min_samples_leaf=3 + max_samples + compression : le modèle reste léger et tient sur GitHub
joblib.dump(pipe_rf, "models/airbnb_price_model.joblib", compress=3)
dates_by_city = {
    city: sorted(df_raw[df_raw["city"] == city]["collecte"].unique().tolist())
    for city in sorted(df_raw["city"].unique())
}
summary_city = df_clean.groupby("city")["price_clean"].agg(["count", "mean", "median", "std", "min", "max"]).round(2).to_dict("index")
# Prix médian par mois et par ville : la saisonnalité que le modèle peut maintenant apprendre
prix_par_mois = (
    df_clean.groupby(["city", "scrape_month"])["price_clean"].median().round(2)
    .unstack("scrape_month").to_dict("index")
)

meta = {
    "cities": sorted(df_clean["city"].unique().tolist()),
    "dates_by_city": dates_by_city,
    "room_types": sorted(df_clean["room_type"].dropna().unique().tolist()),
    "property_types": sorted(df_clean["property_type_grp"].dropna().unique().tolist()),
    "city_coords": df_clean.groupby("city")[["latitude", "longitude"]].median().round(5).to_dict("index"),
    "model_metrics": results,
    "comparaison_dates": comparaison,
    "prix_median_par_mois": {
        c: {str(k): v for k, v in mois.items() if pd.notna(v)} for c, mois in prix_par_mois.items()
    },
    "summary_city": summary_city,
}
with open("models/model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("[OK] Modèle et métadonnées enregistrés dans models/")
