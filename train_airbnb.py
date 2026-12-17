import json
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# 1. Chargement des fichiers (Bordeaux, Lyon, Paris, Pays Basque)
FILES = {
    "Bordeaux": "data/listings.csv",
    "Lyon": "data/listings-2.csv",
    "Paris": "data/listings-3.csv",
    "Pays Basque": "data/listings-4.csv",
}

dfs = []
for city, path in FILES.items():
    fallback = os.path.basename(path)
    chosen = path if os.path.exists(path) else (fallback if os.path.exists(fallback) else None)
    if chosen:
        tmp = pd.read_csv(chosen, low_memory=False)
        tmp["city"] = city
        tmp["source_file"] = chosen
        dfs.append(tmp)
        print(f"[OK] {city}: {tmp.shape[0]:,} lignes x {tmp.shape[1]} colonnes")
    else:
        print(f"[WARN] Fichier introuvable pour {city}: {path}")

if not dfs:
    raise FileNotFoundError("Place tes fichiers listings*.csv dans le dossier data/ ou à la racine.")

df_raw = pd.concat(dfs, ignore_index=True)
print(f"Total brut : {df_raw.shape[0]:,} lignes x {df_raw.shape[1]} colonnes")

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

df["last_scraped_dt"] = pd.to_datetime(df["last_scraped"], errors="coerce")
df["scrape_month"] = df["last_scraped_dt"].dt.month.fillna(9).astype(int)

if "bathrooms_text" in df.columns:
    bath_ext = (
        df["bathrooms_text"]
        .astype(str)
        .str.extract(r"(\d+\.?\d*)")[0]
        .pipe(pd.to_numeric, errors="coerce")
    )
    df["bathrooms"] = df["bathrooms"].fillna(bath_ext)

df = df.drop_duplicates(subset=["id", "last_scraped", "city"])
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
print(f"Dataset nettoyé : {df_clean.shape[0]:,} lignes")

top_props = df_clean["property_type"].value_counts().head(12).index
df_clean["property_type_grp"] = np.where(
    df_clean["property_type"].isin(top_props), df_clean["property_type"], "Other"
)

df_clean.to_csv("data/processed/airbnb_clean.csv", index=False)

# 4. Modélisation
num_features = [
    "accommodates", "bedrooms", "beds", "bathrooms",
    "minimum_nights", "review_scores_rating", "number_of_reviews",
    "availability_30", "latitude", "longitude",
    "host_is_superhost_bin", "instant_bookable_bin", "scrape_month",
]
cat_features = ["city", "room_type", "property_type_grp"]

X = df_clean[num_features + cat_features]
y = df_clean["price_clean"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_features),
])

reg_simple = LinearRegression()
med_acc = X_train["accommodates"].median()
reg_simple.fit(X_train[["accommodates"]].fillna(med_acc), y_train)
pred_simple = reg_simple.predict(X_test[["accommodates"]].fillna(med_acc))

pipe_lr = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
pipe_lr.fit(X_train, y_train)
pred_lr = pipe_lr.predict(X_test)

pipe_rf = Pipeline([("prep", preprocessor), ("model", RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=3, random_state=42, n_jobs=-1))])
pipe_rf.fit(X_train, y_train)
pred_rf = pipe_rf.predict(X_test)

results = []
for name, preds in [
    ("Régression linéaire simple (accommodates)", pred_simple),
    ("Régression linéaire multiple", pred_lr),
    ("Random Forest Regressor", pred_rf),
]:
    results.append({
        "Modèle": name,
        "R2": round(float(r2_score(y_test, preds)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        "MAE": round(float(mean_absolute_error(y_test, preds)), 2),
    })

print("\n=== Performances sur le jeu de test ===")
print(pd.DataFrame(results).to_string(index=False))

# 5. Sauvegarde
# min_samples_leaf=3 + compression : le modèle passe de 169 Mo à environ 20 Mo et tient sur GitHub
joblib.dump(pipe_rf, "models/airbnb_price_model.joblib", compress=3)
dates_by_city = {
    city: sorted(df_raw[df_raw["city"] == city]["last_scraped"].dropna().unique().tolist())
    for city in sorted(FILES.keys())
    if city in df_raw["city"].unique()
}
summary_city = df_clean.groupby("city")["price_clean"].agg(["count", "mean", "median", "std", "min", "max"]).round(2).to_dict("index")

meta = {
    "cities": sorted(df_clean["city"].unique().tolist()),
    "dates_by_city": dates_by_city,
    "room_types": sorted(df_clean["room_type"].dropna().unique().tolist()),
    "property_types": sorted(df_clean["property_type_grp"].dropna().unique().tolist()),
    "city_coords": df_clean.groupby("city")[["latitude", "longitude"]].median().round(5).to_dict("index"),
    "model_metrics": results,
    "summary_city": summary_city,
}
with open("models/model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("[OK] Modèle et métadonnées enregistrés dans models/")
