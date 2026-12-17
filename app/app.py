import json
import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="AirBnB Price Predictor", page_icon="🏠", layout="wide")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META_PATH = os.path.join(BASE_DIR, "models", "model_meta.json")
FIG_PATH = os.path.join(BASE_DIR, "figures", "eda_and_model_results.png")

# Adresse de l'API du modèle (app/api/main.py).
# En local : http://localhost:8000. En ligne : réglée dans les secrets Streamlit (API_URL).
def get_api_url():
    if os.environ.get("API_URL"):
        return os.environ["API_URL"].rstrip("/")
    try:
        return st.secrets["API_URL"].rstrip("/")
    except Exception:
        return "http://localhost:8000"

API_URL = get_api_url()

@st.cache_data(ttl=600, show_spinner=False)
def reveiller_api():
    # L'API gratuite sur Render s'endort après 15 min sans visite : un premier appel la réveille
    # pendant que l'utilisateur remplit le formulaire
    try:
        requests.get(API_URL, timeout=2)
    except requests.exceptions.RequestException:
        pass
    return True

@st.cache_resource
def load_meta():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

meta = load_meta()
reveiller_api()

st.title("🏠 Estimation du prix d'une nuitée AirBnB")
st.markdown(
    "Application de prédiction de prix basée sur les données **Inside Airbnb** "
    "(**Bordeaux**, **Lyon**, **Paris**, **Pays Basque**)."
)

tab_pred, tab_eda = st.tabs(["🔮 Prédire un prix", "📊 Analyse & Performance IA"])

with tab_pred:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Caractéristiques du logement")
        city = st.selectbox("Ville", meta["cities"])
        avail_dates = meta.get("dates_by_city", {}).get(city, [])
        if avail_dates:
            st.caption(f"Dates de collecte disponibles pour {city} : {', '.join(avail_dates)}")
        room_type = st.selectbox("Type de logement", meta["room_types"])
        property_type_grp = st.selectbox("Type de propriété", meta["property_types"])
        accommodates = st.slider("Capacité d'accueil (voyageurs)", 1, 16, 4)
        bedrooms = st.slider("Nombre de chambres", 0, 10, 2)
        beds = st.slider("Nombre de lits", 1, 16, 2)
        bathrooms = st.number_input("Nombre de salles de bain", min_value=0.5, max_value=10.0, value=1.0, step=0.5)

    with col2:
        st.subheader("Options, avis & saisonnalité")
        minimum_nights = st.number_input("Nuits minimum", min_value=1, max_value=365, value=2)
        review_scores_rating = st.slider("Note globale (/5)", 1.0, 5.0, 4.7, 0.05)
        number_of_reviews = st.number_input("Nombre d'avis", min_value=0, max_value=1000, value=25)
        availability_30 = st.slider("Disponibilités sur les 30 prochains jours", 0, 30, 15)
        scrape_month = st.selectbox("Mois de référence (saisonnalité)", list(range(1, 13)), index=8)
        host_is_superhost = st.checkbox("Hôte Superhost", value=True)
        instant_bookable = st.checkbox("Réservation instantanée", value=True)

        coords = meta["city_coords"].get(city, {"latitude": 48.86, "longitude": 2.35})
        latitude = st.number_input("Latitude", value=float(coords["latitude"]), format="%.5f")
        longitude = st.number_input("Longitude", value=float(coords["longitude"]), format="%.5f")

    if st.button("Estimer le prix de la nuitée", type="primary", use_container_width=True):
        logement = {
            "city": city,
            "room_type": room_type,
            "property_type_grp": property_type_grp,
            "accommodates": accommodates,
            "bedrooms": bedrooms,
            "beds": beds,
            "bathrooms": bathrooms,
            "minimum_nights": minimum_nights,
            "review_scores_rating": review_scores_rating,
            "number_of_reviews": number_of_reviews,
            "availability_30": availability_30,
            "latitude": latitude,
            "longitude": longitude,
            "host_is_superhost": host_is_superhost,
            "instant_bookable": instant_bookable,
            "scrape_month": scrape_month,
        }
        # La prédiction est faite par l'API, l'app ne charge pas le modèle elle-même
        try:
            with st.spinner("Estimation en cours (si l'API dormait, elle peut mettre jusqu'à une minute à répondre)..."):
                reponse = requests.post(f"{API_URL}/predict", json=logement, timeout=90)
            reponse.raise_for_status()
            resultat = reponse.json()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            st.error(
                f"Impossible de joindre l'API ({API_URL}). "
                "Lance-la depuis la racine du projet : `uvicorn app.api.main:app`"
            )
        except requests.exceptions.HTTPError:
            st.error(f"L'API a refusé la demande : {reponse.json().get('detail')}")
        else:
            st.success(f"### 💰 Prix conseillé : **{resultat['prix']:.2f} € / nuit**")
            st.info(
                f"Fourchette indicative (+/- 15 %) : "
                f"**{resultat['fourchette_basse']:.0f} € — {resultat['fourchette_haute']:.0f} €**"
            )

with tab_eda:
    st.subheader("Comparaison des modèles sur le jeu de test (20 %)")
    st.dataframe(pd.DataFrame(meta["model_metrics"]), use_container_width=True, hide_index=True)

    st.subheader("Statistiques descriptives par ville (après nettoyage IQR)")
    stats_df = pd.DataFrame.from_dict(meta["summary_city"], orient="index").reset_index().rename(columns={"index": "Ville"})
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    if os.path.exists(FIG_PATH):
        st.image(FIG_PATH, caption="Distributions des prix, comparaison par type de logement et prédictions Random Forest", use_container_width=True)
