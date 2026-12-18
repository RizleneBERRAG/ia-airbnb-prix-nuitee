import json
import math
import os
import folium
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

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
def load_meta(date_fichier):
    # date_fichier fait partie de la clé du cache : quand model_meta.json change (nouveau modèle poussé),
    # le cache est recalculé. Sans ça, Streamlit Cloud gardait l'ancien fichier en mémoire après un push.
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data(ttl=3600, show_spinner="Chargement de la carte...")
def _zones_api(city):
    # Une erreur n'est pas mise en cache : on réessaie au prochain affichage
    r = requests.get(f"{API_URL}/zones", params={"city": city}, timeout=90)
    r.raise_for_status()
    return r.json()

def charger_zones(city):
    """Quartiers colorés de la ville, fournis par l'API (route /zones). None si indisponible."""
    try:
        return _zones_api(city)
    except requests.exceptions.RequestException:
        return None

meta = load_meta(os.path.getmtime(META_PATH))
reveiller_api()

NOMS_MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
             "août", "septembre", "octobre", "novembre", "décembre"]

LEGENDE = {
    "vert": ("#2e9d4f", "Favorable"),
    "orange": ("#f0a030", "À surveiller"),
    "rouge": ("#d64541", "Critique"),
    "gris": ("#b0b0b0", "Pas assez de données"),
}

def cadrage(geo, latitude, longitude):
    """Centre et zoom qui montrent toute la ville (calculés depuis les contours des quartiers)."""
    if not geo:
        return [latitude, longitude], 12
    points = []
    def parcourir(c):
        if isinstance(c[0], (int, float)):
            points.append(c)
        else:
            for sous in c:
                parcourir(sous)
    for feat in geo["features"]:
        parcourir(feat["geometry"]["coordinates"])
    lons, lats = [p[0] for p in points], [p[1] for p in points]
    centre_lat = (min(lats) + max(lats)) / 2
    # Zoom le plus fort pour lequel la ville tient dans une carte d'environ 650 x 450 pixels
    largeur = max(max(lons) - min(lons), 1e-3)
    hauteur = max(max(lats) - min(lats), 1e-3) / math.cos(math.radians(centre_lat))
    zoom = int(min(math.log2(650 * 360 / (256 * largeur)), math.log2(450 * 360 / (256 * hauteur))))
    return [centre_lat, (min(lons) + max(lons)) / 2], max(5, min(zoom, 15))

def carte_zones(city, latitude, longitude):
    """Carte des quartiers colorés, avec un repère sur le logement. Renvoie le dernier clic."""
    geo = charger_zones(city)
    centre, zoom = cadrage(geo, latitude, longitude)
    carte = folium.Map(location=centre, zoom_start=zoom, tiles="OpenStreetMap")
    if geo:
        for feat in geo["features"]:
            p = feat["properties"]
            # Le survol a besoin des mêmes champs partout, y compris pour les quartiers gris
            p["libelle"] = LEGENDE[p["couleur"]][1]
            p["prix_txt"] = f"{p['prix_median']:.0f} €" if "prix_median" in p else "-"
        couche = folium.GeoJson(
            geo,
            style_function=lambda f: {
                "fillColor": f["properties"]["couleur_hex"],
                "color": "#555555",
                "weight": 1,
                "fillOpacity": 0.45,
            },
            highlight_function=lambda f: {"weight": 3, "fillOpacity": 0.65},
            tooltip=folium.GeoJsonTooltip(
                fields=["quartier", "libelle", "nb_annonces", "prix_txt", "explication"],
                aliases=["Quartier", "Zone", "Annonces", "Prix médian", ""],
                sticky=True,
                style="max-width: 260px; white-space: normal;",
            ),
        )
        couche.add_to(carte)
    folium.Marker([latitude, longitude], tooltip="Votre logement",
                  icon=folium.Icon(color="blue", icon="home")).add_to(carte)
    # On ne récupère que le clic : survoler la carte ne relance pas l'app
    # center et zoom sont passés aussi ici : sinon la carte garde le cadrage de la ville précédente
    sortie = st_folium(carte, center=centre, zoom=zoom, height=450, use_container_width=True,
                       returned_objects=["last_clicked"], key="carte")
    return geo is not None, (sortie or {}).get("last_clicked")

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
        # Seulement les mois que le modèle a appris : les collectes de décembre à février n'ont pas de prix
        mois_appris = sorted(int(m) for m in meta.get("prix_median_par_mois", {}).get(city, {}) if m) or [9]
        scrape_month = st.selectbox(
            "Mois du séjour (saisonnalité)", mois_appris,
            index=mois_appris.index(9) if 9 in mois_appris else 0,
            format_func=lambda m: NOMS_MOIS[m - 1],
            help="Mois appris à partir des collectes mensuelles d'Inside Airbnb. "
                 "Décembre, janvier et février ne sont pas proposés : ces collectes ne contiennent pas de prix.",
        )
        host_is_superhost = st.checkbox("Hôte Superhost", value=True)
        instant_bookable = st.checkbox("Réservation instantanée", value=True)

        # Position du logement : centre de la ville par défaut, puis le dernier clic sur la carte.
        # Un champ ne peut pas être modifié après son affichage : le clic est donc mis de côté
        # ("clic_en_attente") et appliqué ici, au tour suivant, avant d'afficher les champs.
        if st.session_state.get("ville_carte") != city:
            coords = meta["city_coords"].get(city, {"latitude": 48.86, "longitude": 2.35})
            st.session_state["latitude"] = float(coords["latitude"])
            st.session_state["longitude"] = float(coords["longitude"])
            st.session_state["ville_carte"] = city
        if "clic_en_attente" in st.session_state:
            st.session_state["latitude"], st.session_state["longitude"] = st.session_state.pop("clic_en_attente")
        latitude = st.number_input("Latitude", format="%.5f", key="latitude")
        longitude = st.number_input("Longitude", format="%.5f", key="longitude")

    st.subheader("📍 Où se trouve le logement ?")
    st.caption(
        "Cliquez sur la carte pour placer le logement : la latitude et la longitude se remplissent toutes seules. "
        "La couleur d'un quartier résume son intérêt pour un propriétaire (demande, prix médian et concurrence, "
        "comparés aux autres quartiers de la même ville). Survolez un quartier pour le détail."
    )
    st.markdown(" &nbsp; ".join(
        f"<span style='color:{hexa}'>■</span> {texte}" for hexa, texte in LEGENDE.values()
    ), unsafe_allow_html=True)
    zones_ok, clic = carte_zones(city, latitude, longitude)
    if not zones_ok:
        st.warning("Les zones colorées ne sont pas disponibles (API injoignable ou carte absente).")
    if clic:
        point = (round(clic["lat"], 5), round(clic["lng"], 5))
        if point != st.session_state.get("dernier_clic"):
            st.session_state["dernier_clic"] = point
            st.session_state["clic_en_attente"] = point
            st.rerun()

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
    st.subheader("Comparaison des modèles sur le jeu de test (20 % des annonces, jamais vues à l'entraînement)")
    st.dataframe(pd.DataFrame(meta["model_metrics"]), use_container_width=True, hide_index=True)

    if meta.get("comparaison_dates"):
        st.subheader("Avant / après l'ajout des 12 collectes mensuelles")
        st.caption(
            "Random Forest entraînée sur la seule collecte de septembre 2026 (avant) ou sur les 12 collectes "
            "(après), évaluée sur les mêmes annonces de test, jamais vues à l'entraînement."
        )
        st.dataframe(
            pd.DataFrame(meta["comparaison_dates"])[["Test", "Modèle", "R2", "RMSE", "MAE", "Lignes d'entraînement"]],
            use_container_width=True, hide_index=True,
        )

    st.subheader("Statistiques descriptives par ville (après nettoyage IQR)")
    stats_df = pd.DataFrame.from_dict(meta["summary_city"], orient="index").reset_index().rename(columns={"index": "Ville"})
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    if os.path.exists(FIG_PATH):
        st.image(FIG_PATH, caption="Distributions des prix, comparaison par type de logement et prédictions Random Forest", use_container_width=True)
