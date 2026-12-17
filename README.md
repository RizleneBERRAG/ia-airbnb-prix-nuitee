# Projet IA AirBnB — Prédiction du prix d'une nuitée

Ce dépôt contient l'ensemble des livrables pour le projet **IA AirBnB** (prédiction du prix d'une nuitée sur **Bordeaux**, **Lyon**, **Paris** et **Pays Basque**).

## Structure du dépôt GitHub
```text
airbnb-price-predictor/
├── README.md
├── requirements.txt
├── app/
│   └── app.py                          # Application front-end Streamlit
├── figures/
│   └── eda_and_model_results.png       # Visualisations EDA & comparaison réel/prédit
├── models/
│   ├── airbnb_price_model.joblib       # Modèle entraîné (Random Forest Regressor)
│   └── model_meta.json                 # Métadonnées, métriques, dates et coordonnées médianes
├── notebooks/
│   └── projet_airbnb_pipeline.ipynb    # Pipeline complet (collecte, nettoyage, EDA, ML)
└── scripts/
    └── download_insideairbnb.py        # Script d'aide au téléchargement multi-villes / multi-dates
```

## Installation & Lancement de l'application
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Résultats obtenus sur les 4 jeux de données (Bordeaux, Lyon, Paris, Pays Basque)
- **Données brutes :** `110 198` annonces (`90` colonnes + métadonnées)
- **Données nettoyées (hors prix manquants et outliers IQR) :** `60 723` annonces
  - Bordeaux : `7 280` annonces (prix moyen `123.06`, médiane `102.82`)
  - Lyon : `4 790` annonces (prix moyen `119.01`, médiane `106.50`)
  - Paris : `40 930` annonces (prix moyen `184.42`, médiane `144.89`)
  - Pays Basque : `7 723` annonces (prix moyen `166.29`, médiane `131.75`)

### Comparaison des modèles (jeu de test 20 %)
| Modèle | R² | RMSE | MAE |
|---|---:|---:|---:|
| Régression linéaire simple (`accommodates`) | `0.3887` | `86.26` | `60.20` |
| Régression linéaire multiple (16 features) | `0.4832` | `79.31` | `54.82` |
| **Random Forest Regressor** | **`0.6409`** | **`66.13`** | **`43.67`** |
