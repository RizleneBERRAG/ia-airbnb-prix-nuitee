# IA – Prédire le prix d'une nuitée Airbnb

Projet de groupe du cours **IA / Machine Learning** (M2 IPSSI, MIA5 27.1, Sayf Bejaoui).

**Objectif :** mettre les données Airbnb dans un format exploitable, puis entraîner une IA qui propose le bon prix par nuit pour un nouveau logement. Le modèle est déployé sous forme d'API, avec une WebApp pour l'utiliser.

**Rendu :** samedi 19 décembre 2026 à 18 h. Le livrable comprend le lien de ce repo et un enregistrement de 15 à 20 min qui explique le code.

## Équipe

| Membre | Rôle |
|---|---|
| Rizlène BERRAG | à définir |
| Mathis PENAGOS | à définir |
| Khalil JABER | à définir |

Répartition des tâches (à faire / en cours / fait) : **lien Trello à ajouter**

## Liens

- WebApp en ligne : *à ajouter*
- Support de présentation : *à ajouter*
- Enregistrement : *à ajouter*

## Données

Annonces publiques **Inside Airbnb** (`listings.csv.gz`), licence CC BY 4.0 : <https://insideairbnb.com/get-the-data/>.

Les fichiers de données ne sont pas versionnés. Il faut les télécharger et les placer dans `data/raw/`.

## Organisation du repo

```
data/raw/          données brutes Inside Airbnb (non versionnées)
data/processed/    données nettoyées produites par les notebooks
notebooks/         exploration, nettoyage, modélisation (commentés)
models/            modèle entraîné exporté (joblib)
app/api/           API qui sert le modèle
app/web/           WebApp (front) qui appelle l'API
slides/            support de présentation
```

## Démarche

1. Collecte des données
2. Prétraitement : sélection des colonnes, doublons, valeurs manquantes, conversion des types
3. Analyse descriptive
4. Recodage des colonnes
5. Gestion des valeurs aberrantes
6. Séparation entraînement / test, puis modélisation (régression linéaire simple et multiple, puis modèles plus avancés)
7. Déploiement : API + WebApp

## Lancer le projet

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    |    macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```

*Les commandes pour lancer les notebooks, l'API et la WebApp seront ajoutées au fur et à mesure.*

## Problèmes rencontrés

*À compléter au fil du projet.*
