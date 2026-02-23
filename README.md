# Baseline Régression Logistique — Détection de Pneumonie

Deux implémentations comparées de la régression logistique pour la détection de pneumonie (radiographies thoraciques).

## Structure du Projet

```
baseline/
├── data/chest_Xray/          # Dataset (dossiers train/, test/, val/)
├── logistic_regression_scratch/
│   └── src/
│       ├── model.py          # Classe LogisticRegression (from scratch)
│       ├── data_loader.py    # Chargement et normalisation des images
│       └── train.py          # Script d'entraînement et d'évaluation
├── logistic_regression_sklearn/
│   └── src/
│       ├── data_loader.py    # Chargement des images (idem)
│       └── train_sklearn.py  # Script d'entraînement sklearn + métriques
├── requirements.txt
└── venv/
```

## Installation

1. Activer l'environnement virtuel :
    ```bash
    .\venv\Scripts\Activate
    ```
2. Installer les dépendances :
    ```bash
    pip install -r requirements.txt
    ```

> **Prérequis** : Placer le dataset Chest X-Ray dans `data/chest_Xray/`
> avec les sous-dossiers `train/`, `test/` contenant chacun `NORMAL/` et `PNEUMONIA/`.

## Lancer les Modèles

### 1. Implémentation From Scratch

Régression logistique implémentée à la main (numpy uniquement).

```bash
cd logistic_regression_scratch
..\venv\Scripts\python -m src.train
```

### 2. Baseline Scikit-Learn

Régression logistique scikit-learn avec rapport de classification complet.

```bash
cd logistic_regression_sklearn
..\venv\Scripts\python -m src.train_sklearn
```
