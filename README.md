# Baseline Régression Logistique - Détection de Pneumonie

Ce projet explore deux approches pour la détection de pneumonie à partir de radiographies thoraciques. Mon objectif est de comprendre en profondeur le fonctionnement de la régression logistique en l'implémentant moi-même, puis de la comparer à une implémentation industrielle standard.

## Organisation du Projet

*   **`data/chest_Xray/`** : Contient le dataset (organisé en dossiers `train`, `test`, `val`).
*   **`logistic_regression_scratch/`** :  Mon implémentation "maison" de la régression logistique à des fins pédagogiques.
    *   `src/model.py` : Le cœur de l'algorithme.
*   **`logistic_regression_sklearn/`** : Implémentation de référence utilisant `scikit-learn`.
    *   `src/train_sklearn.py` : Script d'entraînement et d'évaluation complet.

## Installation

1.  Activer l'environnement virtuel :
    ```bash
    .\venv\Scripts\Activate
    ```
2.  Installer les dépendances :
    ```bash
    pip install -r requirements.txt
    ```

## Comment l'utiliser

### 1. Mon implémentation (From Scratch)
Modèle de régression logistique implémenté à partir de zéro.
```bash
cd logistic_regression_scratch
..\venv\Scripts\python -m src.train
```

### 2. Baseline Scikit-Learn
Modèle de régression logistique implémenté avec scikit-learn.
```bash
cd logistic_regression_sklearn
..\venv\Scripts\python -m src.train_sklearn
```
