# Baseline - Modèle de Régression Logistique

Ce répertoire contient un modèle de régression logistique baseline pour des tâches de classification. Il fournit une implémentation simple et efficace pour servir de référence dans d'autres projets.

## Caractéristiques

- Modèle de régression logistique avec prétraitement intégré
- Normalisation automatique des features
- Évaluation complète avec métriques multiples
- Sauvegarde et chargement de modèles
- Configuration via fichier YAML
- Scripts d'exemple pour entraînement et prédiction

## Installation

```bash
# Cloner le répertoire
git clone https://github.com/Deyanvkc/baseline.git
cd baseline

# Installer les dépendances
pip install -r requirements.txt
```

## Utilisation

### Entraînement du modèle

```bash
cd examples
python train.py
```

### Faire des prédictions

```bash
cd examples
python predict.py
```

### Utilisation dans votre code

```python
from src.logistic_regression_baseline import LogisticRegressionBaseline
from src.data_utils import split_data

# Charger vos données
X, y = ...  # Vos données

# Séparer en train/test
X_train, X_test, y_train, y_test = split_data(X, y)

# Créer et entraîner le modèle
model = LogisticRegressionBaseline(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Évaluer
results = model.evaluate(X_test, y_test)
print(f"Accuracy: {results['accuracy']:.4f}")

# Sauvegarder
model.save('models/my_model.pkl')

# Charger
loaded_model = LogisticRegressionBaseline.load('models/my_model.pkl')
predictions = loaded_model.predict(X_test)
```

## Configuration

Le fichier `config.yaml` permet de configurer les paramètres du modèle:

```yaml
model:
  max_iter: 1000
  random_state: 42
  solver: 'lbfgs'
  C: 1.0
  penalty: 'l2'
  
training:
  test_size: 0.2
  random_state: 42
```

## Structure du projet

```
baseline/
├── src/
│   ├── __init__.py
│   ├── logistic_regression_baseline.py  # Modèle principal
│   └── data_utils.py                     # Utilitaires de données
├── examples/
│   ├── train.py                          # Script d'entraînement
│   └── predict.py                        # Script de prédiction
├── models/                               # Modèles sauvegardés
├── config.yaml                           # Configuration
├── requirements.txt                      # Dépendances
└── README.md
```

## Dépendances

- numpy >= 1.21.0
- scikit-learn >= 1.0.0
- pandas >= 1.3.0
- joblib >= 1.1.0

## Métriques d'évaluation

Le modèle fournit les métriques suivantes:
- Accuracy (précision globale)
- Precision (précision par classe)
- Recall (rappel)
- F1 Score
- ROC AUC (pour classification binaire)
- Confusion Matrix
- Classification Report détaillé

## License

MIT
