import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from src.data_loader import load_data, split_data

def main():
    # --- Configuration ---
    # Chemins vers les données (structure train/test)
    BASE_DIR = os.path.join("..", "data", "chest_Xray")
    TRAIN_DIR = os.path.join(BASE_DIR, "train")
    TEST_DIR = os.path.join(BASE_DIR, "test")
    IMG_SIZE = (64, 64) # Taille réduite pour la rapidité
    
    # 1. Chargement des données
    try:
        print("Chargement du training set...")
        X_train, y_train = load_data(TRAIN_DIR, IMG_SIZE)
        print("Chargement du test set...")
        X_test, y_test = load_data(TEST_DIR, IMG_SIZE)
    except FileNotFoundError:
        print(f"Erreur: Dossier {BASE_DIR} introuvable.")
        return

    if X_train.shape[0] == 0:
        print(f"Aucune donnée trouvée dans {TRAIN_DIR}.")
        return

    # Aplatir y pour sklearn (attend un vecteur 1D)
    y_train = y_train.ravel()
    y_test = y_test.ravel()

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # 3. Initialisation et Entraînement
    print("Initialisation de la Régression Logistique (Sklearn)...")
    # solver='lbfgs' est standard, max_iter augmenté pour la convergence
    model = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')
    
    print("Démarrage de l'entraînement...")
    model.fit(X_train, y_train) # C'est ici que la magie opère
    print("Entraînement terminé.")
    
    # 4. Évaluation
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    train_acc = accuracy_score(y_train, y_pred_train) * 100
    test_acc = accuracy_score(y_test, y_pred_test) * 100
    
    print(f"\nRésultats :")
    print(f"Précision Train : {train_acc:.2f}%")
    print(f"Précision Test  : {test_acc:.2f}%")
    
    print("\nRapport de Classification (Test) :")
    print(classification_report(y_test, y_pred_test, target_names=['NORMAL', 'PNEUMONIA']))
    
    print("\nMatrice de Confusion (Test) :")
    print(confusion_matrix(y_test, y_pred_test))

if __name__ == "__main__":
    main()
