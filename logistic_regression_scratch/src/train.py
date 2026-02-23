import os
import numpy as np
from src.data_loader import load_data
from src.model import LogisticRegression


def main():
    # Chemins des données
    BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "chest_Xray")
    TRAIN_DIR = os.path.join(BASE_DIR, "train")
    TEST_DIR = os.path.join(BASE_DIR, "test")
    IMG_SIZE = (64, 64)

    # 1. Chargement
    print("Chargement du training set...")
    X_train_orig, y_train_orig = load_data(TRAIN_DIR, IMG_SIZE)
    print("Chargement du test set...")
    X_test_orig, y_test_orig = load_data(TEST_DIR, IMG_SIZE)

    if X_train_orig.shape[0] == 0 or X_test_orig.shape[0] == 0:
        print("Erreur: Données non trouvées ou vides.")
        return

    # 2. Transposition : (n_samples, n_features) -> (n_features, n_samples)
    X_train = X_train_orig.T
    y_train = y_train_orig.T
    X_test = X_test_orig.T
    y_test = y_test_orig.T

    print(f"Train shape  : {X_train.shape}  |  y_train : {y_train.shape}")
    print(f"Test  shape  : {X_test.shape}   |  y_test  : {y_test.shape}")

    # 3. Entraînement
    print("\nEntraînement de la Régression Logistique (from scratch)...")
    clf = LogisticRegression(learning_rate=0.01, num_iterations=2000, random_state=42)
    clf.fit(X_train, y_train)
    print("Entraînement terminé.")

    # 4. Évaluation
    Y_pred_train = clf.predict(X_train)
    Y_pred_test = clf.predict(X_test)

    # Accuracy = 1 - taux d'erreur
    train_acc = 100 - np.mean(np.abs(Y_pred_train - y_train)) * 100
    test_acc = 100 - np.mean(np.abs(Y_pred_test - y_test)) * 100

    print(f"\nPrécision Train : {train_acc:.2f}%")
    print(f"Précision Test  : {test_acc:.2f}%")

if __name__ == "__main__":
    main()