import os
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_data
from model import LogisticRegression

def main():
    # --- Configuration ---
    # Chemins vers les données (structure train/test)
    # On remonte d'un niveau (src) puis d'un autre (logistic_regression_scratch) pour arriver à la racine
    # puis on va dans data/chest_Xray
    BASE_DIR = os.path.join("..", "..", "data", "chest_Xray")
    TRAIN_DIR = os.path.join(BASE_DIR, "train")
    TEST_DIR = os.path.join(BASE_DIR, "test")
    IMG_SIZE = (64, 64)
    
    # 1. Chargement des données
    print("Chargement du training set...")
    X_train_orig, y_train_orig = load_data(TRAIN_DIR, IMG_SIZE)
    print("Chargement du test set...")
    X_test_orig, y_test_orig = load_data(TEST_DIR, IMG_SIZE)
    
    if X_train_orig.shape[0] == 0 or X_test_orig.shape[0] == 0:
        print("Erreur: Données non trouvées ou vides.")
        return

    # 2. Reshape des données pour le modèle "from scratch"
    # Notre modèle attend (n_features, n_samples)
    # X_orig est (n_samples, n_features) -> on transpose
    X_train = X_train_orig.T
    y_train = y_train_orig.T
    X_test = X_test_orig.T
    y_test = y_test_orig.T
    
    print(f"Original Train shape: {X_train_orig.shape}")
    print(f"Transposed Train shape (for model): {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    # 3. Initialisation et Entraînement
    print("\nInitialisation de la Régression Logistique (From Scratch)...")
    clf = LogisticRegression(learning_rate=0.01, num_iterations=2000, random_state=42)
    
    print("Démarrage de l'entraînement...")
    clf.fit(X_train, y_train)
    print("Entraînement terminé.")
    
    # 4. Évaluation
    print("\nÉvaluation du modèle...")
    Y_prediction_train = clf.predict(X_train)
    Y_prediction_test = clf.predict(X_test)
    
    # Calcul de la précision (Accuracy)
    # Accuracy = 100 - mean(abs(Y_prediction - Y)) * 100
    train_acc = 100 - np.mean(np.abs(Y_prediction_train - y_train)) * 100
    test_acc = 100 - np.mean(np.abs(Y_prediction_test - y_test)) * 100
    
    print(f"Précision Train : {train_acc:.2f}%")
    print(f"Précision Test  : {test_acc:.2f}%")
    
    # Optional: Plot costs
    # plt.plot(clf.costs)
    # plt.ylabel('Cost')
    # plt.xlabel('Iterations (per hundreds)')
    # plt.title("Learning rate =" + str(clf.learning_rate))
    # plt.show()

if __name__ == "__main__":
    main()
