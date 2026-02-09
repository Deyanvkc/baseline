import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def load_data(data_dir, img_size=(64, 64)):
    """
    Charge les images depuis NORMAL et PNEUMONIA.
    Retourne X (features) et y (labels).
    """
    categories = {'NORMAL': 0, 'PNEUMONIA': 1}
    X = []
    y = []
    
    # Parcourir chaque catégorie (0 et 1)
    for category, label in categories.items():
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            continue
            
        files = os.listdir(path)
        # tqdm affiche une barre de progression
        for file in tqdm(files, desc=f"Chargement {category}"):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    img_path = os.path.join(path, file)
                    
                    # 1. Ouvrir et convertir en niveaux de gris (L)
                    img = Image.open(img_path).convert('L')
                    
                    # 2. Redimensionner (ex: 64x64)
                    img = img.resize(img_size)
                    
                    # 3. Transformer en tableau numpy et aplatir (1D)
                    img_array = np.array(img).flatten()
                    
                    # 4. Normaliser les pixels (0-255 -> 0-1)
                    img_array = img_array / 255.0
                    
                    X.append(img_array)
                    y.append(label)
                except Exception as e:
                    print(f"Erreur sur {file}: {e}")

    X = np.array(X)
    y = np.array(y).reshape(-1, 1) # Format colonne
    
    return X, y

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Sépare les données en train et test sets (non utilisé si dossiers séparés).
    """
    np.random.seed(random_state)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices) # Mélange les indices
    
    split_idx = int(X.shape[0] * (1 - test_size))
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    return X_train, X_test, y_train, y_test
