import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def load_data(data_dir, img_size=(64, 64)):
    """
    Charge les dossiers 'NORMAL' et 'PNEUMONIA' depuis le dossier data_dir.
    
    Args:
    data_dir (str): Chemin vers le dossier contenant les sous-dossiers NORMAL/PNEUMONIA.
    img_size (tuple): Taille cible des images (width, height).
    
    Returns:
    X (numpy.ndarray): Matrice des features (n_samples, n_pixels).
    y (numpy.ndarray): Vecteur des labels (n_samples, 1). 0 pour NORMAL, 1 pour PNEUMONIA.
    """
    categories = {'NORMAL': 0, 'PNEUMONIA': 1}
    X = []
    y = []
    
    # Vérification sommaire
    if not os.path.exists(data_dir):
        print(f"Attention : Le dossier {data_dir} n'existe pas.")
        return np.array([]), np.array([])
    
    for category, label in categories.items():
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            print(f"Attention : Le sous-dossier {path} n'existe pas.")
            continue
            
        files = os.listdir(path)
        # On utilise tqdm pour voir la progression
        for file in tqdm(files, desc=f"Chargement {category}"):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    img_path = os.path.join(path, file)
                    
                    # 1. Ouvrir et convertir en niveaux de gris (L)
                    img = Image.open(img_path).convert('L')
                    
                    # 2. Redimensionner
                    img = img.resize(img_size)
                    
                    # 3. Transformer en array numpy et aplatir
                    # Image (64, 64) -> (4096,)
                    img_array = np.array(img).flatten()
                    
                    # 4. Normaliser les pixels (valeurs entre 0 et 1)
                    img_array = img_array / 255.0
                    
                    X.append(img_array)
                    y.append(label)
                except Exception as e:
                    print(f"Erreur lors du chargement de {file}: {e}")
    
    X = np.array(X)
    y = np.array(y).reshape(-1, 1) # Force la forme (m, 1)
    
    return X, y
