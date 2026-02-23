import os
import numpy as np
from PIL import Image
from tqdm import tqdm


def load_data(data_dir, img_size=(64, 64)):
    # Charge NORMAL (0) et PNEUMONIA (1) depuis data_dir
    # Retourne X (n_samples, n_pixels) et y (n_samples, 1)
    categories = {'NORMAL': 0, 'PNEUMONIA': 1}
    X = []
    y = []

    if not os.path.exists(data_dir):
        print(f"Attention : Le dossier {data_dir} n'existe pas.")
        return np.array([]), np.array([])

    for category, label in categories.items():
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            print(f"Attention : Le sous-dossier {path} n'existe pas.")
            continue

        files = os.listdir(path)
        for file in tqdm(files, desc=f"Chargement {category}"):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    img_path = os.path.join(path, file)
                    img = Image.open(img_path).convert('L')  # niveaux de gris
                    img = img.resize(img_size)
                    img_array = np.array(img).flatten()      # (img_size*img_size,)
                    img_array = img_array / 255.0             # normalisation [0, 1]
                    X.append(img_array)
                    y.append(label)
                except Exception as e:
                    print(f"Erreur lors du chargement de {file}: {e}")

    X = np.array(X)
    y = np.array(y).reshape(-1, 1)  # (m, 1)

    return X, y
