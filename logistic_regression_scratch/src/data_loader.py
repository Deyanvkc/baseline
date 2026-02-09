import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def load_data(data_dir, img_size=(64, 64)):
    """
    Load images from NORMAL and PNEUMONIA folders.
    
    Args:
        data_dir (str): Path to data directory (containing NORMAL and PNEUMONIA subdirs).
        img_size (tuple): Target size for resizing (width, height).
        
    Returns:
        X (numpy.ndarray): Feature matrix (m_samples, n_features).
        y (numpy.ndarray): Labels vector (m_samples, 1). 0 for NORMAL, 1 for PNEUMONIA.
    """
    categories = {'NORMAL': 0, 'PNEUMONIA': 1}
    X = []
    y = []
    
    print(f"Loading data from {data_dir}...")
    
    for category, label in categories.items():
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            print(f"Warning: Directory {path} not found.")
            continue
            
        files = os.listdir(path)
        for file in tqdm(files, desc=f"Loading {category}"):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    img_path = os.path.join(path, file)
                    # Open, convert to grayscale, resize
                    img = Image.open(img_path).convert('L')
                    img = img.resize(img_size)
                    
                    # Convert to numpy array and flatten
                    img_array = np.array(img).flatten()
                    
                    # Normalize (0-1)
                    img_array = img_array / 255.0
                    
                    X.append(img_array)
                    y.append(label)
                except Exception as e:
                    print(f"Error loading {file}: {e}")

    X = np.array(X)
    y = np.array(y).reshape(-1, 1)
    
    print(f"Data loaded. X shape: {X.shape}, y shape: {y.shape}")
    return X, y

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    """
    np.random.seed(random_state)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    
    split_idx = int(X.shape[0] * (1 - test_size))
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    return X_train, X_test, y_train, y_test
