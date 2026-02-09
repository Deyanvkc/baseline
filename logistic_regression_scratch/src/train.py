import os
import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_data, split_data
from src.model import LogisticRegression

def main():
    # Configuration
    # Assuming running from baseline/logistic_regression_scratch
    BASE_DIR = os.path.join("..", "data", "chest_Xray")
    TRAIN_DIR = os.path.join(BASE_DIR, "train")
    TEST_DIR = os.path.join(BASE_DIR, "test")
    IMG_SIZE = (64, 64)
    LEARNING_RATE = 0.005
    NUM_ITERATIONS = 2000
    
    # 1. Load Data
    print("Loading training data...")
    X_train, y_train = load_data(TRAIN_DIR, IMG_SIZE)
    print("Loading test data...")
    X_test, y_test = load_data(TEST_DIR, IMG_SIZE)
    
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        print("Error: No data found. Please check data/chest_Xray structure.")
        return

    # 2. Reshape/Preprocessing
    # data_loader returns (m, n_features), which is correct for our model
    print(f"Training set: {X_train.shape, y_train.shape}")
    print(f"Test set: {X_test.shape, y_test.shape}")
    
    # 3. Model Initialization and Training
    model = LogisticRegression(learning_rate=LEARNING_RATE, num_iterations=NUM_ITERATIONS)
    print("Starting training...")
    model.fit(X_train, y_train)
    print("Training finished.")
    
    # 4. Evaluation
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    train_acc = np.mean(y_pred_train == y_train) * 100
    test_acc = np.mean(y_pred_test == y_test) * 100
    
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Test Accuracy: {test_acc:.2f}%")
    
    # 5. Visualization (Cost)
    plt.plot(model.costs)
    plt.ylabel('Cost')
    plt.xlabel('Iterations (per hundreds)')
    plt.title(f"Learning rate = {LEARNING_RATE}")
    plt.savefig("cost_curve.png")
    print("Cost curve saved to cost_curve.png")

if __name__ == "__main__":
    main()
