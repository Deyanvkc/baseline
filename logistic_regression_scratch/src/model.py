import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate=0.01, num_iterations=1000, random_state=None):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.random_state = random_state
        self.w = None  # poids (n_features, 1)
        self.b = None  # biais (scalaire)
        self.costs = []

    def _sigmoid(self, z):
        # Activation sigmoïde
        return 1 / (1 + np.exp(-z))

    def _initialize(self, n_features):
        # Init des paramètres à zéro
        if self.random_state is not None:
            np.random.seed(self.random_state)
        self.w = np.zeros((n_features, 1))
        self.b = 0.0

    def _propagate(self, X, Y):
        # Propagation avant + calcul du gradient
        m = X.shape[1]
        A = self._sigmoid(np.dot(self.w.T, X) + self.b)  # (1, m)

        # Cross-entropy loss
        cost = -(1 / m) * np.sum(Y * np.log(A + 1e-8) + (1 - Y) * np.log(1 - A + 1e-8))

        # Rétropropagation
        dw = (1 / m) * np.dot(X, (A - Y).T)
        db = (1 / m) * np.sum(A - Y)

        return dw, db, float(cost)

    def fit(self, X, Y):
        # Entraîne le modèle sur X (n_features, m) et Y (1, m)
        n_features = X.shape[0]
        self._initialize(n_features)

        for i in range(self.num_iterations):
            dw, db, cost = self._propagate(X, Y)

            # Mise à jour des paramètres
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            # Sauvegarde du coût toutes les 100 itérations
            if i % 100 == 0:
                self.costs.append(cost)
                print(f"  Coût itération {i:5d} : {cost:.6f}")

        return self

    def predict(self, X):
        # Prédit les labels (0/1) pour X (n_features, m)
        A = self._sigmoid(np.dot(self.w.T, X) + self.b)  # (1, m)
        return (A >= 0.5).astype(int)