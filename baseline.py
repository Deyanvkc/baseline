import math, os, random, json
from PIL import Image # package PILLOW pour le traitement d'image

# fonction de division des pixels
def divisionPixel(pixels):
    for i in range(len(pixels)):
        pixels[i] = pixels[i] / 255
    return pixels

# Fonction d'activation sigmoid qui permet de définir une probabilité comprise entre 1 et 0
def sigmoid(z):
    sigmoid = 1 / (1 + math.exp(-z))
    return sigmoid

# Fonction de prédicition qui prend pour x une liste de valeur, pour w une liste de poids (les deux ont la mm length) et pour b un biais
# La somme de la liste x par w est le produit scalaire auquel on ajout le biais
def predict(x, w, b):
    sum = 0
    for i in range(len(x)):
            sum += x[i] * w[i]
    return sigmoid(sum + b)

# Fonction de perte logistique qui prend y_true (valeur réelle) et y_pred (valeur de la fonction predict)
# Elle pénalise le modèle s'il prédit 1 quand la valeur reelle est 0 et inversement
def compute_loss(y_true, y_pred):
    y_pred = min(0.9999, y_pred)
    y_pred = max(0.0001, y_pred)
    loss = - (y_true * math.log(y_pred) + (1 - y_true) * math.log(1 - y_pred))
    return loss

# Descente de gradient, entrainer  le modèle en ajustants poids et biais
def update_parameters(w, b, x, y_true, y_pred, learning_rate):
    erreur = y_pred - y_true
    db = erreur  # ajustement pour le biais est égal à l'erreur
    b = b - learning_rate * db
    for i in range(len(w)):
        w[i] = w[i] - learning_rate * (erreur * x[i])
    return w, b

# boucle d'entrainement
def train(X, Y, epochs, learning_rate):
    b = 0
    w = [0] * len(X[0])

    for epoch in range(epochs):
        index = []

        for i in range(len(X)):
            index.append(i)

        random.shuffle(index)

        X_train_shuffle = []
        Y_train_shuffle = []

        for i in range(len(index)):
            X_train_shuffle.append(X[index[i]])

        for i in range(len(index)):
            Y_train_shuffle.append(Y[index[i]])

        for i in range(len(X)):
            x_i = X_train_shuffle[i]  # Les caractéristiques de l'observation actuelle
            y_true = Y_train_shuffle[i]  # La vraie étiquette correspondante (0 ou 1)

            # Étape 1 : Faire la prédiction
            y_pred = predict(x_i, w, b)

            # Calcul de la perte
            loss = compute_loss(y_true, y_pred)

            # Étape 2 : Mettre à jour les paramètres
            w, b = update_parameters(w, b, x_i, y_true, y_pred, learning_rate)

        # Print
        print(f"Époque {epoch + 1}/{epochs} terminée. Perte sur la dernière image : {loss:.4f}")

    return w, b

# on aplatit les images
def conversion_img(path, data_list, target):
    for image in data_list:
        if image.startswith('.'):
            continue
        complete_path = path + image
        img = Image.open(complete_path).convert('L').resize((64, 64))  # reconvertit en noir et blanc et resize pour alléger
        pixels = list(img.get_flattened_data())
        pixels = divisionPixel(pixels)  # on divise les pixels par 255 pour les normaliser entre 0 et 1
        target.append(pixels)

# récupération des données d'entrainement
train_data_normal = os.listdir("data/chest_Xray/train/NORMAL/")
train_data_pneumonia = os.listdir("data/chest_Xray/train/PNEUMONIA/")

# on définit X contenant les images aplaties et Y contenant les étiquettes correspondantes (0 pour normal, 1 pour pneumonia)
X_train = [] # contient toutes tes images aplaties et normalisées
Y_train = [] # contient la vérité terrain (les étiquettes 0 ou 1)

conversion_img("data/chest_Xray/train/NORMAL/", train_data_normal, X_train)
conversion_img("data/chest_Xray/train/PNEUMONIA/", train_data_pneumonia, X_train)

epochs = 100
learning_rate = 0.001

# on ajoute un chiffre binaire a chaque type d'image pour la liste finale Y
Y_normal = [0] * len(train_data_normal)
Y_pneumonia = [1] * len(train_data_pneumonia)
length_ttl = len(train_data_normal) + len(train_data_pneumonia)

for i in range(len(Y_normal)):
    Y_train.append(Y_normal[i])

for i in range(len(Y_pneumonia)):
    Y_train.append(Y_pneumonia[i])

result = train(X_train, Y_train, epochs, learning_rate)
parametres_modele = { "W": result[0], "B": result[1] }
with open("models/baseline/model_baseline.json", "w") as fichier:
    json.dump(parametres_modele, fichier)

test_data_normal = os.listdir("data/chest_Xray/test/NORMAL/")
test_data_pneumonia = os.listdir("data/chest_Xray/test/PNEUMONIA/")

X_test = [] # contient toutes tes images aplaties et normalisées
Y_test = [] # contient la vérité terrain (les étiquettes 0 ou 1)

Y_normal_test = [0] * len(test_data_normal)
Y_pneumonia_test = [1] * len(test_data_pneumonia)
length_ttl = len(test_data_normal) + len(test_data_pneumonia)

for i in range(len(Y_normal_test)):
    Y_test.append(Y_normal_test[i])

for i in range(len(Y_pneumonia_test)):
    Y_test.append(Y_pneumonia_test[i])

conversion_img("data/chest_Xray/test/NORMAL/", test_data_normal, X_test)
conversion_img("data/chest_Xray/test/PNEUMONIA/", test_data_pneumonia, X_test)

bonnes_predictions = 0

# On teste chaque image de l'ensemble de test
for i in range(len(X_test)):
    image_a_tester = X_test[i]
    vraie_etiquette = Y_test[i]

    # On fait la prédiction (result[0] = w, result[1] = b)
    probabilite = predict(image_a_tester, result[0], result[1])

    # Si la probabilité est > 0.5, le modèle dit "Pneumonie" (1), sinon "Normal" (0)
    prediction_finale = 1 if probabilite > 0.5 else 0

    # On vérifie si le modèle a eu juste
    if prediction_finale == vraie_etiquette:
        bonnes_predictions += 1

print(f"Précision du modèle : {bonnes_predictions / len(X_test) * 100}%")