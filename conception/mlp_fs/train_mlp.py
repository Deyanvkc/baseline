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
    neurones = 16 # nombre de neurones dans la couche cachée

    W1 = [] # liste de 16 listes de poids pour les 16 neurones de la couche cachée
    W2 = [] # liste de poids pour les 16 neurones de la couche cachée vers la sortie
    B1 = [0] * neurones # liste de biais pour les 16 neurones de la couche cachée
    B2 = 0  # biais pour la sortie

    for i in range(neurones):
        W2.append(random.uniform(-0.1, 0.1))

    for i in range(neurones):
        W1_i = []
        for j in range(len(X[0])):
            W1_i.append(random.uniform(-0.1, 0.1))
        W1.append(W1_i)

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
            A1 = []

            for j in range(neurones):
                A1.append(predict(x_i, W1[j], B1[j]))

            # Étape 1 : Faire la prédiction
            y_pred = predict(A1, W2, B2)

            # Calcul de la perte
            loss = compute_loss(y_true, y_pred)

            # Étape 2 : Mettre à jour les paramètres
            dz2 = y_pred - y_true
            B2 = B2 - learning_rate * dz2

            for j in range(neurones):
                dz1_j = W2[j] * dz2 * A1[j] * (1 - A1[j])
                B1[j] = B1[j] - learning_rate * dz1_j

                for k in range(len(x_i)):
                    W1[j][k] = W1[j][k] - learning_rate * (dz1_j * x_i[k])

            for j in range(neurones):
                W2[j] = W2[j] - learning_rate * (dz2 * A1[j])

        # Print
        print(f"Époque {epoch + 1}/{epochs} terminée. Perte sur la dernière image : {loss:.4f}")

    return W1, B1, W2, B2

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

def sauvegarde_model(parametres_modele, epochs, neurones):
    with open(f"models/mlp/model_mlp_{epochs}_{neurones}.json", "w") as fichier:
        json.dump(parametres_modele, fichier)

def chargement_model(epochs, neurones):
    with open(f"models/mlp/model_mlp_{epochs}_{neurones}.json", "r") as fichier:
        modele_charge = json.load(fichier)
        return modele_charge

# récupération des données d'entrainement
train_data_normal = os.listdir("../../data/chest_Xray/train/NORMAL/")
train_data_pneumonia = os.listdir("../../data/chest_Xray/train/PNEUMONIA/")

# on définit X contenant les images aplaties et Y contenant les étiquettes correspondantes (0 pour normal, 1 pour pneumonia)
X_train = [] # contient toutes tes images aplaties et normalisées
Y_train = [] # contient la vérité terrain (les étiquettes 0 ou 1)

conversion_img("../../data/chest_Xray/train/NORMAL/", train_data_normal, X_train)
conversion_img("../../data/chest_Xray/train/PNEUMONIA/", train_data_pneumonia, X_train)

neurones = 16
epochs = 50
learning_rate = 0.001

# on ajoute un chiffre binaire a chaque type d'image pour la liste finale Y
Y_normal = [0] * len(train_data_normal)
Y_pneumonia = [1] * len(train_data_pneumonia)
length_ttl = len(train_data_normal) + len(train_data_pneumonia)

for i in range(len(Y_normal)):
    Y_train.append(Y_normal[i])

for i in range(len(Y_pneumonia)):
    Y_train.append(Y_pneumonia[i])

result = train(X_train, Y_train, epochs, learning_rate) # Masquer si chargement modele
parametres_modele = { "W1": result[0], "B1": result[1], "W2": result[2], "B2": result[3] } # Masquer si chargement modele

sauvegarde_model(parametres_modele, epochs, neurones) # Masquer si chargement modele
# modele_charge = chargement_model(epochs, neurones) # Masquer si sauvegarde modele

test_data_normal = os.listdir("../../data/chest_Xray/test/NORMAL/")
test_data_pneumonia = os.listdir("../../data/chest_Xray/test/PNEUMONIA/")

X_test = [] # contient toutes tes images aplaties et normalisées
Y_test = [] # contient la vérité terrain (les étiquettes 0 ou 1)

Y_normal_test = [0] * len(test_data_normal)
Y_pneumonia_test = [1] * len(test_data_pneumonia)
length_ttl = len(test_data_normal) + len(test_data_pneumonia)

for i in range(len(Y_normal_test)):
    Y_test.append(Y_normal_test[i])

for i in range(len(Y_pneumonia_test)):
    Y_test.append(Y_pneumonia_test[i])

conversion_img("../../data/chest_Xray/test/NORMAL/", test_data_normal, X_test)
conversion_img("../../data/chest_Xray/test/PNEUMONIA/", test_data_pneumonia, X_test)

W1, B1, W2, B2 = result # Masquer si chargement modele
# W1, B1, W2, B2 = modele_charge["W1"], modele_charge["B1"], modele_charge["W2"], modele_charge["B2"] # Masquer si sauvegarde modele
bonnes_predictions = 0

# On teste chaque image de l'ensemble de test
for i in range(len(X_test)):
    image_a_tester = X_test[i]
    vraie_etiquette = Y_test[i]
    A1 = []

    # On fait la prédiction (result[0] = w, result[1] = b)

    for j in range(neurones):
        A1.append(predict(image_a_tester, W1[j], B1[j]))

    probabilite = predict(A1, W2, B2)

    # Si la probabilité est > 0.5, le modèle dit "Pneumonie" (1), sinon "Normal" (0)
    prediction_finale = 1 if probabilite > 0.5 else 0

    # On vérifie si le modèle a eu juste
    if prediction_finale == vraie_etiquette:
        bonnes_predictions += 1

print(f"Précision du modèle : {bonnes_predictions / len(X_test) * 100}%")