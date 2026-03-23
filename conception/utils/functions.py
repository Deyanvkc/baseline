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

# --------- Baseline -------------
def sauvegarde_baseline_model(parametres_modele, epochs):
    with open(f"models/baseline/model_baseline_{epochs}.json", "w") as fichier:
        json.dump(parametres_modele, fichier)

def chargement_baseline_model(epochs):
    with open(f"models/baseline/model_baseline_{epochs}.json", "r") as fichier:
        modele_charge = json.load(fichier)
        return modele_charge

# --------- MLP -------------
def sauvegarde_mlp_model(parametres_modele, epochs, neurones):
    with open(f"models/mlp/model_mlp_{epochs}_{neurones}.json", "w") as fichier:
        json.dump(parametres_modele, fichier)

def chargement_mlp_model(epochs, neurones):
    with open(f"models/mlp/model_mlp_{epochs}_{neurones}.json", "r") as fichier:
        modele_charge = json.load(fichier)
        return modele_charge