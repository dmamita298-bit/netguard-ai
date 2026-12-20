import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report

train = pd.read_csv("data/UNSW_NB15_training-set.csv")
test = pd.read_csv("data/UNSW_NB15_testing-set.csv")
colonnes = joblib.load("colonnes.joblib")
modele = joblib.load("modele_RandomForest.joblib")

n_train = len(train)
brut = pd.concat([train, test]).drop(columns=["id", "label", "attack_cat"])
X_all = pd.get_dummies(brut, columns=["proto", "service", "state"]).astype(float)
X_test = X_all.iloc[n_train:][colonnes]
y_test = test["label"].values
pred = modele.predict(X_test)

print("=== Rapport de classification ===")
print(classification_report(y_test, pred, target_names=["Normal", "Attaque"], digits=4))

print("=== Taux de detection par type de trafic (test) ===")
test = test.copy()
test["pred"] = pred
detection = test.groupby("attack_cat")["pred"].mean()
detection["Normal"] = 1 - detection["Normal"]
print(detection.sort_values().round(4).to_string())
print("(Normal = trafic normal bien reconnu ; les autres = attaques bien detectees)")

# Matrice de confusion
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal", "Attaque"], yticklabels=["Normal", "Attaque"])
plt.xlabel("Predit")
plt.ylabel("Reel")
plt.title("Matrice de confusion - RandomForest")
plt.tight_layout()
plt.savefig("matrice_confusion.png", dpi=150)
plt.close()

# Caracteristiques les plus importantes
imp = pd.Series(modele.feature_importances_, index=colonnes).sort_values(ascending=False).head(10)
print()
print("=== Top 10 des caracteristiques importantes ===")
print(imp.round(4).to_string())
plt.figure(figsize=(7, 4))
imp.sort_values().plot(kind="barh")
plt.title("Top 10 caracteristiques - RandomForest")
plt.tight_layout()
plt.savefig("importance_caracteristiques.png", dpi=150)
plt.close()

# Taux de detection par type d'attaque
plt.figure(figsize=(8, 4))
detection.sort_values().plot(kind="barh")
plt.title("Taux de detection par type")
plt.tight_layout()
plt.savefig("detection_par_type.png", dpi=150)
plt.close()
print()
print("Images creees : matrice_confusion.png, importance_caracteristiques.png, detection_par_type.png")
