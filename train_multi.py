import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

train = pd.read_csv("data/UNSW_NB15_training-set.csv")
test = pd.read_csv("data/UNSW_NB15_testing-set.csv")
colonnes = joblib.load("colonnes.joblib")

n_train = len(train)
brut = pd.concat([train, test]).drop(columns=["id", "label", "attack_cat"])
X_all = pd.get_dummies(brut, columns=["proto", "service", "state"]).astype(float)
X_train = X_all.iloc[:n_train][colonnes]
X_test = X_all.iloc[n_train:][colonnes]

enc = LabelEncoder()
y_train = enc.fit_transform(train["attack_cat"])
y_test = enc.transform(test["attack_cat"])

print("Entrainement du modele multiclasse ...")
modele = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
modele.fit(X_train, y_train)
pred = modele.predict(X_test)

print()
print("Accuracy :", round(accuracy_score(y_test, pred), 4))
print("F1 macro :", round(f1_score(y_test, pred, average="macro"), 4))
print()
print(classification_report(y_test, pred, target_names=enc.classes_, digits=3))

joblib.dump(modele, "modele_multi.joblib")
joblib.dump(enc, "encodeur_types.joblib")

cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=enc.classes_, yticklabels=enc.classes_)
plt.xlabel("Predit")
plt.ylabel("Reel")
plt.title("Matrice de confusion - types d'attaques")
plt.tight_layout()
plt.savefig("matrice_multiclasse.png", dpi=150)
plt.close()
print("Image creee : matrice_multiclasse.png")
