import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

train = pd.read_csv("data/UNSW_NB15_training-set.csv")
test = pd.read_csv("data/UNSW_NB15_testing-set.csv")

y_train = train["label"]
y_test = test["label"]

X_train = train.drop(columns=["id", "label", "attack_cat"])
X_test = test.drop(columns=["id", "label", "attack_cat"])

# Convertir le texte en nombres (meme colonnes pour train et test)
n_train = len(X_train)
X_all = pd.get_dummies(pd.concat([X_train, X_test]), columns=["proto", "service", "state"])
X_all = X_all.astype(float)
X_train = X_all.iloc[:n_train]
X_test = X_all.iloc[n_train:]
print("Nombre de colonnes apres encodage :", X_train.shape[1])

modeles = {
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1),
}

resultats = []
for nom, modele in modeles.items():
    print("Entrainement :", nom, "...")
    modele.fit(X_train, y_train)
    pred = modele.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    resultats.append({
        "Modele": nom,
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
        "Fausses alertes": round(fp / (fp + tn), 4),
    })
    joblib.dump(modele, "modele_" + nom + ".joblib")

print()
print(pd.DataFrame(resultats).to_string(index=False))
joblib.dump(list(X_train.columns), "colonnes.joblib")
