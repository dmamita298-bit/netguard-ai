from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI(title="NetGuard AI API", description="Détection d'intrusions réseau")

colonnes = joblib.load("colonnes.joblib")
modele = joblib.load("modele_RandomForest.joblib")
modele_multi = joblib.load("modele_multi.joblib")
encodeur = joblib.load("encodeur_types.joblib")


def preparer(flux):
    df = pd.DataFrame(flux)
    X = df.drop(columns=[c for c in ["id", "label", "attack_cat"] if c in df.columns])
    cat = [c for c in ["proto", "service", "state"] if c in X.columns]
    X = pd.get_dummies(X, columns=cat).astype(float)
    return X.reindex(columns=colonnes, fill_value=0)


@app.get("/")
def accueil():
    return {"service": "NetGuard AI", "statut": "en ligne"}


@app.post("/predict")
def predict(flux: List[Dict[str, Any]], seuil: float = 0.5):
    X = preparer(flux)
    proba = modele.predict_proba(X)[:, 1]
    types = encodeur.inverse_transform(modele_multi.predict(X))
    resultats = []
    for p, t in zip(proba, types):
        resultats.append({
            "proba_attaque": round(float(p), 4),
            "alerte": bool(p >= seuil),
            "type_predit": str(t),
        })
    return resultats
