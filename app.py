import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NetGuard AI", layout="wide")
st.title("NetGuard AI - Détection d'intrusions réseau")

colonnes = joblib.load("colonnes.joblib")


@st.cache_resource
def charger_modele(nom):
    return joblib.load("modele_" + nom + ".joblib")


@st.cache_resource
def charger_multi():
    return joblib.load("modele_multi.joblib"), joblib.load("encodeur_types.joblib")


@st.cache_data
def charger_test():
    return pd.read_csv("data/UNSW_NB15_testing-set.csv")


st.sidebar.header("Paramètres")
choix = st.sidebar.selectbox("Modèle de détection", ["RandomForest", "XGBoost", "DecisionTree"])
seuil = st.sidebar.slider("Seuil d'alerte", 0.05, 0.95, 0.50, 0.05)
source = st.sidebar.radio("Source des flux", ["Échantillon du jeu de test", "Importer un fichier CSV"])

modele = charger_modele(choix)
modele_multi, encodeur = charger_multi()

df = None
if source == "Échantillon du jeu de test":
    n = st.sidebar.slider("Nombre de flux", 100, 5000, 1000, 100)
    df = charger_test().sample(n).reset_index(drop=True)
else:
    fichier = st.sidebar.file_uploader("Fichier CSV de flux réseau", type="csv")
    if fichier is not None:
        df = pd.read_csv(fichier)

if df is None:
    st.info("Choisis une source de flux dans le menu de gauche.")
    st.stop()

X = df.drop(columns=[c for c in ["id", "label", "attack_cat"] if c in df.columns])
cat = [c for c in ["proto", "service", "state"] if c in X.columns]
X = pd.get_dummies(X, columns=cat).astype(float).reindex(columns=colonnes, fill_value=0)

df["proba_attaque"] = modele.predict_proba(X)[:, 1]
df["alerte"] = df["proba_attaque"] >= seuil
df["type_predit"] = encodeur.inverse_transform(modele_multi.predict(X))

total = len(df)
nb_alertes = int(df["alerte"].sum())

c1, c2, c3 = st.columns(3)
c1.metric("Flux analysés", total)
c2.metric("Alertes déclenchées", nb_alertes)
c3.metric("Part d'alertes", str(round(100 * nb_alertes / total, 1)) + " %")

if "label" in df.columns:
    vrais = int((df["label"] == 1).sum())
    detectes = int(((df["label"] == 1) & df["alerte"]).sum())
    fausses = int(((df["label"] == 0) & df["alerte"]).sum())
    d1, d2, d3 = st.columns(3)
    d1.metric("Vraies attaques dans l'échantillon", vrais)
    d2.metric("Attaques détectées", detectes)
    d3.metric("Fausses alertes", fausses)

alertes = df[df["alerte"]]
st.subheader("Alertes par type d'attaque prédit")
if len(alertes) > 0:
    st.bar_chart(alertes.groupby("type_predit").size())
else:
    st.write("Aucune alerte avec ce seuil.")

st.subheader("Flux suspects (les plus risqués en premier)")
afficher = [c for c in ["proto", "service", "state", "dur", "sbytes", "dbytes", "type_predit", "attack_cat", "proba_attaque"] if c in df.columns]
st.dataframe(alertes.sort_values("proba_attaque", ascending=False)[afficher], width="stretch")
st.caption("type_predit = type d'attaque estimé par le modèle ; attack_cat = type réel (jeu de test).")
