# NetGuard AI - Détection d'intrusions réseau avec le Machine Learning

Système IDS capable de distinguer le trafic normal du trafic malveillant et de classer les types d'attaques, à partir du jeu de données UNSW-NB15.

## Contenu
- `explore.py` : exploration des données
- `train.py` : entraînement de Decision Tree, Random Forest et XGBoost (normal / attaque)
- `evaluate.py` : precision, recall, F1, fausses alertes, matrices de confusion
- `train_multi.py` : classification du type d'attaque (multiclasse)
- `app.py` : tableau de bord Streamlit (alertes, seuil réglable, type d'attaque)
- `api.py` : API FastAPI (`POST /predict`)
- `Dockerfile` : déploiement de l'API dans un conteneur

## Résultats (Random Forest, jeu de test UNSW-NB15)
- Accuracy 90,4 %, precision 98,8 %, recall 87 %, F1 92,5 %, fausses alertes 2,3 %
- Classification multiclasse : accuracy 74,5 %, F1 macro 0,47

## Utilisation
1. Télécharger UNSW-NB15 (fichiers training-set et testing-set) et les placer dans `data/`
2. `pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib streamlit fastapi uvicorn`
3. `python3 train.py` puis `python3 train_multi.py`
4. `streamlit run app.py` ou `uvicorn api:app --port 8000`
