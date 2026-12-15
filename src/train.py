"""Entraînement XGBoost + journalisation MLflow du modèle et de l'explainer SHAP."""

import numpy as np
import pandas as pd
import shap
import mlflow
import mlflow.shap
import mlflow.xgboost
import xgboost as xgb

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS,
    DATA_LOCAL,
    DATA_URL,
    COLUMNS,
    FEATURES,
    EXPERIMENT_NAME,
    RANDOM_STATE,
)


def load_data():
    """Charge Cleveland, retire les valeurs manquantes et binarise la cible."""

    source = DATA_LOCAL if DATA_LOCAL.exists() else DATA_URL

    df = pd.read_csv(
        source,
        header=None,
        names=COLUMNS,
        na_values="?"
    ).dropna()

    y = (df["target"] > 0).astype(int)
    X = df[FEATURES].astype(float)

    return X, y


def main():

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # 1. Chargement des données
    X, y = load_data()

    # 2. Séparation entraînement / test
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # 3. Entraînement XGBoost
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=RANDOM_STATE
    )

    model.fit(X_tr, y_tr)

    # 4. Explication SHAP
    explainer = shap.TreeExplainer(model)

    shap_train = explainer.shap_values(X_tr)

    # 5. Évaluation
    auc = roc_auc_score(
        y_te,
        model.predict_proba(X_te)[:, 1]
    )

    # 6. Références SHAP pour les tests CI
    X_ref = X_te.iloc[:20].reset_index(drop=True)
    shap_ref = explainer.shap_values(X_ref)

    X_ref.to_csv(
        ARTIFACTS / "reference_X.csv",
        index=False
    )

    pd.DataFrame(
        shap_ref,
        columns=FEATURES
    ).to_csv(
        ARTIFACTS / "reference_shap.csv",
        index=False
    )

    # 7. Baseline SHAP pour le monitoring
    pd.DataFrame(
        shap_train,
        columns=FEATURES
    ).to_csv(
        ARTIFACTS / "baseline_shap_train.csv",
        index=False
    )

    # 8. Données de test pour la simulation de dérive
    X_te.reset_index(drop=True).to_csv(
        ARTIFACTS / "X_test.csv",
        index=False
    )

    y_te.reset_index(drop=True).to_csv(
        ARTIFACTS / "y_test.csv",
        index=False
    )

    # 9. Importance globale SHAP
    global_imp = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap": np.abs(shap_train).mean(axis=0)
    })

    global_imp.sort_values(
        "mean_abs_shap",
        ascending=False
    ).to_csv(
        ARTIFACTS / "global_shap.csv",
        index=False
    )

    # 10. Journalisation MLflow
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:

        mlflow.log_params({
            "model": "xgboost",
            "max_depth": 3,
            "n_estimators": 200,
            "random_state": RANDOM_STATE
        })

        mlflow.log_metric("test_auc", auc)

        # Enregistrement du modèle et récupération de son URI dynamique
        model_info = mlflow.xgboost.log_model(
            model,
            "model"
        )

        mlflow.shap.log_explainer(
            explainer,
            "explainer"
        )

        # Enregistrement des fichiers de référence
        for name in [
            "global_shap.csv",
            "reference_shap.csv",
            "reference_X.csv",
            "baseline_shap_train.csv"
        ]:
            mlflow.log_artifact(
                str(ARTIFACTS / name)
            )

        run_id = run.info.run_id
        model_uri = model_info.model_uri

    # 11. Sauvegarde des identifiants MLflow
    (ARTIFACTS / "run_id.txt").write_text(
        run_id,
        encoding="utf-8"
    )

    (ARTIFACTS / "model_uri.txt").write_text(
        model_uri,
        encoding="utf-8"
    )

    print(f"Test AUC: {auc:.3f}")
    print(f"run_id: {run_id}")
    print(f"model_uri: {model_uri}")
    print(f"RUN_URI=runs:/{run_id}")


if __name__ == "__main__":
    main()
