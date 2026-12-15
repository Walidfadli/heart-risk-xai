"""Tests de cohérence SHAP : l'explainer doit reproduire l'entraînement."""

import mlflow.xgboost
import numpy as np
import pandas as pd
import shap

from src.config import ARTIFACTS, FEATURES


# Récupération dynamique du modèle entraîné
MODEL_URI = (ARTIFACTS / "model_uri.txt").read_text(
    encoding="utf-8"
).strip()


def load_explainer():
    """Charge le modèle MLflow et recrée son explainer SHAP."""
    model = mlflow.xgboost.load_model(MODEL_URI)
    return shap.TreeExplainer(model)


def load_reference_data():
    """Charge les données de référence utilisées pendant l'entraînement."""
    X_ref = pd.read_csv(
        ARTIFACTS / "reference_X.csv"
    )[FEATURES]

    expected_shap = pd.read_csv(
        ARTIFACTS / "reference_shap.csv"
    )[FEATURES].values

    return X_ref, expected_shap


def test_explainer_valeurs_identiques_a_l_entrainement():

    explainer = load_explainer()
    X_ref, expected = load_reference_data()

    got = np.asarray(
        explainer.shap_values(X_ref)
    )

    np.testing.assert_allclose(
        got,
        expected,
        rtol=1e-5,
        atol=1e-6
    )


def test_classement_shap_top3_stable():

    explainer = load_explainer()
    X_ref, _ = load_reference_data()

    reference = pd.read_csv(
        ARTIFACTS / "reference_shap.csv"
    )[FEATURES]

    expected_top3 = list(
        reference.abs()
        .mean()
        .sort_values(ascending=False)
        .index[:3]
    )

    got = np.abs(
        np.asarray(explainer.shap_values(X_ref))
    ).mean(axis=0)

    current_top3 = list(
        pd.Series(got, index=FEATURES)
        .sort_values(ascending=False)
        .index[:3]
    )

    assert current_top3 == expected_top3