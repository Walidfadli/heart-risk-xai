"""Simulation contrôlée de dérive : décalage progressif du cholestérol."""

import shap
import mlflow.xgboost
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

from src.config import ARTIFACTS, FEATURES, ROOT

MODEL_URI = (ARTIFACTS / "model_uri.txt").read_text(
    encoding="utf-8"
).strip()

SHIFTS = [0, 20, 40, 60, 80]
MONITOR = ROOT / "monitoring"


def main():

    X_test = pd.read_csv(
        ARTIFACTS / "X_test.csv"
    )[FEATURES]

    y_test = pd.read_csv(
        ARTIFACTS / "y_test.csv"
    ).squeeze()

    model = mlflow.xgboost.load_model(MODEL_URI)
    explainer = shap.TreeExplainer(model)

    out = MONITOR / "batches"
    out.mkdir(parents=True, exist_ok=True)

    rows = []

    for i, shift in enumerate(SHIFTS):

        Xb = X_test.copy()
        Xb["chol"] = Xb["chol"] + shift

        proba = model.predict_proba(Xb)[:, 1]
        auc = roc_auc_score(y_test, proba)

        sv = np.asarray(explainer.shap_values(Xb))

        shap_df = pd.DataFrame(
            sv,
            columns=FEATURES
        )

        shap_df.to_csv(
            out / f"batch_{i}_shap.csv",
            index=False
        )

        if shift == 0:
            shap_df.to_csv(
                MONITOR / "baseline_shap_test.csv",
                index=False
            )

        rows.append({
            "batch": i,
            "chol_shift": shift,
            "auc": auc,
            "mean_abs_chol_shap": float(
                np.abs(sv[:, FEATURES.index("chol")]).mean()
            )
        })

    metrics = pd.DataFrame(rows)

    metrics["auc_drop"] = (
        metrics["auc"].iloc[0] - metrics["auc"]
    )

    metrics.to_csv(
        MONITOR / "batches_metrics.csv",
        index=False
    )

    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()