"""Analyse PSI et KS de la dérive des distributions SHAP."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import FEATURES, ROOT

MONITOR = ROOT / "monitoring"

PSI_ALERT = 0.2
KS_ALPHA = 0.01
AUC_DROP = 0.05


def psi(expected, actual, bins=10):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    edges = np.unique(
        np.quantile(expected, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)

    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)

    return float(np.sum((a - e) * np.log(a / e)))


def main():
    # Baseline calculée sur le même jeu de test non modifié
    base = pd.read_csv(MONITOR / "baseline_shap_test.csv")
    metrics = pd.read_csv(MONITOR / "batches_metrics.csv")

    rows = []

    for b in metrics["batch"]:
        cur = pd.read_csv(
            MONITOR / "batches" / f"batch_{b}_shap.csv"
        )

        for f in FEATURES:
            p = psi(base[f], cur[f])
            ks_p = ks_2samp(base[f], cur[f]).pvalue

            rows.append({
                "batch": b,
                "feature": f,
                "psi": p,
                "ks_pvalue": ks_p,
                "alert": (p > PSI_ALERT) or (ks_p < KS_ALPHA)
            })

    detail = pd.DataFrame(rows)
    detail.to_csv(MONITOR / "drift_details.csv", index=False)

    summary = (
        detail.groupby("batch")
        .agg(
            max_psi=("psi", "max"),
            n_alerts=("alert", "sum")
        )
        .reset_index()
        .merge(metrics, on="batch")
    )

    summary.to_csv(MONITOR / "drift_report.csv", index=False)

    print("\n=== SHAP DRIFT REPORT ===")
    print(summary.to_string(index=False))

    auc_ref = summary.loc[summary["batch"] == 0, "auc"].iloc[0]

    alert_batches = summary.loc[
        (summary["batch"] > 0) & (summary["n_alerts"] > 0),
        "batch"
    ]

    auc_batches = summary.loc[
        (summary["batch"] > 0)
        & (summary["auc"] < auc_ref - AUC_DROP),
        "batch"
    ]

    first_alert = alert_batches.min() if len(alert_batches) else "aucune"
    first_drop = auc_batches.min() if len(auc_batches) else "aucune"

    print("\n=== EARLY WARNING ANALYSIS ===")
    print(f"Première alerte SHAP : lot {first_alert}")
    print(f"Première baisse d'AUC > {AUC_DROP} : lot {first_drop}")

    if first_alert != "aucune" and first_drop != "aucune":
        if first_alert < first_drop:
            print("Résultat : alerte SHAP détectée avant la baisse d'AUC.")
        else:
            print("Résultat : pas d'alerte SHAP anticipée.")
    elif first_alert != "aucune":
        print("Résultat : dérive SHAP détectée, sans baisse d'AUC significative.")
    else:
        print("Résultat : aucune dérive SHAP détectée.")


if __name__ == "__main__":
    main()