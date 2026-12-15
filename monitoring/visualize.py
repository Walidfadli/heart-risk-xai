"""Visualisation des résultats de surveillance SHAP."""

import pandas as pd
import matplotlib.pyplot as plt

from src.config import ROOT

MONITOR = ROOT / "monitoring"
OUTPUT = MONITOR / "figures"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    report = pd.read_csv(MONITOR / "drift_report.csv")

    x = report["chol_shift"]

    # 1. PSI evolution
    plt.figure()
    plt.plot(x, report["max_psi"], marker="o")
    plt.axhline(0.2, linestyle="--", label="Seuil PSI = 0.2")
    plt.xlabel("Décalage du cholestérol (mg/dl)")
    plt.ylabel("PSI maximal")
    plt.title("Évolution de la dérive SHAP")
    plt.legend()
    plt.grid()
    plt.savefig(OUTPUT / "psi_evolution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. AUC evolution
    plt.figure()
    plt.plot(x, report["auc"], marker="o")
    plt.xlabel("Décalage du cholestérol (mg/dl)")
    plt.ylabel("ROC-AUC")
    plt.title("Évolution des performances du modèle")
    plt.grid()
    plt.savefig(OUTPUT / "auc_evolution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Mean absolute cholesterol SHAP
    plt.figure()
    plt.plot(x, report["mean_abs_chol_shap"], marker="o")
    plt.xlabel("Décalage du cholestérol (mg/dl)")
    plt.ylabel("Mean |SHAP| - Cholesterol")
    plt.title("Évolution de l'importance SHAP du cholestérol")
    plt.grid()
    plt.savefig(OUTPUT / "chol_shap_evolution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Number of SHAP alerts
    plt.figure()
    plt.plot(x, report["n_alerts"], marker="o")
    plt.xlabel("Décalage du cholestérol (mg/dl)")
    plt.ylabel("Nombre de features en alerte")
    plt.title("Nombre d'alertes de dérive SHAP")
    plt.grid()
    plt.savefig(OUTPUT / "shap_alerts.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Graphiques enregistrés dans : {OUTPUT}")


if __name__ == "__main__":
    main()