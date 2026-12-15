# Pipeline MLOps explicable : prédiction du risque cardiaque

Projet de fin de module MLOps et Cloud computing (ENSAM Rabat, Pr. El Qadi).
Question centrale : lorsque le modèle « change d'avis » en environnement clinique,
la dérive des explications SHAP permet-elle de la détecter à l'avance ?

## Démarrage en 3 commandes

```bash
pip install -r requirements.txt
python -m src.train
RUN_URI=runs:/$(cat artifacts/run_id.txt) uvicorn src.app:app --reload
```

Puis : `POST http://127.0.0.1:8000/predict` avec les 13 variables cliniques.

## Pipeline

UCI Cleveland → XGBoost → SHAP TreeExplainer → MLflow (modèle + explainer versionnés)
→ FastAPI `/predict` (probabilité + top-3 SHAP) → CI GitHub Actions (tests SHAP + classement)
→ monitoring (simulation de dérive, PSI et KS sur la distribution SHAP).

Monitoring manuel :
```bash
RUN_URI=runs:/$(cat artifacts/run_id.txt) python -m monitoring.simulate_shift
python -m monitoring.drift_report
```

## Structure

- `src/` : configuration, entraînement, API
- `tests/` : cohérence de l'explainer et contrôle de classement SHAP
- `monitoring/` : simulation de dérive et calcul PSI / KS
- `.github/workflows/ci.yml` : intégration continue
- `CRITIQUE.md` : journal des cinq passes de relecture du projet

## Considérations de conformité médicale

- **Confidentialité** : les données sont publiques et anonymisées. Aucune donnée
  patient identifiante n'est stockée. Les logs ne doivent pas contenir d'identifiant.
  Pour un usage réel, appliquer la loi 09-08 (protection des personnes physiques à
  l'égard du traitement des données à caractère personnel, Maroc) et le RGPD si des
  patients européens sont concernés.
- **Réglementation** : cet outil est un prototype pédagogique d'aide à la décision.
  Un logiciel de ce type constitue un dispositif médical logiciel (règlement UE 2017/745
  MDR, ou FDA SaMD aux États-Unis). Son déploiement clinique exigerait une validation
  clinique, un marquage CE et une gestion des risques (ISO 14971).
- **Traçabilité d'audit** : chaque prédiction doit être reliée à un `run_id` MLflow,
  à la version du modèle et à celle de l'explainer. Les résultats de monitoring
  sont conservés dans `monitoring/`.
- **Explications et supervision humaine** : les SHAP décrivent le modèle, pas la
  biologie. Une explication ne vaut pas diagnostic et doit être revue par un clinicien.
- **Limites** : environ 300 patients, une seule population, pas de validation externe,
  dérive simulée et non observée en production.

## Références

1. Padmanabhan et al. (2026). Explainable machine learning in healthcare. JAMIA, 33(8).
2. Pesapane et al. (2026). Explainable AI in Mammography. Diagnostics, 16(9), 1412.
3. Yang et al. (2026). A scoping review of XAI for medical multimodal data. npj Digital Medicine.
4. Silva et al. (2025). Strategies for detecting and mitigating dataset shift in health ML. J. Biomedical Informatics, 104902.
