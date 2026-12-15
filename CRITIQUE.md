# Journal de critique (5 passes)

## Passe 1 : tests de classement SHAP
- Problème : le test comparait le top-3 de la référence à un classement calculé sur
  l'entraînement complet. Risque de faux échecs dus à la taille du jeu de référence.
- Correction : le classement attendu est calculé sur `reference_shap.csv`, même population.

## Passe 2 : chemins et fichiers
- Problème : `run_id.txt` et les CSV étaient écrits dans le répertoire courant, fragile en CI.
- Correction : centralisation dans `src/config.py` avec un dossier `artifacts/`.

## Passe 3 : imports et exécution
- Problème : `python src/train.py` casse les imports `src.*`.
- Correction : exécution en module (`python -m src.train`) et `pytest.ini` avec `pythonpath = .`.

## Passe 4 : API et erreurs
- Problème : l'API échouait sans message clair si `RUN_URI` manquait.
- Correction : erreur explicite au démarrage, endpoint `/health`, validation Pydantic des 13 variables.

## Passe 5 : monitoring et conformité
- Problème : PSI instable si les quantiles se répètent (variables binaires comme `fbs`) ;
  les AUC de simulation sont partiellement in-sample ; la conformité n'était pas traitée.
- Correction : `np.unique` sur les bornes, garde-fou si une seule borne, avertissement
  dans `simulate_shift.py`, section conformité complète (loi 09-08, MDR, ISO 14971).

## Limites connues
- Les tests de cohérence sont ignorés si `RUN_URI` n'est pas défini : la CI le définit explicitement.
- Le dataset est téléchargé depuis UCI au premier lancement ; placer le fichier dans `data/` pour un usage hors ligne.
