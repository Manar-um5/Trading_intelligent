# D03 - Prevision des rendements EEM

## Objectif

Comparer les modeles statistiques et Prophet
pour la prevision du rendement journalier EEM.

## Protocole experimental

- Historiques : 2018, 2022 et 2024.
- Fin du train : 30 avril 2026.
- Validation : mai a juillet 2026 (63 seances).
- Test : aout a octobre 2026 (64 seances).
- Horizon : une seance boursiere.
- Selection du modele selon le RMSE de validation.

## Modeles compares

- Baseline Zero
- Baseline Moyenne historique
- ARIMA
- SARIMA
- SARIMAX avec SPY retarde
- Facebook Prophet avec et sans regressseurs

Total : 27 configurations evaluees.

## Modele selectionne

Prophet avec historique depuis 2024.

Variables explicatives :
- Moyenne mobile des rendements sur 5 seances.
- Moyenne mobile des rendements sur 20 seances.

RMSE validation : 2.151900.
RMSE baseline zero : 2.163326.

Amelioration relative : environ 0.53%.

## Evaluation finale

Modele reentraine sur train et validation :
646 observations.

| Modele | MAE | RMSE | Direction Accuracy |
|---|---:|---:|---:|
| Prophet | 1.067489 | 1.330299 | 43.75% |
| Baseline Zero | 1.051209 | 1.313407 | 48.44% |
| Baseline Moyenne | 1.052347 | 1.320720 | 51.56% |

## Interpretation

Prophet obtient le meilleur RMSE de validation
parmi les configurations D03.

Cependant, il ne surpasse pas les baselines
sur la periode de test.

La selection initiale est conservee afin
de ne pas optimiser le modele sur le test.

## Limites

- Taille reduite de la validation et du test.
- Faible predictibilite des rendements financiers.
- Sensibilite aux changements de regime de marche.
- Significativite statistique non demontree.
- Periode de test deja exploitee dans les travaux
  precedents, donc non totalement inedite.
- Ordres ARIMA et SARIMA repris des anciens travaux.

## Deploiement

Le modele Prophet est sauvegarde au format JSON.
Son rechargement et la reproduction des predictions
ont ete verifies avec succes.
