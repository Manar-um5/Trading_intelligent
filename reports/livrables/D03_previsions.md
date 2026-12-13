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


## Comparaison detaillee des modeles

Les 27 configurations sont evaluees sur les memes 63 seances de validation.

| Modele | Historique | Configuration | MAE | RMSE | DA (%) |
|---|---|---|---|---|---|
| Prophet | 2024 | F7_Moyennes | 1.615603 | 2.151900 | 52.38 |
| Baseline | 2018 | F0_Moyenne | 1.615936 | 2.163318 | 52.38 |
| Baseline | 2022 | F0_Zero | 1.616876 | 2.163326 | 47.62 |
| ARIMA | 2018 | Sans_features | 1.654232 | 2.164285 | 50.79 |
| SARIMAX | 2018 | SPY_J-1 | 1.659114 | 2.164855 | 49.21 |
| SARIMA | 2022 | Sans_features | 1.625436 | 2.180746 | 49.21 |

Prophet obtient le meilleur RMSE en validation.
Le gain relatif face a la baseline zero est de 0.53 %.

Sur le test final, Prophet obtient un RMSE de 1.330299
contre 1.313407 pour la baseline zero.

La superiorite predictive ne se confirme donc pas
hors echantillon. La significativite du gain en
validation n'est pas demontree.

## Fondements mathematiques des previsions

Rendement logarithmique :

    r(t) = 100 * ln(P(t) / P(t-1))

ARIMA :

    Phi(B)(1-B)^d r(t) = c + Theta(B) epsilon(t)

SARIMA :

    Phi(B) Phi_s(B^s)(1-B)^d(1-B^s)^D r(t)
    = c + Theta(B) Theta_s(B^s) epsilon(t)

SARIMAX ajoute des variables exogenes au modele
saisonnier. SPY retarde est utilise dans cette experience.

Prophet, formulation generale :

    y(t) = g(t) + s(t) + h(t) + beta'X(t) + epsilon(t)

Les composantes effectivement activees dependent
de la configuration experimentale.

Metriques :

    MAE = moyenne(|y - prediction|)
    RMSE = sqrt(moyenne((y - prediction)^2))

La Direction Accuracy mesure la proportion de
directions correctement predites.
