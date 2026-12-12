# D04 - Volatilite et gestion des risques

## Objectif

Comparer les modeles econometriques et Deep Learning
pour la prevision de la volatilite journaliere de EEM.

## Methodologie

Trois historiques ont ete compares : 2018, 2022 et 2024.

- Train : jusqu'au 30 avril 2026
- Validation : mai a juillet 2026 (63 observations)
- Test : aout a octobre 2026 (64 observations)

Les cinq modeles etudies sont :

- ARCH
- GARCH
- GJR-GARCH
- LSTM
- GRU

Au total, 15 experiences ont ete realisees.

La metrique principale est QLIKE.
Les metriques secondaires sont MSE, RMSE et MAE.

Les previsions sont realisees a un jour,
sans utilisation des rendements futurs.

## Resultats de validation

GRU 2018 : QLIKE = 2.773351
GARCH 2022 : QLIKE = 2.813678

GRU 2018 est selectionne comme candidat principal.
GARCH 2022 est conserve comme reference econometrique.

## Resultats du test final

| Modele | QLIKE | MSE | RMSE | MAE |
|---|---:|---:|---:|---:|
| GARCH 2022 | 1.622089 | 5.835254 | 2.415627 | 1.880875 |
| GRU 2018 | 1.702346 | 5.943765 | 2.437984 | 1.784932 |

GARCH obtient le meilleur QLIKE sur le test.
GRU obtient la meilleure MAE.

## Gestion des risques

La VaR et l'Expected Shortfall sont calcules
aux niveaux de confiance de 95% et 99%.

Les tests de Kupiec et Christoffersen
ne rejettent pas les hypotheses nulles a 95%.

GRU presente 5 exceptions a 95% contre 6 pour GARCH.
Aucune exception n'est observee a 99%.

## Conclusion

Le Deep Learning ne surpasse pas systematiquement
les modeles econometriques.

La pertinence de l'historique depend du modele.

GRU reste le candidat selectionne sur validation.
GARCH constitue une reference robuste sur le test.

## Limites

- Validation limitee a 63 observations.
- Test limite a 64 observations.
- Faible puissance des tests de risque a 99%.
- Periode de test deja incluse dans une evaluation anterieure.
- Calibration Student-t du GRU sur 63 residus de validation.
- Transfert de cette calibration au GRU reentraine.
- Evaluation descriptive de l'Expected Shortfall.
- Une seule graine aleatoire pour le Deep Learning.

Une evaluation prospective complementaire est necessaire.
