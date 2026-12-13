# D04 - Prevision de volatilite et gestion des risques

## 1. Objectif

Comparer les modeles econometriques et Deep Learning
pour la prevision de volatilite de l'ETF EEM.

## 2. Modeles et experiences

- ARCH(1)
- GARCH(1,1)
- GJR-GARCH(1,1,1)
- LSTM
- GRU

Trois historiques : 2018, 2022 et 2024.
Nombre total de configurations : 15.

## 3. Methodologie

- Separation temporelle Train / Validation / Test.
- Normalisation ajustee uniquement sur les donnees
  d'entrainement.
- Prevision glissante a un jour.
- Lookback de 20 seances pour LSTM et GRU.
- Selection des configurations selon QLIKE.
- Reentrainement final sur Train + Validation.

## 4. Resultats sur la validation

| Modele | Historique | QLIKE |
|---|---|---:|
| GRU | 2018 | 2.773351 |
| GARCH | 2022 | 2.813678 |
| GJR-GARCH | 2022 | 2.955517 |
| LSTM | 2018 | 3.004956 |
| ARCH | 2018 | 3.638681 |

## 5. Resultats sur le test final

| Modele | QLIKE | RMSE | MAE |
|---|---:|---:|---:|
| GARCH 2022 | 1.622089 | 2.415627 | 1.880875 |
| GRU 2018 | 1.702346 | 2.437984 | 1.784932 |

GRU obtient le meilleur QLIKE en validation.
GARCH obtient le meilleur QLIKE et RMSE sur le test.
GRU obtient le meilleur MAE sur le test.

## 6. Gestion des risques

Calcul de la VaR et de l'Expected Shortfall
aux niveaux de confiance de 95 % et 99 %.

Backtesting :
- Test de Kupiec.
- Test de Christoffersen.
- Test de couverture conditionnelle.

A 95 %, GRU presente 5 exceptions et GARCH 6.
A 99 %, aucune exception pour les deux modeles.

Les tests disponibles ne rejettent pas les modeles
au seuil de significativite de 5 %.

## 7. Limites

- Validation limitee a 63 observations.
- Test final limite a 64 observations.
- Faible puissance statistique du backtesting a 99 %.
- Evaluation descriptive de l'Expected Shortfall.
- Calibration GRU issue du modele initial.
- Absence d'Early Stopping.
- Verification chronologique des CSV a confirmer.

## 8. Conclusion

Le Deep Learning ne surpasse pas systematiquement
les modeles econometriques.

GRU est le meilleur candidat selon le QLIKE
de validation, tandis que GARCH reste competitif
sur le test final.

Le test final ne doit pas servir a modifier
retroactivement la selection du modele.
