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

## 9. Etude complementaire B08 : asymetrie des chocs

### Significativite statistique

Sur l'echantillon initial de 1258 observations :

- Gamma GJR-GARCH : 0.142806.
- P-value robuste : 0.000102.
- Intervalle de confiance a 95 % : [0.070767 ; 0.214845].
- AIC GARCH : 4166.495914.
- AIC GJR-GARCH : 4151.400392.
- BIC GARCH : 4192.182306.
- BIC GJR-GARCH : 4182.224063.
- Test LR asymptotique : 17.095521.
- P-value LR : 0.00003555.

Le coefficient gamma positif et significatif indique
une reaction asymetrique de la volatilite aux chocs.

Le coefficient associe aux chocs negatifs est environ
5.69 fois celui des chocs positifs, en estimation
ponctuelle. Ce ratio ne dispose pas d'un intervalle
de confiance et alpha seul n'est pas significatif.

### Comparaison sur un historique commun

Les deux modeles sont estimes sur un historique
debutant en janvier 2022 et se terminant le 31/07/2026.

Test : 03/08/2026 au 30/10/2026, 64 observations.

| Modele | QLIKE | RMSE | MAE |
|---|---:|---:|---:|
| GARCH | 1.622089 | 2.415627 | 1.880875 |
| GJR-GARCH | 1.616883 | 2.406100 | 1.899823 |

Gamma GJR-GARCH : 0.102352.
P-value robuste : 0.003627.

Le GJR-GARCH ameliore legerement le QLIKE
(environ 0.32 %) et le RMSE, mais pas le MAE.
La significativite de ces gains predictifs
n'est pas demontree.

### Impact sur la VaR et l'ES

| Modele | VaR 95 % moyenne | ES 95 % moyenne | Exceptions |
|---|---:|---:|---:|
| GARCH | 2.149749 | 2.989713 | 6 |
| GJR-GARCH | 2.215489 | 3.053544 | 6 |

Les deux modeles obtiennent les memes resultats
de couverture a 95 % :

- Kupiec : p-value = 0.149801.
- Christoffersen : p-value = 0.306641.
- Couverture conditionnelle : p-value = 0.210203.

A 99 %, aucune exception n'est observee.
Le test d'independance n'est pas calculable
en l'absence de transitions suffisantes.

L'asymetrie augmente les estimations moyennes
de risque sans amelioration observee de la couverture.

### Conclusion scientifique B08

L'asymetrie est statistiquement significative
dans les echantillons d'estimation examines.
Son integration modifie les estimations de risque,
mais sa superiorite predictive n'est pas demontree.

Les echantillons d'estimation se recouvrent.
Le test de 64 observations a deja ete consulte.
Les conclusions restent exploratoires.

L'ES fait l'objet d'une evaluation descriptive,
et non d'une validation statistique formelle.

### Reproductibilite

    python src/gjr_garch_d04.py
    python src/asymmetry_experiment_d04.py

Les nouveaux rapports sont disponibles dans
reports/experiments/D04/D04_B08_*.csv.
