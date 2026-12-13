# D05 - Feature Selection et Machine Learning

## 1. Objectifs

- Approfondir la selection des variables explicatives.
- Evaluer l'apport des rendements EEM et SPY.
- Etudier les indicateurs de volatilite et les moyennes mobiles.
- Comparer plusieurs historiques d'entrainement.
- Comparer les modeles de regression et de classification.
- Produire les previsions necessaires au moteur de decision D06.

## 2. Protocole experimental

Historiques candidats : 2018, 2022 et 2024.

- Validation : du 01/05/2026 au 31/07/2026.
- Test : du 03/08/2026 au 30/10/2026.
- Validation : 63 observations.
- Test : 64 observations.
- Horizon de prediction : une seance.
- Validation croisee : TimeSeriesSplit, 3 folds.
- Standardisation integree aux pipelines.
- Hyperparametres optimises sur le Train.
- Configurations selectionnees sur la validation.
- Reentrainement final sur Train + Validation.

## 3. Variables explicatives

15 variables :

- Rendements EEM et SPY.
- Retards de 1, 2, 3 et 5 seances.
- Volatilites mobiles sur 5 et 20 seances.
- Moyennes mobiles sur 5 et 20 seances.
- Correlation EEM/SPY sur 20 seances.

Groupes compares :

- F1_EEM
- F2_SPY
- F4_EEM_SPY
- F5_EEM_SPY_VOL
- F6_Toutes
- F7_Moyennes

Les variables sont calculees a partir des informations
disponibles a la date du signal.

## 4. Regression

Modeles : Ridge, Random Forest et MLP.

60 configurations, baselines incluses.

### Resultats de validation

| Modele | Historique | Features | RMSE |
|---|---|---|---:|
| MLP | 2018 | F1_EEM | 2.082370 |
| RandomForest | 2018 | F1_EEM | 2.110691 |
| Ridge | 2018 | F6_Toutes | 2.155308 |

### Test final

| Modele | RMSE | MAE | Direction Accuracy |
|---|---:|---:|---:|
| Baseline Zero | 1.313407 | 1.051209 | 0.484375 |
| Baseline Moyenne | 1.314682 | 1.050715 | 0.515625 |
| Ridge | 1.323981 | 1.058148 | 0.453125 |
| RandomForest | 1.356714 | 1.080650 | 0.453125 |
| MLP | 1.382710 | 1.092082 | 0.500000 |

Aucun modele de regression ne depasse la baseline
zero en RMSE sur le test final.

## 5. Classification

Modeles : Logistic Regression, Random Forest et MLP.

57 configurations, baselines incluses.

Critere principal : Brier Score.
Critere secondaire : ROC-AUC.

### Validation

| Modele | Historique | Features | Brier | ROC-AUC |
|---|---|---|---:|---:|
| MLP | 2018 | F6_Toutes | 0.236162 | 0.631313 |
| RandomForest | 2018 | F1_EEM | 0.240516 | 0.671717 |
| Logistic | 2018 | F6_Toutes | 0.245075 | 0.581818 |
| Baseline | 2018 | Aucune | 0.249436 | 0.500000 |

### Test final

| Modele | Brier | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| Baseline | 0.249854 | 0.500000 | 0.515625 |
| RandomForest | 0.251501 | 0.458456 | 0.531250 |
| MLP | 0.251931 | 0.501466 | 0.515625 |
| Logistic | 0.254394 | 0.429130 | 0.515625 |

Le MLP est selectionne comme classificateur principal
selon les performances de validation.

Aucun classificateur ne depasse la baseline
en Brier Score sur le test final.

## 6. Conclusions

- Les historiques longs sont globalement favorables
  aux meilleures configurations observees.
- SPY seul apporte peu de pouvoir predictif
  dans les experiences realisees.
- Les variables combinees ameliorent certaines
  configurations, notamment MLP en classification.
- La complexite ne garantit pas une meilleure
  generalisation.
- La prediction quotidienne des rendements
  financiers reste difficile.

## 7. Limites

- Validation limitee a 63 observations.
- Test final limite a 64 observations.
- Risque de surapprentissage lors de la selection
  parmi plusieurs configurations.
- Avertissements de convergence pour certains MLP.
- Avertissement de convergence du MLP de regression final.
- Aucun avertissement pour les classificateurs finaux.
- Les performances observees ne demontrent pas
  une rentabilite financiere.
- Le test final ne doit pas servir a ajuster
  les hyperparametres ou les seuils de decision.
- Les resultats du test ayant deja ete consultes,
  les analyses D06 suivantes devront etre considerees
  comme exploratoires jusqu'a une nouvelle evaluation
  independante.

## 8. Integration D06

Les previsions de rendement et les probabilites
de hausse seront combinees avec les previsions
de risque GARCH et GRU.

Les strategies seront comparees a Buy and Hold
et Cash, en tenant compte des frais de transaction
et du slippage.

## 9. Analyse approfondie des features et audit temporel

### Etude de selection des variables

Huit configurations de features et deux baselines
sont compares sur trois historiques, soit
30 configurations dans l'etude Ridge initiale.

La validation croisee utilise cinq folds
chronologiques pour cette etude, contre trois
pour les comparaisons ML suivantes.

Resultats sur validation, historique 2018 :

| Configuration | Features | RMSE |
|---|---:|---:|
| F4 EEM + SPY | 10 | 2.147297 |
| F2 SPY | 5 | 2.148086 |
| F1 EEM | 5 | 2.151285 |
| F5 EEM + SPY + Volatilite | 12 | 2.152922 |
| F6 Toutes | 15 | 2.154674 |
| F7 Moyennes | 2 | 2.159974 |
| F8 Correlation | 1 | 2.162349 |
| Baseline Zero | 0 | 2.163326 |
| F3 Volatilite | 2 | 2.167819 |

EEM + SPY ameliore le RMSE de la baseline
zero d'environ 0.74 %.

L'ajout de variables ne garantit pas une
amelioration des performances.

Le MLP de regression selectionne utilise
uniquement les cinq variables EEM et obtient
un RMSE de validation de 2.082370.

Le MLP de classification utilise les 15 variables
et obtient un Brier Score de 0.236162.

Les six configurations finales retiennent
un historique debutant en 2018.

### Audit statique du code

Six scripts du pipeline experimental D05
ont ete examines.

Controles :

- Synchronisation EEM et SPY par date.
- Cible du lendemain construite avec shift(-1).
- Retards positifs pour les rendements passes.
- Fenetres glissantes non centrees.
- Separation selon la date cible.
- StandardScaler integre aux pipelines.
- TimeSeriesSplit pour les hyperparametres.
- Selection des configurations sur validation.
- Reentrainement sur Train + Validation.
- Test reserve a l'evaluation finale dans le code.

Aucune fuite temporelle directe n'a ete identifiee
dans les scripts D05 examines.

Les rendements contemporains EEM et SPY sont
disponibles apres la cloture du jour du signal.

Cet audit statique ne constitue pas une preuve
exhaustive de l'integrite des donnees sources
ni de l'ensemble des pipelines D03 et D04.

### Conclusion

Les gains observes en validation restent modestes.
Aucun modele final de regression ne surpasse
la baseline zero en RMSE sur le test.

Aucun classificateur final ne surpasse
la baseline en Brier Score sur le test.

Le test ayant deja ete consulte, une evaluation
prospective independante reste necessaire.

## Fondements mathematiques du Machine Learning

Cible de regression :

    y(t) = r(t+1)

Cible de classification :

    y(t) = 1 si r(t+1) > 0, sinon 0

Regression Ridge :

    L = somme((y - prediction)^2)
        + lambda * somme(beta(j)^2)

Regression logistique :

    p(t) = 1 / (1 + exp(-z(t)))

Random Forest combine les predictions
de plusieurs arbres de decision.

MLP combine des transformations lineaires
et des fonctions d'activation non lineaires.

Score de Brier :

    Brier = moyenne((p(t) - y(t))^2)

ROC-AUC mesure la discrimination entre les classes.
Une valeur de 0.5 correspond au niveau du hasard.

Les variables explicatives sont disponibles
a la cloture de t pour predire la seance t+1.

L'audit statique des scripts D05 n'a pas identifie
de fuite temporelle directe, sans constituer
une garantie exhaustive du pipeline.
