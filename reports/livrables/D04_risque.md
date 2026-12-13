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

## Fondements mathematiques du risque

Variance conditionnelle :

    epsilon(t) = sigma(t) * z(t)
    h(t) = sigma(t)^2

ARCH(q) :

    h(t) = omega + somme(alpha(i) * epsilon(t-i)^2)

GARCH(1,1) :

    h(t) = omega + alpha * epsilon(t-1)^2
           + beta * h(t-1)

GJR-GARCH(1,1) :

    h(t) = omega + alpha * epsilon(t-1)^2
           + gamma * I(epsilon(t-1) < 0)
           * epsilon(t-1)^2 + beta * h(t-1)

Un choc positif est pondere par alpha.
Un choc negatif est pondere par alpha + gamma.

Hypotheses statistiques :

    H0 : gamma = 0
    H1 : gamma != 0

La p-value robuste initiale de 0.000102 permet
de rejeter H0 au seuil de 5 %.

Value at Risk au niveau de confiance c :

    VaR(c,t) = -mu(t) - sigma(t) * q(1-c)

Expected Shortfall :

    ES(c,t) = -mu(t) - sigma(t) * E[Z | Z < q(1-c)]

Les innovations suivent une distribution de Student
standardisee a variance unitaire pour les calculs de risque.

Fonction de perte QLIKE utilisee :

    QLIKE = moyenne(ln(h(t)) + r(t)^2 / h(t))

Exception VaR :

    r(t) < -VaR(c,t)

Kupiec teste la couverture inconditionnelle.
Christoffersen teste notamment l'independance
des exceptions.

La significativite de gamma ne garantit pas
une meilleure performance hors echantillon.

## Fondements mathematiques du Deep Learning

### LSTM (Long Short-Term Memory)

Le LSTM utilise une memoire interne et trois portes
pour controler la conservation des informations temporelles.

    f(t) = sigmoid(Wf*x(t) + Uf*h(t-1) + bf)
    i(t) = sigmoid(Wi*x(t) + Ui*h(t-1) + bi)
    o(t) = sigmoid(Wo*x(t) + Uo*h(t-1) + bo)
    g(t) = tanh(Wg*x(t) + Ug*h(t-1) + bg)
    C(t) = f(t)*C(t-1) + i(t)*g(t)
    h(t) = o(t)*tanh(C(t))

Les portes f, i et o correspondent respectivement
a l'oubli, a l'entree et a la sortie.

### GRU (Gated Recurrent Unit)

Le GRU utilise deux portes principales : une porte
de reinitialisation et une porte de mise a jour.

    r(t) = sigmoid(Wr*x(t) + br + Ur*h(t-1) + cr)
    z(t) = sigmoid(Wz*x(t) + bz + Uz*h(t-1) + cz)
    n(t) = tanh(Wn*x(t) + bn + r(t)*(Un*h(t-1) + cn))
    h(t) = (1-z(t))*n(t) + z(t)*h(t-1)

Cette formulation correspond a la convention PyTorch.

### Architecture implementee

- Fenetre temporelle de 20 seances.
- Couche recurrente LSTM ou GRU.
- Couche lineaire de sortie.
- Activation Softplus.
- Optimiseur Adam.
- Fonction de perte QLIKE.
- Gradient clipping.

La fonction Softplus garantit une estimation
strictement positive de la variance en arithmetique exacte.

    Softplus(x) = ln(1 + exp(x))

Les modeles apprennent les dependances temporelles
des rendements afin d'estimer la variance conditionnelle.

### Interpretation comparative

Le GRU obtient le meilleur QLIKE en validation,
avec un score de 2.773351, contre 3.004956 pour LSTM.

Cependant, les resultats hors echantillon ne demontrent
pas une superiorite systematique du Deep Learning
sur les modeles econometriques.


## Hyperparametres des modeles Deep Learning

| Hyperparametre | LSTM | GRU |
|---|---|---|
| Lookback | 20 | 20 |
| Input size | 1 | 1 |
| Hidden size | 32 | 32 |
| Couches recurrentes | 1 | 1 |
| Epochs | 50 | 50 |
| Batch size | 32 | 32 |
| Learning rate | 0.001 | 0.001 |
| Optimiseur | Adam | Adam |
| Loss | QLIKE | QLIKE |
| Activation | Softplus | Softplus |
| Seed | 42 | 42 |

### Construction des sequences

Chaque sequence contient les 20 derniers rendements
EEM normalises.

    x(t) = (r(t) - moyenne_train) / std_train

La cible est le rendement journalier suivant au carre,
utilise comme proxy de la variance realisee.

    y(t+1) = r(t+1)^2

La sortie du dernier etat recurrent est transformee
par une couche lineaire et une activation Softplus.

    variance_prevue = Softplus(W*h + b) + 0.000001

La constante positive assure la stabilite numerique.

Le GRU final est reentraine sur Train + Validation,
avec un historique debutant en 2018.

Les parametres de normalisation sont calcules
sur cet historique, sans utiliser le test.

Sources :
- src/deep_volatility_d04.py
- src/final_gru_d04.py

