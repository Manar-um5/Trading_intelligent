# D03 — Prévision des rendements EEM

## 1. Objectif

L’objectif est de prévoir le rendement journalier de EEM pour la prochaine séance boursière et de comparer plusieurs méthodes de prévision.

**En termes simples :** déterminer si EEM pourrait monter ou baisser lors de la prochaine séance, et de combien.

## 2. Protocole expérimental

| Paramètre | Choix et explication |
|---|---|
| Historiques | 2018, 2022 et 2024 : comparer des historiques longs et récents |
| Fin du train | 30 avril 2026 : apprentissage des modèles |
| Validation | Mai à juillet 2026 : 63 séances pour sélectionner le modèle |
| Test | Août à octobre 2026 : 64 séances pour évaluer le modèle sélectionné |
| Horizon | Une séance boursière |
| Sélection | RMSE de validation le plus faible |

```mermaid
flowchart LR
 A[Train] --> B[Validation]
 B --> C[Selection du modele]
 C --> D[Reentrainement train et validation]
 D --> E[Test final]
```

**Pourquoi trois historiques ?** Un historique long fournit davantage d’informations, tandis qu’un historique récent peut mieux représenter les conditions actuelles du marché. Nous comparons ces possibilités expérimentalement.

**Pourquoi respecter la chronologie ?** Pour éviter d’utiliser des informations futures lors de la prévision du passé (fuite temporelle).

## 3. Modèles comparés

| Modèle | Principe |
|---|---|
| Baseline Zero | Prévoit toujours un rendement nul |
| Baseline Moyenne | Prévoit la moyenne des rendements historiques |
| ARIMA | Exploite les valeurs et les erreurs passées |
| SARIMA | Ajoute une composante saisonnière à ARIMA |
| SARIMAX | Ajoute des variables externes : SPY retardé dans notre expérience |
| Facebook Prophet | Décompose la série et peut intégrer des variables explicatives |

**27 configurations ont été évaluées.** Les baselines permettent de vérifier si les modèles complexes apportent réellement une amélioration par rapport à des méthodes simples.

## 4. Fondements mathématiques

### Rendement logarithmique

$$r_t=100\ln\left(\frac{P_t}{P_{t-1}}\right)$$

Cette formule mesure la variation du prix ajusté entre deux séances. Par exemple, un passage de 100 à 102 dollars correspond à un rendement logarithmique d’environ 1,98 %.

### ARIMA

$$\Phi(B)(1-B)^d r_t=c+\Theta(B)\epsilon_t$$

AR utilise les valeurs passées, I représente la différenciation et MA exploite les erreurs passées. B est l’opérateur de retard.

### SARIMA

$$\Phi(B)\Phi_s(B^s)(1-B)^d(1-B^s)^D r_t=c+\Theta(B)\Theta_s(B^s)\epsilon_t$$

SARIMA ajoute des termes saisonniers : s représente la période saisonnière et D l’ordre de différenciation saisonnière.

### SARIMAX

SARIMAX ajoute des variables exogènes au modèle saisonnier. Le rendement retardé de SPY permet d’étudier l’apport d’une information externe disponible avant la prévision.

### Prophet

$$y(t)=g(t)+s(t)+h(t)+\beta^TX(t)+\epsilon(t)$$

| Terme | Signification |
|---|---|
| g(t) | Tendance |
| s(t) | Saisonnalité |
| h(t) | Effets des jours fériés |
| X(t) | Variables explicatives |
| β | Coefficients des variables |
| ε(t) | Erreur |

Il s’agit de la formulation générale ; les composantes effectivement activées dépendent de la configuration expérimentale.

## 5. Métriques d’évaluation

$$MAE=\frac{1}{n}\sum_{i=1}^n|y_i-\hat y_i|$$

$$RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^n(y_i-\hat y_i)^2}$$

| Métrique | Interprétation |
|---|---|
| MAE | Erreur absolue moyenne : plus faible = meilleur |
| RMSE | Pénalise davantage les grandes erreurs : plus faible = meilleur |
| Direction Accuracy (DA) | Proportion de directions correctement prédites : plus élevée = meilleure |

Le RMSE est notre critère principal de sélection. Pour la baseline Zero, la DA dépend de la convention de traitement des prédictions nulles utilisée dans le code.

## 6. Résultats en validation

Les 27 configurations sont évaluées sur les mêmes 63 séances. Le tableau présente les meilleures configurations par famille.

| Modèle | Historique | Configuration | MAE | RMSE | DA (%) |
|---|---:|---|---:|---:|---:|
| **Prophet** | **2024** | **F7_Moyennes** | **1.615603** | **2.151900** | **52.38** |
| Baseline | 2018 | F0_Moyenne | 1.615936 | 2.163318 | 52.38 |
| Baseline | 2022 | F0_Zero | 1.616876 | 2.163326 | 47.62 |
| ARIMA | 2018 | Sans_features | 1.654232 | 2.164285 | 50.79 |
| SARIMAX | 2018 | SPY_J-1 | 1.659114 | 2.164855 | 49.21 |
| SARIMA | 2022 | Sans_features | 1.625436 | 2.180746 | 49.21 |

![Comparaison des modèles en validation](../final/figures/D03_01_comparaison_validation.png)

**Interprétation :** Prophet obtient le meilleur RMSE de validation. Nous sélectionnons donc cette configuration, sans consulter le test pour ce choix.

## 7. Modèle sélectionné : Prophet

| Paramètre | Résultat |
|---|---|
| Historique | Depuis 2024 |
| Configuration | F7_Moyennes |
| RMSE validation | 2.151900 |
| RMSE baseline Zero | 2.163326 |
| Amélioration relative | 0.53 % |

Les deux variables explicatives sont les moyennes mobiles des rendements sur 5 et 20 séances.

- 5 séances : environ une semaine boursière.
- 20 séances : environ un mois boursier.

**Exemple pédagogique :** pour cinq rendements de +1 %, −2 %, +3 %, −1 % et +2 %, la moyenne mobile vaut (1 − 2 + 3 − 1 + 2)/5 = 0.6 %. À chaque nouvelle séance, la fenêtre avance. Seules les informations déjà disponibles doivent être utilisées.

Ces fenêtres décrivent le passé ; l’horizon de prévision reste une seule séance.

$$\text{Gain relatif}=\frac{2.163326-2.151900}{2.163326}\times100\approx0.53\%$$

**Interprétation :** Prophet améliore légèrement le RMSE en validation. Ce gain reste faible et sa significativité statistique n’est pas démontrée.

## 8. Évaluation finale

Après sélection, Prophet est réentraîné sur train et validation (646 observations), puis évalué sur 64 séances de test.

| Modèle | MAE | RMSE | Direction Accuracy |
|---|---:|---:|---:|
| Prophet | 1.067489 | 1.330299 | 43.75 % |
| Baseline Zero | **1.051209** | **1.313407** | 48.44 % |
| Baseline Moyenne | 1.052347 | 1.320720 | **51.56 %** |

![Prévisions de Prophet sur le test](../final/figures/D03_02_prophet_test.png)

**Interprétation :** Prophet est meilleur en validation, mais la baseline Zero obtient un RMSE inférieur sur le test. La supériorité prédictive de Prophet ne se confirme donc pas hors échantillon.

**Pourquoi conserver Prophet ?** Changer de modèle après avoir observé le test reviendrait à utiliser ce dernier pour la sélection. Nous conservons la sélection initiale et présentons les résultats sans masquer les limites.

## 9. Limites

| Limite | Explication |
|---|---|
| Échantillons réduits | 63 séances de validation et 64 de test |
| Faible prédictibilité | Les rendements financiers sont difficiles à anticiper |
| Changements de régime | Le comportement du marché peut évoluer |
| Significativité | Le gain en validation n’est pas statistiquement démontré |
| Test non totalement inédit | La période a déjà été exploitée dans les travaux précédents |
| ARIMA et SARIMA | Les ordres sont repris des anciens travaux |

## 10. Déploiement

```mermaid
flowchart LR
 A[Entrainement Prophet] --> B[Sauvegarde JSON]
 B --> C[Rechargement]
 C --> D[Verification des predictions]
```

Le modèle Prophet est sauvegardé au format JSON. Son rechargement et la reproduction des prédictions ont été vérifiés avec succès. Il est ainsi possible de réutiliser le modèle sans le réentraîner.

## 11. Conclusion et transition vers D04

D03 montre qu’un modèle complexe ne garantit pas une meilleure performance qu’une baseline simple. La prévision du rendement ne suffit cependant pas pour prendre une décision de trading : il faut également mesurer le risque associé. C’est l’objectif de D04, consacré à la volatilité et aux mesures de risque.
