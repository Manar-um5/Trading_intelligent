# D05 — Feature Selection et Machine Learning

## 1. Objectif : pourquoi D05 ?

D03 prévoit le rendement, D04 estime le risque et D05 cherche à améliorer la prévision grâce aux variables explicatives et au Machine Learning. D06 exploitera ces résultats pour construire les décisions de trading.

| Tâche | Question | Exemple fictif de sortie |
|---|---|---|
| Régression | Quel rendement demain ? | +0,8 % |
| Classification | Quelle probabilité de hausse demain ? | 70 % |

Ces deux tâches sont entraînées séparément.

## 2. Feature Selection : quelles informations donner au modèle ?

Une feature est une information disponible au moment de la prévision. Nous cherchons les groupes de variables les plus utiles, plutôt que de supposer que davantage de variables améliore toujours les résultats.

| Groupe | Variables | Nombre | Pourquoi ? |
|---|---|---:|---|
| EEM | Rendement actuel et retards 1, 2, 3, 5 | 5 | Comportement passé de EEM |
| SPY | Rendement actuel et retards 1, 2, 3, 5 | 5 | Information du marché américain |
| Volatilité | Écarts-types mobiles EEM sur 5 et 20 séances | 2 | Instabilité récente |
| Moyennes | Moyennes mobiles sur 5 et 20 séances | 2 | Comportement moyen récent |
| Corrélation | Corrélation EEM/SPY sur 20 séances | 1 | Relation linéaire entre marchés |
| Total | | 15 | |

**Exemple fictif :** à la clôture du vendredi, le rendement actuel est celui du vendredi, le lag 1 celui du jeudi et le lag 2 celui du mercredi (hors jours fériés). On prédit la prochaine séance, généralement lundi. Le lag 4 n'est pas retenu dans cette configuration.

Une moyenne mobile de cinq rendements (+1, −2, +3, +1, +2) vaut 1 %. Une volatilité mobile mesure leur dispersion. Une corrélation proche de +1 indique une forte relation linéaire positive, proche de −1 une relation négative, proche de zéro une faible relation linéaire.

## 3. Comment sélectionner les variables ?

| Groupe | Contenu | Nombre |
|---|---|---:|
| F1_EEM | EEM | 5 |
| F2_SPY | SPY | 5 |
| F3_Volatilite | Volatilité | 2 |
| F4_EEM_SPY | EEM + SPY | 10 |
| F5_EEM_SPY_VOL | EEM + SPY + volatilité | 12 |
| F6_Toutes | Toutes | 15 |
| F7_Moyennes | Moyennes mobiles | 2 |
| F8_Correlation | Corrélation | 1 |

Étude initiale Ridge : (8 groupes + 2 baselines) × 3 historiques = **30 configurations**. Les comparaisons ML suivantes utilisent F1, F2, F4, F5, F6 et F7.

### Résultats Ridge en validation, historique 2018

| Configuration | Nombre de features | RMSE |
|---|---:|---:|
| F4 EEM + SPY | 10 | 2.147297 |
| F2 SPY | 5 | 2.148086 |
| F1 EEM | 5 | 2.151285 |
| F5 EEM + SPY + Volatilité | 12 | 2.152922 |
| F6 Toutes | 15 | 2.154674 |
| F7 Moyennes | 2 | 2.159974 |
| F8 Corrélation | 1 | 2.162349 |
| Baseline Zero | 0 | 2.163326 |
| F3 Volatilité | 2 | 2.167819 |

![Comparaison des features](../final/figures/D05_01_features.png)

F4 améliore le RMSE de Zero de (2.163326 − 2.147297)/2.163326 × 100 ≈ **0,74 %**. SPY peut apporter une information utile, mais le gain est modeste. Toutes les variables ne constituent pas le meilleur groupe Ridge. Ce classement ne garantit pas le même résultat pour les autres modèles.

### À retenir — Feature Selection

Nous avons regroupé les 15 variables explicatives en 8 groupes et testé 30 configurations avec Ridge afin d'identifier les variables les plus pertinentes.

La combinaison EEM + SPY obtient le meilleur RMSE en validation sur l'historique 2018. Ajouter davantage de variables n'améliore donc pas nécessairement les performances.

## 4. Les modèles : comment fonctionnent-ils ?

### Ridge — régression

Ridge attribue un poids à chaque variable et combine les informations pour prévoir le rendement. Une pénalité limite les coefficients trop importants afin de réduire le surapprentissage.

$$L=\sum_i(y_i-\widehat y_i)^2+\lambda\sum_j\beta_j^2$$

Lambda contrôle la régularisation. Exemple fictif : avec deux entrées EEM = 1 et SPY = 0,5, des poids 0,5 et 0,3 et un biais nul, la sortie vaut 0,65 %. Les poids sont appris, pas choisis manuellement.

### Random Forest — régression et classification

Plusieurs arbres de décision apprennent des règles à partir des variables. En régression, leurs prévisions sont moyennées ; en classification, leurs probabilités de classe sont agrégées.

```mermaid
flowchart TD
 A[Variables explicatives] --> B[Arbre 1]
 A --> C[Arbre 2]
 A --> D[Arbre 3]
 B --> E[Agregation des predictions]
 C --> E
 D --> E
```

Exemple fictif : trois arbres prévoient +0,4 %, +0,6 % et +0,8 %. Leur moyenne est +0,6 %. Le modèle peut apprendre des relations non linéaires.

### MLP — régression et classification

Le MLP est un réseau de neurones qui transforme les variables à travers des couches et des activations non linéaires. Contrairement à LSTM/GRU de D04, il reçoit ici un vecteur de features, sans mémoire récurrente.

```mermaid
flowchart LR
 A[Features] --> B[Couches cachees]
 B --> C[Sortie du modele]
```

En régression, le MLP retenu reçoit les cinq variables EEM et prédit un rendement. En classification, le MLP retenu reçoit les 15 variables et estime une probabilité de hausse. Il s'agit de deux entraînements distincts. Le schéma est pédagogique, pas une description exacte des couches entraînées.

### Logistic Regression — classification

Malgré son nom, elle sert ici à prévoir une probabilité de hausse. La fonction sigmoid transforme un score linéaire z en probabilité entre 0 et 1.

$$p_t=\frac{1}{1+e^{-z_t}}$$

Exemple fictif : p = 0,8 signifie une probabilité estimée de hausse de 80 %, pas une hausse de 80 % du prix.

## 5. Comment avons-nous entraîné et comparé les modèles ?

Trois historiques candidats : 2018, 2022, 2024. Horizon : une séance.

| Période | Rôle |
|---|---|
| Train | Apprendre les paramètres et optimiser les hyperparamètres |
| Validation : 01/05/2026–31/07/2026 (63 séances) | Choisir les configurations |
| Test : 03/08/2026–30/10/2026 (64 séances) | Évaluer les modèles finaux |

TimeSeriesSplit respecte l'ordre chronologique : chaque fold apprend sur le passé et évalue sur une période ultérieure. Cinq folds pour l'étude Ridge initiale, trois pour les expériences ML suivantes. StandardScaler est intégré aux pipelines pour ajuster la standardisation sur l'entraînement de chaque fold. Les configurations sélectionnées sont réentraînées sur Train + Validation avant le test.

Cible de régression :

$$y_t=r_{t+1}$$

Cible de classification : y = 1 si le rendement suivant est strictement positif, sinon y = 0.

## 6. Comment mesurer les performances ?

| Métrique | Explication | Objectif |
|---|---|---|
| RMSE | Pénalise davantage les grandes erreurs de rendement | Minimum |
| MAE | Erreur absolue moyenne | Minimum |
| Direction Accuracy | Proportion de directions correctement prévues | Maximum |
| Brier Score | Erreur quadratique des probabilités | Minimum |
| ROC-AUC | Capacité à distinguer les classes | Maximum |
| Accuracy | Proportion de classes correctement prédites | Maximum |

$$RMSE=\sqrt{\frac{1}{n}\sum_i(y_i-\widehat y_i)^2}$$

$$MAE=\frac{1}{n}\sum_i|y_i-\widehat y_i|$$

Exemple : rendement réel +2 %, prévu +1,5 %, erreur absolue = 0,5 point de pourcentage.

$$Brier=\frac{1}{n}\sum_i(p_i-y_i)^2$$

Exemple : probabilité prévue 0,8. Si le marché monte, erreur = (0,8 − 1)² = 0,04 ; sinon erreur = (0,8 − 0)² = 0,64. Le Brier moyen évalue les probabilités sur toutes les séances. ROC-AUC = 0,5 correspond à une discrimination de niveau aléatoire.

**Baselines :** Zero prévoit 0 % de rendement ; Moyenne prévoit le rendement historique moyen ; la baseline de classification utilise une probabilité constante fondée sur la fréquence historique des hausses. Elles permettent de vérifier si la complexité apporte réellement un gain.

## 7. Résultats de régression

60 configurations, baselines incluses. Critère principal : RMSE.

### Validation

| Modèle | Historique | Features | RMSE |
|---|---|---|---:|
| MLP | 2018 | F1_EEM | 2.082370 |
| RandomForest | 2018 | F1_EEM | 2.110691 |
| Ridge | 2018 | F6_Toutes | 2.155308 |

MLP est le meilleur candidat ML en validation avec seulement cinq variables EEM.

### Test final

| Modèle | RMSE | MAE | Direction Accuracy |
|---|---:|---:|---:|
| Baseline Zero | 1.313407 | 1.051209 | 0.484375 |
| Baseline Moyenne | 1.314682 | 1.050715 | 0.515625 |
| Ridge | 1.323981 | 1.058148 | 0.453125 |
| RandomForest | 1.356714 | 1.080650 | 0.453125 |
| MLP | 1.382710 | 1.092082 | 0.500000 |

![Régression en test](../final/figures/D05_02_regression_test.png)

Aucun modèle ML ne dépasse Zero en RMSE. Le MLP sélectionné en validation ne généralise donc pas mieux selon ce critère. On ne change pas la sélection après observation du test.

### À retenir — Régression

Après avoir comparé 60 configurations, le MLP obtient le meilleur RMSE parmi les modèles ML en validation avec seulement les cinq variables EEM. Cependant, sur le test final, la Baseline Zero reste plus performante.

## 8. Résultats de classification

57 configurations, baselines incluses. Critère principal : Brier Score ; secondaire : ROC-AUC.

### Validation

| Modèle | Historique | Features | Brier | ROC-AUC |
|---|---|---|---:|---:|
| MLP | 2018 | F6_Toutes | 0.236162 | 0.631313 |
| RandomForest | 2018 | F1_EEM | 0.240516 | 0.671717 |
| Logistic | 2018 | F6_Toutes | 0.245075 | 0.581818 |
| Baseline | 2018 | Aucune | 0.249436 | 0.500000 |

MLP est retenu selon le Brier Score, même si Random Forest obtient une meilleure ROC-AUC. Les 15 variables sont retenues pour ce MLP, contrairement au MLP de régression.

### Test final

| Modèle | Brier | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| Baseline | 0.249854 | 0.500000 | 0.515625 |
| RandomForest | 0.251501 | 0.458456 | 0.531250 |
| MLP | 0.251931 | 0.501466 | 0.515625 |
| Logistic | 0.254394 | 0.429130 | 0.515625 |

![Classification en test](../final/figures/D05_03_classification_test.png)

Aucun classificateur ne dépasse la baseline en Brier Score. Random Forest a une meilleure Accuracy, mais ce n'est pas le critère principal. Les six configurations finales ML retiennent un historique depuis 2018.

### À retenir — Classification

Après avoir comparé 57 configurations, le MLP utilisant les 15 variables obtient le meilleur Brier Score en validation. Toutefois, sur le test final, aucun classificateur ne dépasse la baseline selon ce critère.

**Conclusion commune :** la complexité des modèles et l'augmentation du nombre de variables ne garantissent pas une meilleure généralisation sur de nouvelles données.

## 9. Audit temporel : éviter la fuite de données

Une fuite temporelle consiste à utiliser une information du futur qui n'était pas disponible à la date du signal. Exemple : utiliser le rendement du mardi pour prédire ce même mardi depuis lundi.

```mermaid
flowchart LR
 A[Cloture de t : features disponibles] --> B[Prediction de t+1]
 B --> C[Observation de t+1 pour evaluation]
```

Six scripts D05 ont fait l'objet d'un audit statique : synchronisation EEM/SPY par date, cible shift(-1), retards positifs, fenêtres glissantes non centrées, séparation selon la date cible, StandardScaler dans les pipelines, TimeSeriesSplit, sélection sur validation, réentraînement Train + Validation et test réservé à l'évaluation dans le code.

Les rendements contemporains EEM et SPY sont disponibles après la clôture du jour du signal. Aucune fuite temporelle directe n'a été identifiée dans les scripts examinés. Cet audit ne garantit pas exhaustivement l'intégrité des sources ni des pipelines D03/D04.

## 10. Intégration D06

```mermaid
flowchart TD
 A[D05 : rendement prevu] --> D[D06 : regles de decision]
 B[D05 : probabilite de hausse] --> D
 C[D04 : risque GARCH ou GRU] --> D
 D --> E[BUY / SELL / HOLD]
```

Exemple fictif : rendement prévu +0,8 %, probabilité de hausse 70 %, VaR 95 % = 1,9 %. D06 compare ces informations aux seuils de chaque stratégie. Toutes les stratégies n'utilisent pas nécessairement les trois informations. Les résultats seront comparés à Buy and Hold et Cash, avec frais et slippage.

## 11. Limites et conclusion

- Validation de 63 séances et test de 64 séances : échantillons limités.
- Risque de surapprentissage lors de la sélection parmi de nombreuses configurations.
- Avertissements de convergence pour certains MLP, dont le MLP final de régression ; aucun pour les classificateurs finaux.
- Les gains en validation restent modestes ; ajouter des variables ou complexifier les modèles ne garantit pas une meilleure généralisation.
- Les résultats prédictifs ne démontrent pas une rentabilité financière.
- Le test ne doit pas servir à ajuster les hyperparamètres ou les seuils. Ayant déjà été consulté, les analyses D06 restent exploratoires jusqu'à une évaluation indépendante.

**À retenir pour la soutenance :** nous avons comparé 15 variables, trois historiques et plusieurs modèles. MLP est le meilleur candidat ML en validation pour les deux tâches, mais les baselines restent supérieures en test selon les critères principaux. L'étude montre la difficulté de prévoir les rendements financiers quotidiens et l'importance de respecter la chronologie.
