# D06 - Strategie intelligente hybride

## Objectifs

- Integrer les ameliorations D03, D04 et D05.
- Combiner les previsions de rendement et de risque.
- Evaluer l'apport du filtre de classification.
- Optimiser les seuils de decision sur validation.
- Comparer les strategies a Buy and Hold et Cash.


### À retenir — Objectif du D06

Le D03 et le D05 prévoient le rendement, tandis que le D04
estime le risque. Le D06 combine ces informations pour
prendre une décision BUY, SELL ou HOLD.

Le backtesting permet de simuler ces décisions sur des
données historiques sans investir d'argent réel.

## Protocole

- Actif : EEM.
- Capital initial : 100 000 USD.
- Validation : 63 seances.
- Test : 64 seances.
- Frais de transaction : 0.05 %.
- Slippage : 0.05 %.
- Signal a la cloture t.
- Execution a l'ouverture t+1.
- Sans vente a decouvert ni levier.
- 96 configurations de seuils evaluees sur validation.
- Seuils conserves pour le test.


### Explication du protocole

- Validation : période utilisée pour choisir les seuils.
- Test : période utilisée pour évaluer les seuils retenus.
- Frais : commission payée à chaque transaction.
- Slippage : écart défavorable entre le prix de référence
  et le prix d'exécution simulé.
- Sans levier : utilisation du capital disponible uniquement.
- Sans vente à découvert : vente uniquement des actifs détenus.

**Exemple fictif :** un signal calculé lundi après la
clôture est exécuté mardi à l'ouverture.

Pour une transaction de 10 000 USD, les frais de 0,05 %
représentent environ 5 USD et le slippage environ 5 USD,
soit un coût total approximatif de 10 USD.

### À retenir — Protocole

Nous optimisons les seuils sur les 63 séances de validation,
puis nous évaluons les stratégies sur 64 séances de test,
sans modifier les seuils et en intégrant les coûts.

## Strategies comparees

- S0 : Ridge + Logistic + GARCH.
- S1 : Prophet + MLP classification + GARCH.
- S2 : MLP regression + MLP classification + GARCH.
- S3 : MLP regression + MLP classification + GRU.
- S4 : Prophet et MLP regression + MLP classification + GRU.
- S5 : MLP regression + GRU sans classification.
- Buy and Hold.
- Cash.


### Pourquoi comparer plusieurs stratégies ?

Chaque stratégie utilise une combinaison différente
de modèles pour évaluer leur contribution au trading.

- S0 : combinaison de modèles classiques.
- S1 : introduction de Prophet.
- S2 : introduction du MLP de régression.
- S3 : remplacement de GARCH par GRU.
- S4 : combinaison de Prophet et MLP pour le rendement.
- S5 : suppression du filtre de classification.

Les seuils peuvent également différer entre stratégies.
Cette comparaison ne permet donc pas toujours d'isoler
l'effet d'un seul modèle.

**Buy and Hold :** acheter EEM et conserver la position.

**Cash :** conserver le capital sans investir.

### À retenir — Stratégies

Nous comparons six stratégies hybrides à deux références
simples, Buy and Hold et Cash, afin d'évaluer l'intérêt
des différentes combinaisons de modèles.

## Resultats

| Strategie | Validation (%) | Test (%) | Sharpe test |
|---|---:|---:|---:|
| S0 | 0.0000 | 0.0000 | 0.0000 |
| S1 | 0.6681 | -1.4815 | -1.5448 |
| S2 | 9.8936 | -2.4584 | -1.8272 |
| S3 | 9.8936 | -2.4584 | -1.8272 |
| S4 | 10.0086 | 1.0633 | 0.9501 |
| S5 | 5.9502 | 2.3184 | 1.6354 |
| Buy and Hold | 0.8126 | -4.3317 | -0.7273 |
| Cash | 0.0000 | 0.0000 | 0.0000 |


### Comment interpréter les résultats ?

S4 obtient le meilleur rendement en validation,
mais S5 présente le meilleur ratio de Sharpe en validation.

Le Sharpe mesure le rendement obtenu relativement
à la volatilité des rendements du portefeuille.

Le critère de sélection est donc le compromis
rendement-risque, et non uniquement le gain maximal.

![Evolution du capital](../final/figures/D06_01_capital_test.png)

### À retenir — Sélection

S5 est sélectionnée selon son Sharpe de validation
de 3,9201. Elle obtient ensuite un rendement net de
2,32 % en test, contre -4,33 % pour Buy and Hold.

## Strategie retenue

S5 : MLP regression et GRU.

Selection selon le meilleur Sharpe de validation : 3.9201.

Parametres :

- Rendement logarithmique prevu > 0.20 %.
- VaR 95 % <= 2.50 %.
- Aucun filtre de probabilite de hausse.

Resultats du test :

- Capital final : 102318.3963 USD.
- Rendement net : 2.3184 %.
- Sharpe annualise : 1.6354.
- Drawdown maximal : 1.1439 %.
- Volatilite annualisee : 5.6133 %.
- Transactions : 7.
- Exposition moyenne : 6.25 %.
- Couts totaux : 708.1620 USD.


### Comment fonctionne concrètement S5 ?

Deux conditions doivent être satisfaites simultanément :

1. Rendement prévu par MLP supérieur à 0,20 %.
2. VaR à 95 % calculée à partir du GRU inférieure
   ou égale à 2,50 %.

| Rendement prévu | VaR95 | Position actuelle | Décision |
|---|---|---|---|
| 0,80 % | 1,90 % | Cash | BUY |
| 0,80 % | 3,00 % | Cash | HOLD |
| 0,10 % | 1,90 % | EEM | SELL |
| 0,80 % | 1,90 % | EEM | HOLD |
| -0,50 % | 3,00 % | EEM | SELL |

Ces exemples sont fictifs et illustrent les règles.

BUY signifie entrer en position.
SELL signifie sortir de la position.
HOLD signifie conserver la position actuelle,
qu'elle soit investie ou en cash.

### Comprendre les indicateurs financiers

| Indicateur | Explication simple |
|---|---|
| Capital final | Valeur finale du portefeuille |
| Rendement net | Gain ou perte après les coûts |
| Sharpe | Rendement relativement à la volatilité |
| Drawdown | Baisse du capital depuis un sommet |
| Volatilité | Instabilité des rendements du portefeuille |
| Transactions | Nombre d'achats et de ventes |
| Exposition | Proportion des séances investies |
| Coûts | Frais et slippage cumulés |

**Exemple de rendement :**

(102318,40 / 100000 - 1) x 100 = 2,3184 %.

Le gain net simulé est donc de 2318,40 USD.

**Exemple fictif de drawdown :**

Si le capital atteint 105000 USD puis descend à
102000 USD, le drawdown est de -2,86 %.

**Exposition de S5 :**

6,25 % correspond à 4 séances investies sur 64,
selon la mesure de position journalière utilisée.

### Sensibilité aux coûts

Lorsque les frais et le slippage sont doublés,
le rendement net simulé de S5 reste positif,
à environ 1,60 % sur cette période.

![Sensibilité aux coûts](../final/figures/D06_05_sensibilite_couts.png)

### À retenir — Performance de S5

S5 génère un gain net simulé de 2318,40 USD,
avec un drawdown maximal de 1,14 %.
Cependant, les sept transactions et la faible exposition
limitent la portée de ces résultats.

## Verification

- 13 tests historiques D06 et 12 nouveaux tests B08 reussis.
- Controles des nouveaux rapports reussis.
- Concordance des rendements logarithmiques verifiee.
- Configuration Prophet validation/test confirmee.
- Verification des contraintes de capital et exposition.

## Limites

- Echantillons de validation et test courts.
- Faible nombre de transactions.
- Faible exposition au marche.
- Risque de surapprentissage des seuils.
- S0 inactive.
- S2 et S3 produisent des resultats identiques.
- La superiorite du GRU sur GARCH n'est pas demontree.
- L'apport de la classification reste non concluant.
- Les strategies diffèrent aussi par leurs seuils.
- La cible est un rendement cloture-a-cloture,
  alors que l'execution intervient a l'ouverture suivante.
- Les positions finales sont valorisees sans liquidation.
- Le test a deja ete consulte lors des travaux precedents.
  Les resultats restent donc exploratoires.
- La provenance temporelle complete des signaux
  necessite encore un audit complementaire.
- Les tests unitaires existants couvrent principalement
  le moteur historique ; les nouveaux rapports ont fait
  l'objet de controles d'integration.

## Conclusion

S5 presente le meilleur compromis rendement-risque
observe selon le critere de selection en validation.

Ces resultats ne constituent pas une preuve de
rentabilite future.

Les rapports seront integres au dashboard D07.

## Etude complementaire B08 : impact de l'asymetrie

### Protocole comparatif controle

Le modele MLP de regression et les seuils
de la strategie S5 sont conserves :

- Rendement prevu > 0.20 %.
- VaR 95 % <= 2.50 %.
- Aucun filtre de classification.
- Capital initial : 100000 USD.
- Frais : 0.05 % par transaction.
- Slippage : 0.05 % par transaction.

Seul le modele de risque est modifie.
Aucune reoptimisation des seuils sur le test.


### Pourquoi conserver les mêmes paramètres ?

Pour étudier l'asymétrie, il faut éviter de modifier
plusieurs éléments simultanément.

Nous conservons donc le même MLP, les mêmes seuils,
le même capital et les mêmes coûts.

Seul le modèle de risque change :

- GARCH : modèle symétrique.
- GJR-GARCH : modèle tenant compte de l'asymétrie.
- GRU : modèle de Deep Learning.

La comparaison GARCH/GJR-GARCH permet d'étudier
l'effet de la prise en compte de l'asymétrie.

### À retenir — Protocole B08

Nous réalisons une comparaison contrôlée en conservant
les paramètres de S5 et en modifiant uniquement
le modèle de risque.

### Resultats sur 64 seances

| Strategie | Rendement net % | Sharpe | Drawdown % | Exposition % | Transactions |
|---|---:|---:|---:|---:|---:|
| S5-GARCH | 5.9699 | 2.7708 | 1.3544 | 14.0625 | 17 |
| S5-GJR | 4.4941 | 2.1565 | 1.3544 | 12.5000 | 15 |
| S5-GRU | 2.3184 | 1.6354 | 1.1439 | 6.2500 | 7 |

| Strategie | Capital final USD | Couts USD |
|---|---:|---:|
| S5-GARCH | 105969.8508 | 1742.6140 |
| S5-GJR | 104494.1420 | 1529.7671 |
| S5-GRU | 102318.3963 | 708.1620 |

La strategie S5-GRU originale est reproduite
avec succes.


### Visualisation des performances B08

![Capital des stratégies](../final/figures/D06_02_capital_asymetrie.png)

Ce graphique montre l'évolution du capital pour
les trois modèles de risque.

![Drawdown des stratégies](../final/figures/D06_03_drawdown_asymetrie.png)

Ce graphique permet de comparer les baisses
du portefeuille depuis ses sommets.

![Comparaison des stratégies](../final/figures/D06_04_comparaison_asymetrie.png)

### À retenir — Résultats B08

GJR-GARCH réduit l'exposition et les coûts par rapport
à GARCH, mais génère un rendement inférieur sur le test.
La prise en compte de l'asymétrie ne garantit donc
pas une meilleure rentabilité.

### Analyse des decisions

Le 26/10/2026 :

- Rendement MLP prevu : 0.2076 %.
- VaR GARCH : 2.1428 %.
- VaR GJR-GARCH : 2.5073 %.
- VaR GRU : 3.1936 %.

GARCH autorise un achat.
GJR-GARCH et GRU restent en cash.

Le 27/10/2026, GARCH execute une vente,
alors que GJR-GARCH reste en cash.

Une position journaliere et deux actions
different entre GARCH et GJR-GARCH.

L'asymetrie reduit l'exposition de 1.5625 point
et les couts d'environ 212.85 USD, mais aussi
le rendement net d'environ 1.48 point.


### Explication simple de la décision du 26 octobre

Le rendement prévu de 0,2076 % dépasse le seuil de 0,20 %.
La première condition est donc satisfaite pour les trois
stratégies.

| Modèle | VaR95 | Seuil maximal | Décision |
|---|---|---|---|
| GARCH | 2,1428 % | 2,50 % | BUY |
| GJR-GARCH | 2,5073 % | 2,50 % | HOLD |
| GRU | 3,1936 % | 2,50 % | HOLD |

GARCH autorise l'achat, alors que GJR-GARCH et GRU
considèrent que le risque dépasse le seuil autorisé.

Le signal est calculé le 23 octobre après la clôture
et la décision est exécutée le 26 octobre.

### À retenir — Impact de l'asymétrie

Avec le même rendement prévu, GARCH autorise un achat
alors que GJR-GARCH le bloque. Cet exemple montre
concrètement que la prise en compte de l'asymétrie
peut modifier les décisions de trading.

### Conclusion B08

L'asymetrie affecte concretement les decisions
du moteur de trading.

Elle conduit ici a un filtrage plus conservateur,
sans amelioration du rendement ni du drawdown
par rapport a GARCH.

La strategie S5-GRU selectionnee sur validation
est conservee pour le paper trading.

La comparaison complementaire est exploratoire :
le test a deja ete consulte et contient seulement
64 observations.

Aucune superiorite statistique ni rentabilite
future ne peut etre deduite de ces resultats.


### Pourquoi conserver S5-GRU ?

S5-GRU a été sélectionnée selon le Sharpe en validation.

Même si S5-GARCH obtient un rendement supérieur
dans l'étude complémentaire, nous ne changeons pas
la sélection après observation du test.

Cela évite de choisir a posteriori la stratégie
qui fonctionne le mieux sur cette période particulière.

### À retenir — Conclusion scientifique

L'asymétrie influence les décisions de trading
et conduit ici à un filtrage plus conservateur.
Cependant, aucune supériorité statistique ni
amélioration durable de la rentabilité n'est démontrée.

### Reproductibilite

    python src/asymmetry_trading_d06.py

Rapports : reports/experiments/D06/D06_B08_*.csv.

## Formalisation mathematique de la strategie

Regle S5 :

    Position(t+1) = 1 si :
        prediction_MLP > 0.20 %
        et VaR95 <= 2.50 %

    Position(t+1) = 0 sinon.

Le signal est calcule apres la cloture de t.
La transaction est executee a l'ouverture ajustee
de la seance t+1.

Rendement net cumule :

    R = 100 * (Capital_final / Capital_initial - 1)

Ratio de Sharpe annualise :

    Sharpe = sqrt(252) * moyenne(R_journalier)
             / ecart_type(R_journalier)

Le taux sans risque est fixe a zero.

Drawdown :

    DD(t) = 100 * (Capital(t) / Sommet(t) - 1)

Exposition :

    Exposition = 100 * moyenne(Position(t))

Capital initial : 100 000 USD.

La comparaison B08 conserve les memes predictions
MLP, seuils et couts de transaction.

Seul le modele de risque varie entre GARCH,
GJR-GARCH et GRU, sans reoptimisation sur le test.
