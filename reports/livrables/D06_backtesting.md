# D06 - Strategie intelligente hybride

## Objectifs

- Integrer les ameliorations D03, D04 et D05.
- Combiner les previsions de rendement et de risque.
- Evaluer l'apport du filtre de classification.
- Optimiser les seuils de decision sur validation.
- Comparer les strategies a Buy and Hold et Cash.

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

## Strategies comparees

- S0 : Ridge + Logistic + GARCH.
- S1 : Prophet + MLP classification + GARCH.
- S2 : MLP regression + MLP classification + GARCH.
- S3 : MLP regression + MLP classification + GRU.
- S4 : Prophet et MLP regression + MLP classification + GRU.
- S5 : MLP regression + GRU sans classification.
- Buy and Hold.
- Cash.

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
