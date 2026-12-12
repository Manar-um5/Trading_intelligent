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

- 13 tests unitaires existants reussis.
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
