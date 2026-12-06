# D06 - Strategie de trading et backtesting

## 1. Objectif

Developper un moteur de trading simule sur l'ETF EEM
en exploitant les previsions des livrables D04 et D05.

## 2. Modeles utilises

- Ridge : prevision du rendement.
- Logistic Regression : probabilite de hausse.
- GARCH(1,1) Student : prevision du risque et VaR.

## 3. Regles de trading

Conditions d'achat :

- Rendement prevu superieur a 0.20 %.
- Probabilite de hausse superieure ou egale a 55 %.
- VaR 95 % inferieure ou egale a 2 %.
- Absence de position ouverte.

La position est vendue si les conditions
ne sont plus satisfaites.

Sinon, le signal est HOLD.

## 4. Configuration

- Capital initial : 100 000 USD.
- Frais : 0.05 % par transaction.
- Slippage : 0.05 % par transaction.
- Exposition maximale : 100 %.
- Vente a decouvert interdite.
- Effet de levier interdit.
- Signal a la cloture de J.
- Execution a l'ouverture de J+1.
- Taux sans risque : 0 %.
- Annualisation : 252 seances.

## 5. Resultats

| Indicateur | Validation | Test final |
|---|---:|---:|
| Observations | 502 | 459 |
| Capital final USD | 101531.58 | 99562.90 |
| Rendement net | 1.53 % | -0.44 % |
| Buy-and-Hold | 14.57 % | 49.93 % |
| Cash | 0 % | 0 % |
| Volatilite annualisee | 2.12 % | 4.14 % |
| Sharpe Ratio | 0.3700 | -0.0371 |
| Max Drawdown | 2.08 % | 6.86 % |
| VaR historique 95 % | 0 % | 0 % |
| ES historique 95 % | 0.2569 % | 0.3710 % |
| Transactions | 34 | 22 |
| Exposition moyenne | 3.39 % | 2.40 % |

## 6. Sensibilite aux couts

| Scenario | Validation | Test final |
|---|---:|---:|
| Couts normaux | 1.53 % | -0.44 % |
| Couts doubles adaptatifs | -0.12 % | 0 % |
| Couts doubles a signaux fixes | -1.86 % | -2.60 % |

La strategie est sensible aux couts de transaction.

## 7. Tests techniques

13 tests automatises executes avec succes.

- Verification des signaux BUY, SELL et HOLD.
- Verification des seuils de decision.
- Absence de levier et de vente a decouvert.
- Respect du calendrier d'execution.
- Verification des frais et du slippage.
- Controle de l'exposition maximale.
- Independance des signaux vis-a-vis des
  rendements reels du jour d'execution.
- Adaptation aux couts doubles.

## 8. Graphiques

Les six graphiques sont disponibles dans figures_D06/.

## 9. Limites

- Faible exposition au marche.
- Sensibilite aux couts de transaction.
- Rendement inferieur au Buy-and-Hold.
- Seuils choisis sans preuve d'optimalite.
- Previsions de cloture a cloture utilisees
  pour une execution a l'ouverture suivante.
- Utilisation de prix ajustes et de parts fractionnaires.
- Absence de liquidation forcee en fin de periode.
- Les tests du moteur ne prouvent pas a eux seuls
  l'absence de fuite dans toute la chaine de modelisation.

## 10. Conclusion

La strategie reduit la volatilite et le drawdown
par rapport au Buy-and-Hold.

Cependant, elle ne surperforme pas les benchmarks
sur le test final.

La faible exposition explique une grande partie
de la reduction du risque.

Les resultats du test final sont conserves sans
reajustement des parametres.

