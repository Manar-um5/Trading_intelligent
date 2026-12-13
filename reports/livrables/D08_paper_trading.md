# D08 — Industrialisation et automatisation

## 1. Objectif

Industrialiser le pipeline de prediction et de
generation de signaux pour l'ETF EEM, en utilisant
SPY comme benchmark.

Le pipeline fonctionne exclusivement en mode
Paper Trading, sans execution d'ordres reels.

## 2. Architecture

Yahoo Finance
    -> Collecte EEM et SPY
    -> Validation et synchronisation
    -> Feature Engineering
    -> Controle de fraicheur
    -> Inference MLP et GRU
    -> Calcul VaR 95 % et 99 %
    -> Moteur de decision S5
    -> Signal BUY / HOLD / SELL
    -> Journalisation et monitoring

## 3. Composants

- market_data_d08.py : collecte et validation
- features_d08.py : calcul des 15 features
- prediction_d08.py : inference des modeles
- decision_d08.py : moteur de decision S5
- calendar_d08.py : calendrier NYSE et fraicheur
- pipeline_d08.py : orchestration
- portfolio_d08.py : gestion du portefeuille fictif persistant
- reproducibility_d08.py : validation numerique
- pipeline_d08.json : configuration figee
- run_d08.sh : automatisation
- test_d08.py : tests unitaires

## 4. Strategie retenue

S5_MLP_GRU_Sans_Classification

- Regression : MLP
- Prevision de volatilite : GRU
- Rendement prevu strictement superieur a 0.2 %
- VaR 95 % inferieure ou egale a 2.5 %
- Exposition maximale : 100 %
- Vente a decouvert interdite
- Effet de levier interdit
- Parametres figes
- Aucun reentrainement automatique

## 5. Execution

Depuis la racine du projet :

    python src/pipeline_d08.py

Avec actualisation des donnees :

    python src/pipeline_d08.py --refresh

Simulation avec une position ouverte :

    python src/pipeline_d08.py --in-position

Execution automatisee :

    ./scripts/run_d08.sh

Le script doit etre adapte aux chemins locaux
de Python et du projet sur une autre machine.

## 6. Planification

Cron : 0 8 * * 1-5

Execution du lundi au vendredi a 08h00,
selon le fuseau horaire local de la machine.

Le calendrier NYSE controle la derniere seance
cloturee et la prochaine ouverture.

La machine doit etre allumee, reveillee et
connectee a Internet.

## 7. Monitoring et tracabilite

- Rapports JSON horodates
- Journal des signaux CSV
- Logs du pipeline
- Logs Cron
- Controle des donnees invalides
- Controle de fraicheur
- Protection anti-doublons successifs
- Verrou des executions via le script shell

## 8. Reproductibilite scientifique

Comparaison sur 64 observations historiques
du jeu de test avec les resultats D04 et D05.

Erreurs absolues maximales :

- MLP : 2.22e-16
- Variance GRU : 2.38e-07
- VaR 95 % : 2.07e-07
- VaR 99 % : 3.57e-07

Les quatre controles numeriques sont valides.

## 9. Tests

- D06 : 13 tests reussis
- D08 : 23 tests reussis
- Portefeuille persistant : 5 tests reussis
- Asymetrie B08 : 12 tests reussis
- Total : 53/53
- Taux de reussite : 100 %

Commande :

    python -m pytest tests/ -v

## 10. Validation operationnelle

Date de validation : 13 decembre 2026.

- EEM : 2249 seances
- SPY : 2249 seances
- Features : 2229 observations
- Derniere seance : 11 decembre 2026
- Execution cible : 14 decembre 2026
- Rendement MLP : 0.136869 %
- Volatilite GRU : 2.427463 %
- VaR 95 % : 4.618474 %
- VaR 99 % : 7.987452 %
- Signal : HOLD
- Exposition cible : 0 %
- Aucun ordre execute

## 11. Limites

- Aucune execution financiere reelle.
- Persistance du portefeuille validee par 5 tests sur donnees synthetiques.
- Le script run_d08.sh appelle portfolio_d08.py pour la gestion du portefeuille persistant.
- Dependances aux donnees Yahoo Finance.
- Risque de revisions des donnees historiques.
- Performances historiques non garanties dans le futur.
- Absence de reentrainement automatique.
- Protection concurrente limitee au script shell.
- Risque de verrou residuel apres un arret brutal.
- Absence de reprise transactionnelle des rapports.
- Execution Cron effective encore a observer.
- Le telechargement utilise une date de fin exclusive.
  Une execution le jour meme apres la cloture peut
  necessiter une adaptation de cette date.

## 12. Conclusion

Le pipeline operationnel a ete valide manuellement
de bout en bout, avec generation de signaux,
controle des risques, reproductibilite numerique,
journalisation et planification automatique.

## 13. Journal historique du Paper Trading

Rejeu historique de la strategie S5 sur 64 seances.

Les resultats proviennent du backtesting D06.

Il ne s'agit pas d'une execution prospective.

| Date signal | Execution | MLP (%) | VaR 95 (%) | Action | Exposition (%) | Couts ($) | P&L ($) | Capital ($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-07-31 | 2026-08-03 | 0.7182 | 3.1308 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-03 | 2026-08-04 | -0.2791 | 2.9894 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-04 | 2026-08-05 | 0.3057 | 2.6474 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-05 | 2026-08-06 | 0.3712 | 2.7769 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-06 | 2026-08-07 | 0.3202 | 3.1766 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-07 | 2026-08-10 | 0.1118 | 3.0185 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-10 | 2026-08-11 | -0.1745 | 2.5786 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-11 | 2026-08-12 | 0.1541 | 2.5465 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-12 | 2026-08-13 | 0.1766 | 2.2290 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-13 | 2026-08-14 | -0.1222 | 2.0755 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-14 | 2026-08-17 | -0.0172 | 2.1116 | HOLD | 0 | 0.00 | 0.00 | 100000.00 |
| 2026-08-17 | 2026-08-18 | 0.2785 | 2.0159 | BUY | 100 | 99.93 | -1143.86 | 98856.14 |
| 2026-08-18 | 2026-08-19 | 0.1024 | 2.5535 | SELL | 0 | 100.66 | 1730.02 | 100586.15 |
| 2026-08-19 | 2026-08-20 | -0.2061 | 3.2263 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-20 | 2026-08-21 | -0.2481 | 2.6885 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-21 | 2026-08-24 | -0.1986 | 2.3113 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-24 | 2026-08-25 | 0.1604 | 2.6287 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-25 | 2026-08-26 | 0.2253 | 2.7501 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-26 | 2026-08-27 | -0.1199 | 2.3526 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-27 | 2026-08-28 | 0.0981 | 2.1861 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-28 | 2026-08-31 | 0.1662 | 2.1404 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-08-31 | 2026-09-01 | 0.0491 | 2.1356 | HOLD | 0 | 0.00 | 0.00 | 100586.15 |
| 2026-09-01 | 2026-09-02 | 0.2417 | 1.9139 | BUY | 100 | 100.51 | 410.87 | 100997.03 |
| 2026-09-02 | 2026-09-03 | -0.0040 | 1.7407 | SELL | 0 | 100.85 | -221.18 | 100775.85 |
| 2026-09-03 | 2026-09-04 | -0.0965 | 1.5762 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-04 | 2026-09-08 | -0.0276 | 1.5493 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-08 | 2026-09-09 | -0.0560 | 1.5964 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-09 | 2026-09-10 | -0.0385 | 1.7305 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-10 | 2026-09-11 | 0.0547 | 2.0229 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-11 | 2026-09-14 | -0.1641 | 2.4440 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-14 | 2026-09-15 | -0.3822 | 2.8141 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-15 | 2026-09-16 | 0.2352 | 3.3283 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-16 | 2026-09-17 | -0.0192 | 2.8399 | HOLD | 0 | 0.00 | 0.00 | 100775.85 |
| 2026-09-17 | 2026-09-18 | 0.2020 | 2.2801 | BUY | 100 | 100.70 | 185.48 | 100961.33 |
| 2026-09-18 | 2026-09-21 | -0.1200 | 2.1050 | SELL | 0 | 102.83 | 1795.00 | 102756.33 |
| 2026-09-21 | 2026-09-22 | -0.0282 | 2.0889 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-09-22 | 2026-09-23 | 0.1599 | 2.0642 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-09-23 | 2026-09-24 | -0.1256 | 2.5842 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-09-24 | 2026-09-25 | 0.0520 | 2.9441 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-09-25 | 2026-09-28 | -0.0883 | 2.4297 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-09-28 | 2026-09-29 | 0.1339 | 2.2684 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-09-29 | 2026-09-30 | 0.0015 | 2.3613 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-09-30 | 2026-10-01 | 0.1563 | 2.1917 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-01 | 2026-10-02 | -0.0526 | 2.1023 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-02 | 2026-10-05 | 0.0339 | 1.8566 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-05 | 2026-10-06 | -0.0497 | 1.6576 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-06 | 2026-10-07 | -0.1312 | 1.8755 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-07 | 2026-10-08 | -0.1893 | 2.2247 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-08 | 2026-10-09 | 0.0536 | 2.3200 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-09 | 2026-10-12 | -0.0870 | 2.4498 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-12 | 2026-10-13 | -0.2614 | 2.2730 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-13 | 2026-10-14 | -0.0935 | 2.3072 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-14 | 2026-10-15 | 0.1426 | 2.4214 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-15 | 2026-10-16 | 0.6063 | 2.6173 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-16 | 2026-10-19 | 0.1030 | 2.5187 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-19 | 2026-10-20 | 0.2362 | 2.5356 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-20 | 2026-10-21 | -0.1591 | 2.1598 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-21 | 2026-10-22 | 0.1610 | 1.9599 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-22 | 2026-10-23 | 0.0110 | 2.5007 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-23 | 2026-10-26 | 0.2076 | 3.1936 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-26 | 2026-10-27 | -0.4725 | 2.8014 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-27 | 2026-10-28 | -0.0366 | 2.3372 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-28 | 2026-10-29 | -0.0352 | 1.9831 | HOLD | 0 | 0.00 | 0.00 | 102756.33 |
| 2026-10-29 | 2026-10-30 | 0.8081 | 2.2799 | BUY | 100 | 102.68 | -437.93 | 102318.40 |

## 14. Journal des transactions

| Date | Action | Frais ($) | Slippage ($) | Capital ($) |
| --- | --- | --- | --- | --- |
| 2026-08-18 | BUY | 49.98 | 49.95 | 98856.14 |
| 2026-08-19 | SELL | 50.32 | 50.34 | 100586.15 |
| 2026-09-02 | BUY | 50.27 | 50.24 | 100997.03 |
| 2026-09-03 | SELL | 50.41 | 50.44 | 100775.85 |
| 2026-09-18 | BUY | 50.36 | 50.34 | 100961.33 |
| 2026-09-21 | SELL | 51.40 | 51.43 | 102756.33 |
| 2026-10-30 | BUY | 51.35 | 51.33 | 102318.40 |

## 15. Bilan financier historique

| Indicateur | Resultat |
| --- | --- |
| Capital initial | 100000 USD |
| Capital final | 102318.40 USD |
| Rendement net | 2.3184 % |
| Transactions | 7 |
| Couts cumules | 708.16 USD |
| Exposition moyenne | 6.25 % |

![Evolution du capital](../final/figures/D06_01_capital_test.png)

## 16. Journal operationnel

Executions manuelles de validation du pipeline le 13 decembre 2026.

| Horodatage UTC | Date signal | MLP (%) | Volatilite (%) | VaR 95 (%) | VaR 99 (%) | Signal |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-13T09:56:54.838822+00:00 | 2026-12-11 | 0.1369 | 2.4275 | 4.6185 | 7.9875 | HOLD |
| 2026-12-13T10:15:24.129733+00:00 | 2026-12-11 | 0.1369 | 2.4275 | 4.6185 | 7.9875 | HOLD |
| 2026-12-13T10:18:45.804882+00:00 | 2026-12-11 | 0.1369 | 2.4275 | 4.6185 | 7.9875 | HOLD |

Les trois executions correspondent au meme signal du 11 decembre.

Elles ne constituent pas trois nouvelles seances de trading.

La decision HOLD respecte les seuils de rendement et de risque.

Aucun ordre reel n'a ete execute.
