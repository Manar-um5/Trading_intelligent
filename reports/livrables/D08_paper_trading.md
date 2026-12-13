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

