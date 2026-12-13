# D09 — Reproductibilité et validation logicielle

## 1. Objectif

Garantir la reproductibilité des prédictions,
la stabilité du pipeline et la fiabilité des
composants testés du projet B08 EEM QuantLab.

## 2. Environnement technique

- Python 3.11.18
- Conda : quantlab_d03
- Dépendances versionnées dans requirements.txt
- Gestion des versions avec Git et GitHub
- Graine 42 utilisée dans les expérimentations concernées

## 3. Installation

    conda create -n quantlab_d03 python=3.11 -y
    conda activate quantlab_d03
    python -m pip install -r requirements.txt

## 4. Exécution des tests

    python -m pytest tests/ -q

Résultats observés :

- Tests exécutés : 53
- Tests réussis : 53
- Tests échoués : 0
- Taux de réussite : 100 %
- Temps d'exécution : 2,61 secondes

## 5. Reproductibilité des prédictions

    python src/reproducibility_d08.py

Comparaison sur 64 observations historiques.

| Indicateur | Erreur absolue maximale | Statut |
|---|---:|---|
| MLP | 2,22e-16 | OK |
| GRU | 2,38e-07 | OK |
| VaR 95 % | 2,07e-07 | OK |
| VaR 99 % | 3,57e-07 | OK |

Les prédictions respectent les tolérances numériques
définies dans le script de reproductibilité.

## 6. Validation du portefeuille

Les tests couvrent notamment :

- Initialisation du capital.
- Persistance de l'état.
- Achat fictif.
- Vente fictive.
- Conservation du portefeuille.
- Calcul des frais.
- Prévention des doubles exécutions.

Les tests utilisent des données synthétiques et des
répertoires temporaires.

## 7. Lancement du dashboard

    python -m streamlit run app.py

## 8. Lancement du pipeline prospectif

    bash scripts/run_d08.sh

Le chemin local du projet et celui de Python doivent
être adaptés à la machine utilisée.

## 9. Limites

La réussite des tests ne garantit pas l'absence
de toutes les anomalies possibles.

L'installation complète sur une nouvelle machine
reste à vérifier.

La collecte des cinq séances prospectives D08
reste à terminer.

## 10. Conclusion

Les 53 tests automatisés sont réussis.
La reproductibilité numérique des 64 prédictions
historiques est validée.

## 11. Validation complementaire B08

Campagne complete du 13/12/2026 :

| Suite | Tests reussis |
|---|---:|
| D06 | 13 |
| D08 | 23 |
| Portefeuille | 5 |
| Asymetrie B08 | 12 |
| Total | 53 |

Les 12 nouveaux tests couvrent notamment :

- Recurrences GARCH et GJR-GARCH.
- Asymetrie des chocs.
- Calcul de la VaR et de l'ES Student.
- Exceptions et coherence des mesures de risque.
- Separation chronologique.
- Alignement des dates de signal.
- Concordance des rapports D04 et D06.
- Conservation des seuils de decision.
- Reproduction de S5-GRU.
- Comparaison des actions de trading.
- Coherence des indicateurs financiers controles.

Commande :

    python -m pytest tests/ -v

Resultat observe : 53 passed in 2.61s.

Commit des tests : cc196fb.

Ces controles portent principalement sur la
coherence des resultats et leur integration.
Ils ne constituent pas une preuve exhaustive
d'absence de fuite temporelle ou d'anomalie.
