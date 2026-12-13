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

- Tests exécutés : 41
- Tests réussis : 41
- Tests échoués : 0
- Taux de réussite : 100 %
- Temps d'exécution : 3,18 secondes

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

Les 41 tests automatisés sont réussis.
La reproductibilité numérique des 64 prédictions
historiques est validée.
