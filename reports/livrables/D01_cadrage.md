# D01 — Cadrage du projet B08 EEM QuantLab

## 1. Présentation

Le projet B08 EEM QuantLab consiste à développer
une plateforme d'aide à la décision financière
fondée sur la prévision des rendements,
la modélisation du risque et le trading algorithmique.

## 2. Problématique scientifique officielle B08

L’asymétrie des chocs affecte-t-elle la fiabilité
des mesures de risque et les décisions sur
marchés émergents ?

### Expérience distinctive

Comparer GARCH symétrique à une extension
asymétrique, lorsque celle-ci est statistiquement
justifiée.

### Angle de discussion

Asymétrie et couverture de la VaR.

Source : Cahier commun Quant Lab,
Tawfik Masrour, novembre 2026, pages 3 et 4.

## 3. Objectifs

- Collecter et contrôler les données financières.
- Prévoir les rendements de EEM.
- Évaluer la contribution des variables explicatives.
- Comparer les modèles statistiques et neuronaux.
- Estimer la volatilité, la VaR et l'Expected Shortfall.
- Construire une stratégie quantitative.
- Évaluer sa sensibilité aux coûts de transaction.
- Développer un dashboard interactif.
- Automatiser un portefeuille fictif prospectif.
- Garantir la reproductibilité des expérimentations.

## 4. Périmètre

- Actif principal : EEM.
- Benchmark : SPY.
- Fréquence : quotidienne.
- Historique initial : janvier 2018 à octobre 2026.
- Capital fictif initial : 100 000 USD.
- Positions Long/Cash.
- Aucun levier ni vente à découvert.

## 5. Architecture fonctionnelle

Données financières
    -> Contrôle qualité
    -> Construction des variables
    -> Prévision des rendements
    -> Estimation du risque
    -> Génération des signaux
    -> Backtesting
    -> Dashboard
    -> Paper Trading prospectif

## 6. Technologies

- Python 3.11
- Pandas et NumPy
- Yahoo Finance
- Statsmodels
- Prophet
- Scikit-learn
- ARCH
- PyTorch
- Streamlit
- Plotly
- Pytest
- Git et GitHub

## 7. Organisation des livrables

| Livrable | Description |
|---|---|
| D01 | Cadrage |
| D02 | Données et qualité |
| D03 | Prévision des rendements |
| D04 | Modélisation du risque |
| D05 | Machine Learning et Deep Learning |
| D06 | Stratégies et Backtesting |
| D07 | Dashboard interactif |
| D08 | Paper Trading prospectif |
| D09 | Reproductibilité |
| D10 | Rapport final et soutenance |

## 8. Contraintes scientifiques

- Respect de la chronologie des données.
- Prévention des fuites temporelles.
- Sélection des modèles sur validation.
- Prise en compte des coûts de transaction.
- Comparaison avec des benchmarks.
- Analyse critique des performances.
- Reproductibilité des résultats.

## 9. Résultats attendus

Une plateforme quantitative permettant de comparer
les modèles prédictifs, d'évaluer les risques
et de simuler des décisions d'investissement
dans un environnement reproductible.

## 10. Limites du cadrage

La problématique B08 est confirmée par le cahier officiel.
La conformité du découpage temporel reste à confirmer.

Le projet constitue une expérimentation académique
et non un système de trading réel.
