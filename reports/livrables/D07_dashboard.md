# D07 — Dashboard interactif QuantLab

## 1. Objectif

Mettre à disposition une interface interactive permettant
d'explorer les données financières, les modèles prédictifs,
les risques et les stratégies de trading du projet EEM QuantLab.

## 2. Architecture du dashboard

Le dashboard Streamlit comprend sept interfaces :

1. Market Data
2. Model Laboratory
3. Risk Management
4. Trading Strategy
5. Backtesting
6. Paper Trading
7. Model Training

## 3. Intégration des améliorations scientifiques

- D03 : intégration de Facebook Prophet.
- D04 : comparaison ARCH, GARCH, GJR-GARCH, LSTM et GRU.
- D05 : comparaison des historiques, groupes de variables,
  modèles de régression et modèles de classification.
- D06 : comparaison des stratégies hybrides et benchmarks.
- D07 : visualisation interactive des résultats précédents.

## 4. Entraînement interactif

Sept modèles disponibles :

- Naif
- ARIMA
- Prophet
- Ridge
- Logistic Regression
- Random Forest
- MLP

Les entraînements de démonstration utilisent des données
historiques avec séparation chronologique.

Les résultats sont enregistrés séparément dans
reports/demo_training/ sans modifier les résultats officiels.

## 5. Actualisation des données

Source : Yahoo Finance via yfinance.

Les actifs EEM et SPY peuvent être actualisés depuis
l'interface Market Data.

Contrôles réalisés :

- Présence des colonnes obligatoires.
- Absence de valeurs manquantes.
- Absence de dates dupliquées.
- Prix strictement positifs.
- Volumes non négatifs.

Les snapshots sont enregistrés dans data/updates/.
Les données historiques officielles restent inchangées.

### Validation SPY

- Nombre de séances : 2249.
- Première séance : 02/01/2018.
- Dernière séance : 11/12/2026.
- Actualisation : réussie.

## 6. Paper Trading

Deux modes historiques sont disponibles :

- Stratégie historique Ridge + Logistic + GARCH.
- Stratégie S5 : MLP + GRU.

La stratégie S5 a été sélectionnée sur la validation D06.

Paramètres :

- Rendement prévu supérieur à 0.20 %.
- VaR 95 % inférieure ou égale à 2.50 %.
- Capital initial : 100000 USD.

Résultats du rejeu historique :

| Indicateur | Résultat |
|---|---:|
| Séances | 64 |
| Capital initial | 100000 USD |
| Capital final | 102318.40 USD |
| Rendement net | +2.3184 % |
| Transactions | 7 |
| Sharpe | 1.6354 |
| Max Drawdown | 1.1439 % |

Le rejeu progressif et la réinitialisation ont été testés.
Le capital final correspond au backtesting D06.

## 7. Installation et lancement

Environnement utilisé : Python 3.11, conda quantlab_d03.

Les versions des dépendances principales sont disponibles
dans requirements.txt.

Lancement :

    conda activate quantlab_d03
    python -m streamlit run app.py

## 8. Limites

- Paper Trading est une simulation historique, non un
  système d'exécution d'ordres en temps réel.
- Les entraînements interactifs sont des démonstrations
  distinctes des expériences scientifiques officielles.
- La période de test S5 est courte et son exposition faible.
- Les performances historiques ne garantissent pas les
  performances futures.
- Yahoo Finance peut limiter temporairement les requêtes.
- L'actualisation des données ne déclenche pas automatiquement
  un nouvel entraînement ni une nouvelle décision de trading.
- La compatibilité de l'installation sur d'autres systèmes
  reste à vérifier.

Le traitement opérationnel des nouvelles séances relève du D08.
