# B08 — EEM QuantLab

## Intelligent Trading and Financial Risk Management

Projet academique — Master IDLD
Universite Mohammed V de Rabat
Faculte des Sciences de Rabat
Annee universitaire 2026-2027

## 1. Objectif du projet

Developper une plateforme intelligente de prevision
financiere, de gestion des risques et de simulation
de strategies de trading appliquees a l'ETF EEM,
avec SPY comme benchmark.

Le projet combine econometrie, Machine Learning,
Deep Learning, Business Intelligence et automatisation.

## 2. Architecture generale

Yahoo Finance
    -> Collecte et validation des donnees
    -> Analyse exploratoire
    -> Feature Engineering
    -> Prevision des rendements
    -> Prevision de volatilite
    -> Gestion des risques
    -> Strategie hybride
    -> Backtesting
    -> Dashboard interactif
    -> Pipeline operationnel automatise

## 3. Livrables

| Livrable | Description |
|---|---|
| D01 | Collecte des donnees EEM et SPY |
| D02 | Analyse exploratoire et audit |
| D03 | Prevision des rendements |
| D04 | Volatilite et gestion des risques |
| D05 | Machine Learning et Feature Engineering |
| D06 | Strategies hybrides et backtesting |
| D07 | Dashboard interactif Streamlit |
| D08 | Industrialisation et automatisation |

## 4. Modeles et methodes

### Prevision des rendements

- Baselines naives
- ARIMA
- SARIMA
- SARIMAX
- Facebook Prophet
- Ridge
- Random Forest
- MLP

### Classification directionnelle

- Regression logistique
- Random Forest
- MLP

### Prevision de volatilite

- ARCH
- GARCH
- GJR-GARCH
- LSTM
- GRU

### Gestion des risques

- Value at Risk (VaR 95 % et 99 %)
- Expected Shortfall (ES)
- Test de Kupiec
- Test de Christoffersen
- Maximum Drawdown
- Ratio de Sharpe

## 5. Methodologie scientifique

- Separation chronologique Train / Validation / Test
- Comparaison des historiques 2018, 2022 et 2024
- Construction de 15 variables explicatives
- Selection des groupes de features
- Validation croisee temporelle
- Selection des modeles sur la validation
- Controle des fuites temporelles
- Comparaison avec des baselines
- Evaluation des couts de transaction

Les resultats des nouvelles experiences sont
disponibles dans reports/experiments/.

## 6. Strategie hybride retenue

S5_MLP_GRU_Sans_Classification

- Prediction du rendement : MLP
- Prediction de volatilite : GRU
- Seuil de rendement : > 0.2 %
- Seuil de VaR 95 % : <= 2.5 %
- Exposition maximale : 100 %
- Aucun effet de levier
- Aucune vente a decouvert

### Resultats historiques sur le test final

Periode : aout a octobre 2026.
Nombre de seances : 64.

| Indicateur | Strategie S5 | Buy and Hold |
|---|---:|---:|
| Capital initial | 100000 USD | 100000 USD |
| Capital final | 102318.40 USD | 95668.35 USD |
| Rendement net | 2.32 % | -4.33 % |
| Ratio de Sharpe | 1.64 | -0.73 |
| Maximum Drawdown | 1.14 % | 11.66 % |

Ces resultats sont historiques et exploratoires.
Ils ne garantissent aucune performance future.

## 7. Dashboard interactif

Sept interfaces sont disponibles :

1. Market Data
2. Model Laboratory
3. Risk Management
4. Trading Strategy
5. Backtesting
6. Paper Trading
7. Model Training

## 8. Technologies

- Python
- Pandas et NumPy
- Scikit-learn
- Statsmodels
- ARCH
- PyTorch
- Prophet
- Streamlit
- Plotly
- Yahoo Finance
- Git et GitHub
- Cron

## 9. Installation

Python 3.11 recommande.

    conda create -n quantlab python=3.11
    conda activate quantlab
    pip install -r requirements.txt

## 10. Lancement du dashboard

    python -m streamlit run app.py

## 11. Pipeline operationnel D08

Execution avec actualisation des donnees :

    python src/pipeline_d08.py --refresh

Verification de reproductibilite :

    python src/reproducibility_d08.py

Le pipeline utilise des modeles deja entraines,
un calendrier boursier NYSE, des parametres figes,
des controles de fraicheur et des journaux
d'execution.

Aucun ordre financier reel n'est execute.

## 12. Validation technique

- Tests D06 : 13/13
- Tests D08 : 23/23
- Total : 36/36
- Rendu initial des interfaces Streamlit : 7/7
- Reproductibilite numerique : 64 observations

Commande des tests :

    python -m unittest discover -s tests -p "test_*.py" -v

## 13. Structure du projet

    B08_EEM_QuantLab/
    |-- app.py
    |-- configs/
    |-- dashboard/
    |-- data/
    |-- reports/
    |   |-- experiments/
    |   |-- operations/
    |-- scripts/
    |-- src/
    |-- tests/
    |-- requirements.txt
    |-- README.md

## 14. Documentation detaillee

- [D03 - Previsions](reports/experiments/D03/README.md)
- [D04 - Risques](reports/experiments/D04/README.md)
- [D05 - Machine Learning](reports/experiments/D05/README.md)
- [D06 - Trading](reports/experiments/D06/README.md)
- [D07 - Dashboard](reports/experiments/D07/README.md)
- [D08 - Automatisation](reports/operations/D08/README.md)

## 15. Limites et perspectives

- Faible previsibilite des rendements financiers.
- Taille limitee du jeu de test final.
- Faible exposition de la strategie retenue.
- Risque de surajustement des hyperparametres.
- Absence de garantie de rentabilite future.
- Absence de gestion persistante du portefeuille.
- Dependances aux donnees Yahoo Finance.
- Absence de reentrainement automatique.
- Automatisation locale dependante de la machine.

Perspectives :

- Validation sur des periodes plus longues.
- Evaluation sur plusieurs actifs.
- Walk-forward backtesting.
- Monitoring de la derive des modeles.
- Deploiement cloud.

## 16. Cadre academique

Ce projet est realise a des fins pedagogiques
et scientifiques. Il ne constitue pas un systeme
d'investissement financier reel.
