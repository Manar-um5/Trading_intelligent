# D04 — Prévision de volatilité et gestion des risques

## 1. Objectif

Comparer les modèles économétriques et Deep Learning pour prévoir la volatilité de EEM, puis mesurer le risque de perte. Étudier en particulier l'asymétrie des chocs, question centrale du sujet B08.

> **Explication simple :** D03 prévoit le rendement de demain. D04 estime l'ampleur des fluctuations possibles, indépendamment de leur direction. Une prévision positive ne signifie pas que le risque est faible.

## 2. Modèles et protocole expérimental

| Modèle | Principe |
|---|---|
| ARCH(1) | Utilise le choc précédent pour estimer la variance. |
| GARCH(1,1) | Utilise le choc précédent et la variance précédente. |
| GJR-GARCH(1,1,1) | Distingue les effets des chocs positifs et négatifs. |
| LSTM | Réseau récurrent avec mémoire et trois portes. |
| GRU | Réseau récurrent avec deux portes principales. |

Trois historiques (2018, 2022, 2024), soit 15 configurations. Séparation chronologique Train / Validation / Test, validation de 63 séances et test de 64 séances. Prévision glissante à un jour, normalisation ajustée sur l'entraînement uniquement, sélection selon QLIKE et réentraînement final sur Train + Validation.

> **Explication simple :** nous comparons les modèles sur les mêmes périodes pour déterminer lequel estime le mieux le risque. Les réseaux utilisent les 20 derniers rendements pour prévoir la variance de la séance suivante.

## 3. Fondements mathématiques des modèles économétriques

Variance conditionnelle :

$$\epsilon_t=\sigma_t z_t,\qquad h_t=\sigma_t^2$$

La volatilité est l'écart-type conditionnel, soit la racine carrée de la variance.

### ARCH

$$h_t=\omega+\sum_{i=1}^{q}\alpha_i\epsilon_{t-i}^2$$

### GARCH

$$h_t=\omega+\alpha\epsilon_{t-1}^2+\beta h_{t-1}$$

### GJR-GARCH

$$h_t=\omega+\alpha\epsilon_{t-1}^2+\gamma I(\epsilon_{t-1}<0)\epsilon_{t-1}^2+\beta h_{t-1}$$

| Paramètre | Explication |
|---|---|
| ω | Niveau de base de la variance |
| α | Réaction au choc précédent |
| β | Persistance de la variance |
| γ | Effet supplémentaire d'un choc négatif |

> **Exemple simple :** deux chocs de même amplitude, +5 et −5, ont le même effet dans GARCH car leur carré est identique. Dans GJR-GARCH, le choc négatif reçoit un poids α + γ, contre α pour le choc positif. Si γ est positif, le choc négatif augmente davantage la variance prévue.

## 4. Deep Learning : LSTM et GRU

![Architecture LSTM et GRU](../final/figures/D04_architecture_lstm_gru.png)

```mermaid
flowchart TD
 A[20 rendements EEM normalisés] --> B[LSTM ou GRU]
 B --> C[Dernier état récurrent]
 C --> D[Couche linéaire]
 D --> E[Softplus]
 E --> F[Variance prévue pour la prochaine séance]
```

LSTM possède trois portes : oubli, entrée et sortie, et une mémoire interne. GRU possède deux portes : réinitialisation et mise à jour.

### Équations LSTM

$$f_t=\operatorname{sigmoid}(W_fx_t+U_fh_{t-1}+b_f)$$
$$i_t=\operatorname{sigmoid}(W_ix_t+U_ih_{t-1}+b_i)$$
$$o_t=\operatorname{sigmoid}(W_ox_t+U_oh_{t-1}+b_o)$$
$$g_t=\tanh(W_gx_t+U_gh_{t-1}+b_g)$$
$$C_t=f_t\odot C_{t-1}+i_t\odot g_t$$
$$h_t=o_t\odot\tanh(C_t)$$

### Équations GRU (convention PyTorch)

$$r_t=\operatorname{sigmoid}(W_rx_t+b_r+U_rh_{t-1}+c_r)$$
$$z_t=\operatorname{sigmoid}(W_zx_t+b_z+U_zh_{t-1}+c_z)$$
$$n_t=\tanh(W_nx_t+b_n+r_t\odot(U_nh_{t-1}+c_n))$$
$$h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}$$

Dans ces équations, h désigne l'état caché du réseau, et non la variance conditionnelle des modèles économétriques.

### Hyperparamètres

| Paramètre | LSTM et GRU |
|---|---|
| Lookback | 20 |
| Input size | 1 |
| Hidden size | 32 |
| Couches récurrentes | 1 |
| Epochs | 50 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimiseur | Adam |
| Loss | QLIKE |
| Activation | Softplus |
| Seed | 42 |

Gradient clipping utilisé. Pas d'Early Stopping.

### Construction des séquences

$$x_t=\frac{r_t-\overline r_{train}}{s_{train}}$$
$$y_{t+1}=r_{t+1}^2$$
$$\widehat h_{t+1}=\operatorname{Softplus}(Wh+b)+10^{-6}$$
$$\operatorname{Softplus}(x)=\ln(1+e^x)$$

La cible est le rendement suivant au carré, proxy de variance réalisée. Softplus et la constante positive assurent une sortie positive. Le GRU final est réentraîné depuis 2018 sur Train + Validation, sans utiliser le test pour la normalisation.

> **Explication simple :** le réseau reçoit une fenêtre de 20 séances, apprend les relations temporelles et produit une estimation positive de la variance de demain. Il ne prévoit pas directement une hausse ou une baisse.

## 5. Métriques et résultats

$$QLIKE=\frac1n\sum_t\left(\ln(\widehat h_t)+\frac{r_t^2}{\widehat h_t}\right)$$

QLIKE est une fonction de perte adaptée à l'évaluation de la variance. RMSE et MAE complètent la comparaison. Plus ces scores sont faibles, mieux c'est.

### Validation

| Modèle | Historique | QLIKE |
|---|---:|---:|
| **GRU** | 2018 | **2.773351** |
| GARCH | 2022 | 2.813678 |
| GJR-GARCH | 2022 | 2.955517 |
| LSTM | 2018 | 3.004956 |
| ARCH | 2018 | 3.638681 |

![QLIKE validation](../final/figures/D04_01_qlike_validation.png)

### Test final

| Modèle | QLIKE | RMSE | MAE |
|---|---:|---:|---:|
| GARCH 2022 | **1.622089** | **2.415627** | 1.880875 |
| GRU 2018 | 1.702346 | 2.437984 | **1.784932** |

![Volatilité test](../final/figures/D04_02_volatilite_test.png)

> **Interprétation :** GRU est sélectionné selon le QLIKE de validation. GARCH obtient un meilleur QLIKE et RMSE en test, GRU un meilleur MAE. Le Deep Learning ne surpasse donc pas systématiquement les modèles économétriques. La sélection initiale est conservée pour ne pas optimiser sur le test.

## 6. Gestion des risques : VaR et Expected Shortfall

$$VaR_{c,t}=-\mu_t-\sigma_t q_{1-c}$$
$$ES_{c,t}=-\mu_t-\sigma_t E[Z\mid Z<q_{1-c}]$$

Innovations de Student standardisées à variance unitaire pour les calculs de risque.

> **Exemple fictif :** une VaR 95 % de 2 % signifie que le modèle estime à 5 % la probabilité d'une perte supérieure à 2 % sur une séance. Un ES 95 % de 3 % signifie que la perte moyenne estimée dans cette queue de distribution est de 3 %. La VaR n'est pas une perte maximale garantie.

Une exception se produit lorsque :

$$r_t<-VaR_{c,t}$$

| Test | Objectif |
|---|---|
| Kupiec | Vérifier la fréquence des exceptions |
| Christoffersen (indépendance) | Vérifier si les exceptions se regroupent |
| Couverture conditionnelle | Vérifier conjointement fréquence et indépendance |

À 95 %, GRU présente 5 exceptions et GARCH 6. À 99 %, aucune exception pour les deux. Les tests disponibles ne rejettent pas les modèles au seuil de 5 %, ce qui ne prouve pas leur validité.

![VaR 95 %](../final/figures/D04_03_VaR_95.png)

![VaR 99 %](../final/figures/D04_03_VaR_99.png)

## 7. Étude centrale B08 : asymétrie des chocs

### Significativité statistique

Hypothèses : H0 : γ = 0 ; H1 : γ ≠ 0.

Sur l'échantillon initial de 1258 observations :

| Indicateur | Résultat |
|---|---:|
| Gamma | 0.142806 |
| P-value robuste | 0.000102 |
| IC 95 % | [0.070767 ; 0.214845] |
| Test LR asymptotique | 17.095521 |
| P-value LR | 0.00003555 |

| Critère | GARCH | GJR-GARCH |
|---|---:|---:|
| AIC | 4166.495914 | 4151.400392 |
| BIC | 4192.182306 | 4182.224063 |

> **Interprétation :** la p-value est inférieure à 0.05, donc H0 est rejetée au seuil de 5 %. Gamma est positif : les chocs négatifs ont un effet supplémentaire sur la variance. AIC et BIC plus faibles favorisent GJR-GARCH sur cet échantillon d'estimation.

Le coefficient des chocs négatifs est environ 5.69 fois celui des chocs positifs en estimation ponctuelle. Ce ratio ne possède pas d'intervalle de confiance et alpha seul n'est pas significatif. Il ne signifie pas que la volatilité totale est multipliée par 5.69.

### Comparaison sur un historique commun

Estimation de janvier 2022 au 31 juillet 2026. Test du 3 août au 30 octobre 2026 (64 observations).

| Modèle | QLIKE | RMSE | MAE |
|---|---:|---:|---:|
| GARCH | 1.622089 | 2.415627 | **1.880875** |
| GJR-GARCH | **1.616883** | **2.406100** | 1.899823 |

Gamma = 0.102352 ; p-value robuste = 0.003627. Le gain relatif de QLIKE est d'environ 0.32 %. La significativité des gains prédictifs n'est pas démontrée.

### Impact sur la VaR et l'ES

| Modèle | VaR 95 % moyenne | ES 95 % moyenne | Exceptions |
|---|---:|---:|---:|
| GARCH | 2.149749 | 2.989713 | 6 |
| GJR-GARCH | 2.215489 | 3.053544 | 6 |

![Comparaison asymétrie](../final/figures/D04_04_asymetrie_risque.png)

Les deux modèles ont les mêmes résultats de couverture à 95 % : Kupiec p = 0.149801 ; Christoffersen p = 0.306641 ; couverture conditionnelle p = 0.210203. À 99 %, aucune exception ; le test d'indépendance n'est pas calculable en l'absence de transitions suffisantes.

> **Conclusion B08 :** l'asymétrie est statistiquement significative dans les échantillons d'estimation examinés. Elle augmente les estimations moyennes de risque dans cette expérience, mais n'améliore pas la couverture observée. Sa supériorité prédictive n'est pas démontrée.

## 8. Limites

- Validation et test limités à 63 et 64 observations.
- Faible puissance statistique du backtesting à 99 %.
- ES évalué descriptivement, sans validation statistique formelle.
- Calibration GRU issue du modèle initial.
- Absence d'Early Stopping.
- Vérification chronologique des CSV à confirmer.
- Échantillons d'estimation qui se recouvrent ; test déjà consulté. Conclusions exploratoires.

## 9. Reproductibilité

```bash
python src/gjr_garch_d04.py
python src/asymmetry_experiment_d04.py
```

Rapports : `reports/experiments/D04/D04_B08_*.csv`.

Sources : [deep_volatility_d04.py](../../src/deep_volatility_d04.py), [final_gru_d04.py](../../src/final_gru_d04.py).

## 10. Conclusion pour la soutenance

> Nous avons comparé cinq familles de modèles de volatilité sur trois historiques. GRU obtient le meilleur QLIKE en validation, tandis que GARCH reste compétitif en test. L'étude spécifique B08 montre que les chocs négatifs ont un effet supplémentaire statistiquement significatif sur la variance. Toutefois, intégrer cette asymétrie ne garantit pas une meilleure prévision hors échantillon. Les estimations de risque obtenues serviront ensuite à la construction et à la comparaison des stratégies de trading.
