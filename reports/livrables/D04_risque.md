# D04 — Prévision de volatilité et gestion des risques

## 1. Objectif

Comparer les modèles économétriques et Deep Learning pour prévoir la volatilité de EEM, puis mesurer le risque de perte. Étudier en particulier l'asymétrie des chocs, question centrale du sujet B08.

> **Explication simple :** D03 prévoit le rendement de demain. D04 estime l'ampleur des fluctuations possibles, indépendamment de leur direction. Une prévision positive ne signifie pas que le risque est faible.

### Comprendre la volatilité avant les modèles

Imaginez deux marchés : le premier varie de +0,2 %, −0,1 %, +0,3 % ; le second de +5 %, −4 %, +6 %. Le second est plus volatil, même si les variations positives et négatives peuvent se compenser. La variance mesure la dispersion au carré ; la volatilité est sa racine carrée. Par exemple, une variance prévue de 4 (% au carré) correspond à une volatilité de 2 %.

**À dire :** « Nous ne cherchons plus à prévoir la direction du marché, mais l'ampleur de ses fluctuations. »

### Variance, volatilité et rendement

| Notion | Signification | Unité si le rendement est en % |
|---|---|---|
| Rendement | Variation relative du prix | % |
| Variance conditionnelle | Dispersion prévue | %² |
| Volatilité conditionnelle | Racine carrée de la variance | % |

## 2. Modèles et protocole expérimental

| Modèle | Principe |
|---|---|
| ARCH(1) | Utilise le choc précédent pour estimer la variance. |
| GARCH(1,1) | Utilise le choc précédent et la variance précédente. |
| GJR-GARCH(1,1,1) | Distingue les effets des chocs positifs et négatifs. |
| LSTM | Réseau récurrent avec mémoire et trois portes. |
| GRU | Réseau récurrent avec deux portes principales. |

Les cinq modèles sont entraînés séparément : ils ne constituent pas un modèle hybride. Chacun produit sa propre prévision de variance, puis nous comparons leurs scores.

```mermaid
flowchart TD
 A[Données EEM] --> B[ARCH]
 A --> C[GARCH]
 A --> D[GJR-GARCH]
 A --> E[LSTM]
 A --> F[GRU]
 B --> G[Comparaison QLIKE]
 C --> G
 D --> G
 E --> G
 F --> G
 G --> H[GRU retenu en validation]
```

| Modèle | Depuis 2018 | Depuis 2022 | Depuis 2024 |
|---|---|---|---|
| ARCH | Oui | Oui | Oui |
| GARCH | Oui | Oui | Oui |
| GJR-GARCH | Oui | Oui | Oui |
| LSTM | Oui | Oui | Oui |
| GRU | Oui | Oui | Oui |

**5 modèles × 3 historiques = 15 configurations.** Les années indiquent le début de l'historique, et non l'horizon de prévision. Le but est de vérifier si un historique long ou récent est préférable. Séparation chronologique Train / Validation / Test, validation de 63 séances et test de 64 séances. Prévision glissante à un jour, normalisation ajustée sur l'entraînement uniquement, sélection selon QLIKE et réentraînement final sur Train + Validation.

> **Explication simple :** nous comparons les modèles sur les mêmes périodes pour déterminer lequel estime le mieux le risque. Les réseaux utilisent les 20 derniers rendements pour prévoir la variance de la séance suivante.

## 3. Fondements mathématiques des modèles économétriques

Variance conditionnelle :

$$
\epsilon_t=\sigma_t z_t,\qquad h_t=\sigma_t^2
$$

La volatilité est l'écart-type conditionnel, soit la racine carrée de la variance.

Un choc (epsilon) est l'écart entre le rendement observé et sa moyenne conditionnelle estimée. Un choc négatif n'est donc pas nécessairement identique à un rendement négatif.

### ARCH

$$
h_t=\omega+\sum_{i=1}^{q}\alpha_i\epsilon_{t-i}^2
$$

**Explication ARCH :** si le choc précédent est important, son carré est grand et la variance prévue augmente. ARCH(1) utilise un seul choc passé.

**Exemple fictif ARCH(1) :** avec ω = 0,1, α = 0,3 et un choc de −3 %, la variance prévue vaut 0,1 + 0,3 × 9 = 2,8 (%²). La volatilité correspondante est √2,8 = 1,67 %.

### GARCH

$$
h_t=\omega+\alpha\epsilon_{t-1}^2+\beta h_{t-1}
$$

**Explication GARCH :** le modèle conserve également une mémoire du niveau de variance précédent, grâce au coefficient bêta. Cela permet de représenter la persistance des périodes agitées.

**Exemple fictif GARCH :** avec les mêmes paramètres, β = 0,5 et une variance précédente de 2, la variance prévue devient 2,8 + 0,5 × 2 = 3,8 (%²), soit une volatilité de 1,95 %. Le terme supplémentaire représente la persistance du risque.

### GJR-GARCH

$$
h_t=\omega+\alpha\epsilon_{t-1}^2+\gamma I(\epsilon_{t-1}\lt 0)\epsilon_{t-1}^2+\beta h_{t-1}
$$

| Paramètre | Explication |
|---|---|
| ω | Niveau de base de la variance |
| α | Réaction au choc précédent |
| β | Persistance de la variance |
| γ | Effet supplémentaire d'un choc négatif |

> **Exemple simple :** deux chocs de même amplitude, +5 et −5, ont le même effet dans GARCH car leur carré est identique. Dans GJR-GARCH, le choc négatif reçoit un poids α + γ, contre α pour le choc positif. Si γ est positif, le choc négatif augmente davantage la variance prévue.

### Exemple comparatif de l'asymétrie

Paramètres fictifs communs : ω = 0,1 ; α = 0,03 ; β = 0,85 ; variance précédente = 2 ; γ = 0,14 pour GJR-GARCH.

| Choc | GARCH : variance | GJR-GARCH : variance |
|---|---:|---:|
| +5 % | 2,55 | 2,55 |
| −5 % | 2,55 | 6,05 |

Pour le choc négatif, le terme supplémentaire vaut 0,14 × 25 = 3,50. La fonction indicatrice vaut 1 pour un choc négatif, 0 sinon. Cet exemple illustre le mécanisme et ne constitue pas un résultat estimé sur EEM.

## 4. Deep Learning : LSTM et GRU

### Pourquoi deux réseaux ?

Les modèles économétriques imposent une forme d'équation de variance. Les réseaux récurrents apprennent des relations temporelles non linéaires à partir des rendements. L'objectif est de comparer ces approches, sans supposer que le Deep Learning sera meilleur.

| Critère | LSTM | GRU |
|---|---|---|
| Nom | Long Short-Term Memory | Gated Recurrent Unit |
| Portes | 3 | 2 |
| Mémoire interne séparée | Oui | Non |
| Paramètres à dimension comparable | Plus nombreux | Moins nombreux |
| Entrée | 20 rendements EEM | 20 rendements EEM |
| Sortie | Variance suivante | Variance suivante |

| Porte | Fonction |
|---|---|
| LSTM — oubli | Contrôler les anciennes informations conservées dans la mémoire |
| LSTM — entrée | Contrôler les nouvelles informations ajoutées |
| LSTM — sortie | Contrôler les informations transmises par l'état caché |
| GRU — réinitialisation | Contrôler l'utilisation du passé dans l'état candidat |
| GRU — mise à jour | Combiner l'ancien état et le nouvel état candidat |

Les portes sont apprises pendant l'entraînement, et non fixées manuellement.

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

**Exemple :** le vendredi soir, les 20 derniers rendements connus constituent l'entrée du réseau. Il estime la variance de la prochaine séance, généralement le lundi. Le rendement du lundi n'est pas encore connu. Le LSTM décide quelles informations oublier, mémoriser et transmettre ; le GRU combine ces opérations avec deux portes principales.

Les équations ci-dessous sont des détails techniques à consulter si le jury demande le fonctionnement interne des réseaux.

### Équations LSTM

$$
f_t=\mathrm{sigmoid}(W_fx_t+U_fh_{t-1}+b_f)
$$

$$
i_t=\mathrm{sigmoid}(W_ix_t+U_ih_{t-1}+b_i)
$$

$$
o_t=\mathrm{sigmoid}(W_ox_t+U_oh_{t-1}+b_o)
$$

$$
g_t=\tanh(W_gx_t+U_gh_{t-1}+b_g)
$$

$$
C_t=f_t\odot C_{t-1}+i_t\odot g_t
$$

$$
h_t=o_t\odot\tanh(C_t)
$$

### Équations GRU (convention PyTorch)

$$
r_t=\mathrm{sigmoid}(W_rx_t+b_r+U_rh_{t-1}+c_r)
$$

$$
z_t=\mathrm{sigmoid}(W_zx_t+b_z+U_zh_{t-1}+c_z)
$$

$$
n_t=\tanh(W_nx_t+b_n+r_t\odot(U_nh_{t-1}+c_n))
$$

$$
h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}
$$

Dans ces équations, h désigne l'état caché du réseau, et non la variance conditionnelle des modèles économétriques.

### Lecture des équations

- x : rendement normalisé ; W et U : poids appris ; b et c : biais appris.
- C : mémoire interne LSTM ; h : état caché ; g et n : informations candidates.
- Sigmoid produit des valeurs entre 0 et 1 ; tanh entre −1 et 1 ; le symbole ⊙ indique une multiplication élément par élément.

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

**Comment lire les hyperparamètres ?** Lookback 20 = 20 séances par exemple d'entrée ; input size 1 = un rendement par séance ; hidden size 32 = 32 composantes de mémoire ; epochs 50 = 50 passages sur les données d'entraînement ; batch size 32 = 32 exemples par lot ; learning rate = taille du pas d'apprentissage. Adam ajuste les poids, QLIKE mesure l'erreur, le gradient clipping limite les gradients trop grands et seed 42 facilite la reproductibilité.

### Architecture et dimensions

Une séquence contient 20 séances × 1 variable. La couche récurrente produit un état caché de dimension 32 ; la couche linéaire transforme le dernier état en une seule valeur. Softplus transforme cette valeur en une variance positive. Par exemple, Softplus(−2) ≈ 0,127. La constante positive évite une sortie nulle dans le calcul de QLIKE.

### Construction des séquences

$$
x_t=\frac{r_t-\overline r_{train}}{s_{train}}
$$

$$
y_{t+1}=r_{t+1}^2
$$

$$
\widehat h_{t+1}=\mathrm{Softplus}(Wh+b)+10^{-6}
$$

$$
\mathrm{Softplus}(x)=\ln(1+e^x)
$$

La cible est le rendement suivant au carré, proxy de variance réalisée. Softplus et la constante positive assurent une sortie positive. Le GRU final est réentraîné depuis 2018 sur Train + Validation, sans utiliser le test pour la normalisation.

> **Explication simple :** le réseau reçoit une fenêtre de 20 séances, apprend les relations temporelles et produit une estimation positive de la variance de demain. Il ne prévoit pas directement une hausse ou une baisse.

## 5. Métriques et résultats

### Comment éviter la fuite temporelle ?

Pour une prévision de la séance suivante, seules les informations disponibles à la fin de la séance courante sont utilisées. La fenêtre avance d'une séance à chaque prévision. La normalisation est ajustée sur les données d'entraînement de chaque phase ; lors du réentraînement final, Train + Validation constituent l'échantillon d'estimation. Le test ne sert pas à choisir les hyperparamètres. Le test ayant déjà été consulté lors du projet, les conclusions finales restent exploratoires.

### Comprendre les métriques

$$
QLIKE=\frac1n\sum_t\left(\ln(\widehat h_t)+\frac{r_t^2}{\widehat h_t}\right)
$$

QLIKE est une fonction de perte adaptée à l'évaluation de la variance. RMSE et MAE complètent la comparaison. Plus ces scores sont faibles, mieux c'est.

**Exemple de cible :** si le rendement suivant est −2 %, son carré vaut 4. C'est ce proxy de variance que le réseau cherche à prévoir, et non le signe du rendement. QLIKE compare la variance prévue à ce proxy et pénalise notamment une variance prévue trop faible lorsque le choc réalisé est grand.

**Exemple fictif QLIKE sur une séance :** rendement réalisé −2 %, donc cible 4. Une variance prévue de 1 donne ln(1) + 4/1 = 4 ; une variance prévue de 4 donne ln(4) + 4/4 ≈ 2,386. La seconde prévision obtient un score plus faible.

| Métrique | Principe |
|---|---|
| QLIKE | Compare la variance prévue au rendement réalisé au carré |
| MAE | Moyenne des erreurs absolues |
| RMSE | Racine de la moyenne des erreurs au carré ; pénalise davantage les grandes erreurs |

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

$$
VaR_{c,t}=-\mu_t-\sigma_t q_{1-c}
$$

$$
ES_{c,t}=-\mu_t-\sigma_t E[Z\mid Z\lt q_{1-c}]
$$

Innovations de Student standardisées à variance unitaire pour les calculs de risque.

Dans ces formules, μ est la moyenne conditionnelle, σ la volatilité prévue, c le niveau de confiance et q le quantile de la distribution standardisée. À 95 %, le quantile correspond à la queue de 5 % ; à 99 %, à celle de 1 %. La VaR et l'ES sont des estimations conditionnelles, pas des garanties.

> **Exemple fictif :** une VaR 95 % de 2 % signifie que le modèle estime à 5 % la probabilité d'une perte supérieure à 2 % sur une séance. Un ES 95 % de 3 % signifie que la perte moyenne estimée dans cette queue de distribution est de 3 %. La VaR n'est pas une perte maximale garantie.

Avec un capital fictif de 100 000 dollars entièrement exposé, une VaR de 2 % correspond à un seuil de perte de 2 000 dollars. L'ES de 3 % correspond à une perte moyenne estimée de 3 000 dollars dans les 5 % de scénarios les plus défavorables. La perte peut dépasser ces deux montants.

Une exception se produit lorsque :

$$
r_t\lt -VaR_{c,t}
$$

| Test | Objectif |
|---|---|
| Kupiec | Vérifier la fréquence des exceptions |
| Christoffersen (indépendance) | Vérifier si les exceptions se regroupent |
| Couverture conditionnelle | Vérifier conjointement fréquence et indépendance |

À 95 %, GRU présente 5 exceptions et GARCH 6. À 99 %, aucune exception pour les deux. Les tests disponibles ne rejettent pas les modèles au seuil de 5 %, ce qui ne prouve pas leur validité.

**Comment interpréter les exceptions ?** Sur 64 séances, une VaR 95 % correctement calibrée implique 64 × 5 % = 3,2 exceptions en moyenne, et non exactement trois. Nous en observons cinq pour GRU et six pour GARCH. Les tests ne permettent pas de rejeter les modèles au seuil de 5 %, mais l'échantillon est court. À 99 %, on attend seulement 0,64 exception en moyenne : zéro exception ne suffit donc pas à prouver une bonne calibration.

![VaR 95 %](../final/figures/D04_03_VaR_95.png)

![VaR 99 %](../final/figures/D04_03_VaR_99.png)

## 7. Étude centrale B08 : asymétrie des chocs

### Deux questions distinctes

1. Le coefficient gamma est-il statistiquement différent de zéro dans l'échantillon d'estimation ?
2. Son introduction améliore-t-elle les prévisions et la couverture du risque sur les séances de test ?

Une réponse positive à la première question ne garantit pas une réponse positive à la seconde.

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

**Comment lire les tests ?** H0 signifie que le terme supplémentaire des chocs négatifs est nul. La p-value de 0,000102 est inférieure à 0,05 et l'intervalle de confiance ne contient pas zéro. Cela soutient l'existence d'une asymétrie positive. Le test LR compare l'ajustement des deux modèles emboîtés. AIC et BIC évaluent l'ajustement en pénalisant la complexité : plus faibles, ils favorisent GJR-GARCH ici. Ces résultats portent sur l'estimation, pas sur une garantie de performance future.

### Comparaison sur un historique commun

Estimation de janvier 2022 au 31 juillet 2026. Test du 3 août au 30 octobre 2026 (64 observations).

| Modèle | QLIKE | RMSE | MAE |
|---|---:|---:|---:|
| GARCH | 1.622089 | 2.415627 | **1.880875** |
| GJR-GARCH | **1.616883** | **2.406100** | 1.899823 |

Gamma = 0.102352 ; p-value robuste = 0.003627. Le gain relatif de QLIKE est d'environ 0.32 %. La significativité des gains prédictifs n'est pas démontrée.

**Pourquoi un historique commun ?** Pour isoler l'effet de gamma, les deux modèles doivent utiliser les mêmes données et les mêmes dates. GJR-GARCH améliore légèrement QLIKE et RMSE, mais GARCH conserve un meilleur MAE. Le gain de QLIKE est (1,622089 − 1,616883) / 1,622089 × 100, soit environ 0,32 %.

### Impact sur la VaR et l'ES

| Modèle | VaR 95 % moyenne | ES 95 % moyenne | Exceptions |
|---|---:|---:|---:|
| GARCH | 2.149749 | 2.989713 | 6 |
| GJR-GARCH | 2.215489 | 3.053544 | 6 |

![Comparaison asymétrie](../final/figures/D04_04_asymetrie_risque.png)

Les deux modèles ont les mêmes résultats de couverture à 95 % : Kupiec p = 0.149801 ; Christoffersen p = 0.306641 ; couverture conditionnelle p = 0.210203. À 99 %, aucune exception ; le test d'indépendance n'est pas calculable en l'absence de transitions suffisantes.

> **Conclusion B08 :** l'asymétrie est statistiquement significative dans les échantillons d'estimation examinés. Elle augmente les estimations moyennes de risque dans cette expérience, mais n'améliore pas la couverture observée. Sa supériorité prédictive n'est pas démontrée.

**Lien avec D06 :** une VaR plus élevée peut empêcher un achat si elle dépasse le seuil de risque de la stratégie. Par exemple, avec un seuil de 2,50 % (celui de la stratégie S5 dans D06), une VaR de 2,40 % satisfait le filtre de risque, tandis qu'une VaR de 2,60 % ne le satisfait pas. Les autres conditions de trading restent nécessaires. D06 étudiera l'effet réel de ce filtre sur les décisions.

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
