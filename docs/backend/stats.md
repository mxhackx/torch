---
title: Module stats de libtorch : formules et paramètres
description: Référence du module stats de libtorch en C : formules des statistiques descriptives, des données en classes et de l'inférence, avec leurs paramètres.
---
# Module stats

## Rôle

`stats` décrit des données observées et en tire des conclusions (intervalles de
confiance, tests, régression). Les lois théoriques sont dans `proba`, les tirages
dans `random`.

**État : les fonctions sont prototypées, pas encore écrites.** Les formules et
les comportements ci-dessous sont la spécification à suivre, proche de NumPy et
SciPy.

## Paramètres communs

| Paramètre | Sens |
| --- | --- |
| `t` | tenseur des données `x_i` |
| `axis` | dimension réduite ou parcourue, négative à partir de la fin |
| `keepdim` | garde la dimension réduite, avec la taille 1 |
| `weights` | effectifs `w_i`, `NULL` pour tous à 1 |
| `ddof` | retiré au dénominateur : 0 pour la série, 1 sans biais |

## Fonctionnement d'une réduction

1. Vérifier les arguments.
2. Construire la forme de sortie.
3. Parcourir chaque ligne le long de `axis` et appliquer la formule.
4. Écrire un résultat par ligne.

En cas d'erreur : `set_error` avec le nom de la fonction et la cause, puis
`NULL`, `false` ou `NaN` selon le type de retour.

## Réductions

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_prod` | Produit x_1 · x_2 · … · x_n. |
| `stats_mean` | Moyenne Σ x_i / n, flottants seulement. |
| `stats_average` | Moyenne pondérée Σ w_i x_i / Σ w_i. |
| `stats_median` | Valeur centrale après tri, ou moyenne des deux centrales. |
| `stats_mode` | Valeur la plus fréquente, la plus petite si égalité. |
| `stats_ptp` | Étendue max − min. |
| `stats_count_nonzero` | Nombre de x_i ≠ 0. |
| `stats_any` | Vrai si au moins un x_i ≠ 0. |
| `stats_all` | Vrai si tous les x_i ≠ 0. |
| `stats_logsumexp` | m + ln Σ exp(x_i − m), avec m = max (évite le débordement). |

### Moyenne pondérée

`stats_average` calcule `sum(t * w) / sum(w)` le long de l'axe, en quatre
étapes (`reduce.c`) :

1. `tensor_mul_broadcast(t, w)` : les poids peuvent avoir une shape plus
   petite, alignée à droite (`(3)` pour `(n, 3)`) ; un poids par ligne doit
   avoir la shape `(n, 1)` ;
2. les poids sont diffusés vers la shape du produit (`tensor_broadcast_to`), pour
   que leur somme se fasse sur les mêmes éléments ;
3. les deux sommes sont réduites avec `tensor_reduce` ;
4. un résultat entier est converti en `float64`, une somme de poids égale à 0
   est une erreur (`weights sum to zero`), puis `tensor_div_broadcast` divise.

### Tri

`stats_sort` et `stats_argsort` (`sort.c`) trient chaque ligne d'un axe et
rendent un tenseur de même shape : les valeurs (même dtype) ou les positions
(`int64`). Pour parcourir les lignes, `stats_axis_last` (`sort_rows.c`) met
l'axe en dernière dimension (`tensor_permute`) et en fait une copie contiguë ;
le résultat est remis dans l'ordre d'origine par `stats_axis_back`. Chaque ligne
est triée avec `qsort`, en `int64` pour les entiers (sans perdre de précision
au-delà de 2^53) et en `double` pour les flottants.

- `stats_argsort` est **stable** : des valeurs égales gardent leur ordre
  d'origine, aussi en ordre décroissant (le tri croissant est inversé, puis
  chaque série de valeurs égales est remise à l'endroit).
- Les `NaN` se rangent à la fin en ordre croissant, au début en ordre
  décroissant, et sont égaux entre eux.
- Les comparaisons (`sort_cmp.c`) sont partagées avec `stats_mode`, et seront
  réutilisées par la médiane et les quantiles.
- Un tenseur vide donne un tenseur vide, sans erreur.

### Mode, any et all

`stats_any` et `stats_all` passent par `tensor_reduce` (`REDUCE_ANY`,
`REDUCE_ALL`) et rendent un `bool`. Un axe vide donne faux pour `any` et vrai
pour `all`. Un `NaN` compte comme non nul.

`stats_mode` (`mode.c`) ne passe pas par `tensor_reduce` : il faut trier. Il
utilise `stats_axis_last` (axe en dernier, copie contiguë), puis pour chaque
ligne trie une copie (en `int64` pour les entiers, en `double` pour les
flottants) et cherche la plus longue série de valeurs égales. À égalité, la
plus petite valeur gagne. Les `NaN` sont rangés à la fin et comptés comme égaux
entre eux. Un axe de taille 0 est refusé par `check_reduce`
(`stats_mode: axis A is empty`).

## Moyennes et moments

`weights` reçoit les effectifs (`NULL` pour des données brutes). Pour des données en classes, `t` contient les centres des classes.

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_gmean` | Moyenne géométrique exp(Σ w_i ln x_i / Σ w_i), x_i > 0. |
| `stats_hmean` | Moyenne harmonique Σ w_i / Σ (w_i / x_i), x_i > 0. |
| `stats_qmean` | Moyenne quadratique √(Σ w_i x_i² / Σ w_i). |
| `stats_weighted_var` | Variance pondérée Σ w_i (x_i − x̄)² / (Σ w_i − ddof). |
| `stats_moment` | Moment d'ordre order autour de c : Σ w_i (x_i − c)^order / Σ w_i. |

## Données en classes et tableaux

`e_i` désigne les bornes, `n_i` les effectifs, `a_i = e_(i+1) − e_i` les largeurs et `N = Σ n_i`. La médiane est le quantile 0,5.

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_grouped_quantile` | e_k + (qN − F) / n_k · a_k, k = classe du quantile, F = effectif cumulé avant elle. |
| `stats_grouped_mode` | Centre de la classe où n_i / a_i est maximal. |
| `stats_class_centers` | Centres (e_i + e_(i+1)) / 2. |
| `stats_density` | Hauteurs d'histogramme n_i / a_i. |
| `stats_histogram_edges` | Effectifs dans les classes [e_i, e_(i+1)), la dernière fermée. |
| `stats_relative_freq` | Fréquences n_i / N. |
| `stats_cumsum_desc` | Effectifs cumulés décroissants n_i + n_(i+1) + … + n_dernier. |
| `stats_crosstab` | Tableau de contingence : n_jk = nombre de couples (x_j, y_k). |
| `stats_ecdf` | Part des valeurs de sample inférieures ou égales à x. |

## Position

`method` vaut `linear`, `lower` (`x[⌊h⌋]`), `higher` (`x[⌈h⌉]`), `midpoint` (leur moyenne) ou `nearest` (le plus proche). Les formules portent sur les données triées.

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_quantile` | h = (n − 1) q ; linéaire : x[⌊h⌋] + (h − ⌊h⌋)(x[⌊h⌋+1] − x[⌊h⌋]), q dans [0, 1]. |
| `stats_percentile` | Quantile de p / 100. |
| `stats_quartile` | Quantile de n / 4, n de 0 à 4. |
| `stats_iqr` | Écart interquartile Q3 − Q1. |
| `stats_outlier_bounds` | Bornes Q1 − k·IQR et Q3 + k·IQR, k = tukey_factor (1,5 d'usage). |

## Dispersion et forme

`center` vaut `mean`, `median`, `mode` ou `value` (le centre `c` est alors `value`).

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_var` | Variance Σ (x_i − x̄)² / (n − ddof). |
| `stats_std` | Écart-type √var. |
| `stats_squared_deviation` | Σ (x_i − c)² / (n − ddof). |
| `stats_mean_absolute_deviation` | Σ abs(x_i − c) / n. |
| `stats_median_absolute_deviation` | Médiane des abs(x_i − c). |
| `stats_coefficient_of_variation` | σ / x̄. |
| `stats_skew` | Asymétrie m_3 / m_2^1,5, avec m_k = Σ (x_i − x̄)^k / n. |
| `stats_kurtosis` | Aplatissement m_4 / m_2² − 3. |

## Cumuls, tri et comptage

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_cumsum` | y_i = x_1 + … + x_i. |
| `stats_cumprod` | y_i = x_1 · … · x_i. |
| `stats_cummax` | Maximum des i premiers éléments. |
| `stats_cummin` | Minimum des i premiers éléments. |
| `stats_sort` | Valeurs triées, descending inverse l'ordre. |
| `stats_argsort` | Indices qui trient les valeurs. |
| `stats_topk` | Les k plus grands (largest) ou plus petits, avec leurs indices. |
| `stats_unique` | Valeurs distinctes triées et leurs effectifs. |
| `stats_searchsorted` | Indice d'insertion dans sorted ; right : après les valeurs égales, sinon avant. |
| `stats_bincount` | out[j] = somme des poids où x_i = j, entiers positifs, au moins minlength cases. |
| `stats_histogram` | bins classes de largeur (max − min) / bins ; renvoie effectifs et bornes. |

## Relations et normalisation

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_cov` | Covariance Σ (x_i − x̄)(y_i − ȳ) / (n − ddof). |
| `stats_pearson` | Corrélation cov(x, y) / (σ_x σ_y). |
| `stats_cov_matrix` | C_jk = cov(variable j, variable k) ; rowvar : une variable par ligne. |
| `stats_corrcoef` | R_jk = C_jk / √(C_jj C_kk). |
| `stats_zscore` | (x_i − x̄) / σ. |
| `stats_zscore_value` | (x − x̄) / σ pour une valeur x donnée. |
| `stats_robust_scale` | (x_i − médiane) / IQR. |
| `stats_mean_scale` | (x_i − x̄) / (max − min). |
| `stats_minmax_scale` | (x_i − min) / (max − min). |
| `stats_normalize` | x_i / (Σ abs(x_j)^p)^(1/p). |

## Inférence

`n` est la taille de l'échantillon, `population` l'effectif `N` (0 pour une population infinie), `confidence` le niveau (0,95), `alpha` le risque (0,05) et `alternative` le sens du test : `two-sided`, `less` ou `greater`. `z` et `t` sont les quantiles des lois normale et de Student. `out` reçoit la statistique, le seuil, la p-value, `df` et `reject` (vrai si la p-value est inférieure à `alpha`).

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_se_mean` | std / √n, multiplié par √((N − n) / (N − 1)) si population = N > 0. |
| `stats_se_freq` | √(p(1 − p) / n), même correction que stats_se_mean. |
| `stats_ci_mean` | mean ± c · se ; c = quantile normal si sigma_known, sinon Student à n − 1 ddl. |
| `stats_ci_freq` | freq ± z · se ; conservative remplace p par 0,5. |
| `stats_test_mean` | (mean − mu0) / (std / √n), loi normale si sigma_known, sinon Student à n − 1 ddl. |
| `stats_test_freq` | (freq − p0) / √(p0 (1 − p0) / n). |
| `stats_test_two_means` | (m1 − m2) / √(s1²/n1 + s2²/n2) ; petits échantillons : variance commune ((n1−1)s1² + (n2−1)s2²) / (n1 + n2 − 2). |
| `stats_test_two_freqs` | (f1 − f2) / √(p(1 − p)(1/n1 + 1/n2)), p = (n1 f1 + n2 f2) / (n1 + n2). |
| `stats_chi2_fit` | Σ (O − E)² / E, df = classes − 1 − estimated_params. |
| `stats_chi2_homogeneity` | Σ (O − E)² / E, E = total ligne · total colonne / total, df = (l − 1)(c − 1). |
| `stats_merge_classes` | Fusionne les classes voisines jusqu'à E ≥ min_expected. |
| `stats_linregress` | slope = cov(x, y) / var(x), intercept = ȳ − slope · x̄. |
| `stats_test_corr_zero` | Test rho = 0 : r √(n − 2) / √(1 − r²), Student à n − 2 ddl. |
| `stats_test_corr` | Test rho = rho0 : (atanh r − atanh rho0) · √(n − 3), loi normale. |
| `stats_ci_corr` | tanh(atanh r ± z / √(n − 3)). |
| `stats_critical_r` | Plus petit r significatif : t / √(n − 2 + t²). |
| `stats_fisher_z` | ½ ln((1 + r) / (1 − r)). |
| `stats_fisher_z_inverse` | tanh(z). |
