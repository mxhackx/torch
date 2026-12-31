---
title: Module stats de libtorch : formules et paramètres
description: Référence du module stats de libtorch en C : formules des statistiques descriptives, des données en classes et de l'inférence, avec leurs paramètres.
---
# Module stats

## Rôle

`stats` décrit des données observées et en tire des conclusions (intervalles de
confiance, tests, régression). Les lois théoriques sont dans `proba`, les tirages
dans `random`.

**État : une partie des fonctions est écrite** (`stats_prod`, `stats_mean`,
`stats_average`, `stats_mode`, `stats_any`, `stats_all`, le tri, les percentiles
et quantiles, `stats_median`, `stats_iqr`, `stats_outlier_bounds`,
`stats_robust_scale`, `stats_var`, `stats_std`, `stats_squared_deviation`, les deux écarts absolus,
`stats_coefficient_of_variation`, `stats_ptp`, `stats_count_nonzero`, les trois échelles et
`stats_zscore`, `stats_zscore_value`, `stats_class_centers`, `stats_se_mean`, `stats_se_freq`
et la transformée de Fisher). Les autres sont prototypées :
les formules et les comportements ci-dessous sont la spécification à suivre,
proche de NumPy et SciPy.

## Paramètres communs

| Paramètre | Sens |
| --- | --- |
| `tensor` | tenseur des données `x_i` |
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
| `stats_median` | Valeur centrale après tri, ou moyenne des deux centrales (`quantile.c` : percentile 50, méthode linéaire). |
| `stats_mode` | Valeur la plus fréquente, la plus petite si égalité. |
| `stats_ptp` | Étendue max − min. |
| `stats_count_nonzero` | Nombre de x_i ≠ 0. |
| `stats_any` | Vrai si au moins un x_i ≠ 0. |
| `stats_all` | Vrai si tous les x_i ≠ 0. |
| `stats_logsumexp` | m + ln Σ exp(x_i − m), avec m = max (évite le débordement). Sortie `float32` pour une entrée `float32`, sinon `float64`. Un NaN dans la ligne donne NaN ; une ligne de −inf donne −inf, un +inf donne +inf. |

### Moyenne pondérée

`stats_average` appelle `stats_weighted_mean` (`weights.c`), que partagent `stats_gmean`,
`stats_hmean`, `stats_qmean` et `stats_weighted_var` : chacune transforme les données
(`ln x`, `1/x`, `x²`), prend la moyenne pondérée, puis inverse la transformation.

Avec `weights == NULL`, c'est la moyenne simple (`tensor_mean`, après conversion en
`float64` d'un tenseur entier). Sinon, `stats_weighted_mean` calcule `sum(t * w) / sum(w)`
le long de l'axe, en quatre étapes :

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

`weights` reçoit les effectifs (`NULL` pour des données brutes). Pour des données en classes, `tensor` contient les centres des classes.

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

`method` est un `interp_t` : `INTERP_LINEAR`, `INTERP_LOWER` (`x[⌊h⌋]`), `INTERP_HIGHER` (`x[⌈h⌉]`), `INTERP_MIDPOINT` (leur moyenne) ou `INTERP_NEAREST` (le plus proche, les `.5` vers le haut). Les formules portent sur les données triées.

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_quantile` | h = (n − 1) q ; linéaire : x[⌊h⌋] + (h − ⌊h⌋)(x[⌊h⌋+1] − x[⌊h⌋]), q dans [0, 1]. |
| `stats_percentile` | Quantile de p / 100, p dans [0, 100]. |
| `stats_quartile` | Quantile de n / 4, n = 1, 2 ou 3. |
| `stats_iqr` | Écart interquartile Q3 − Q1. |
| `stats_outlier_bounds` | Bornes Q1 − k·IQR et Q3 + k·IQR, k = tukey_factor (1,5 d'usage). |

### Percentile

`stats_percentile` (`percentile.c`) est la seule fonction de calcul : `stats_quantile`,
`stats_quartile`, `stats_median`, `stats_iqr`, `stats_outlier_bounds` et
`stats_robust_scale` l'appellent avec le bon `p` (`quantile.c`, `iqr.c`). Son premier
paramètre `caller` nomme la fonction appelante dans les messages d'erreur (`NULL` :
`stats_percentile`).

1. `check_percentile` vérifie le tenseur (non vide), `p` (de 0 à 100, `NaN` refusé),
   la méthode et l'axe, puis normalise l'axe.
2. Le rang `h = (n − 1) · p / 100` donne `low = ⌊h⌋`, `high = ⌈h⌉`, `mid = ⌊h + 0,5⌋` et
   la fraction `h − low`. Ils ne dépendent pas de la ligne : ils sont calculés une fois.
3. Chaque ligne est lue **avec les strides** (pas de copie contiguë, contrairement à
   `stats_axis_last`) : le numéro de ligne `r` est décomposé en base mixte sur les
   dimensions autres que l'axe, ce qui donne la position de départ, puis `strides[axis]`
   donne le pas. Une vue, une transposée ou un tenseur diffusé (stride 0) fonctionnent.
4. Les `n` valeurs sont converties en `double`, triées (`qsort`, `stats_cmp_f64`), puis
   la méthode choisit `x[low]`, `x[high]`, `x[mid]`, leur moyenne ou l'interpolation.
5. Le résultat est écrit dans un tenseur créé par `tensor_new`.

Le dtype du résultat dépend de la méthode : `lower`, `higher` et `nearest` rendent une
valeur existante et gardent le dtype de la source ; `linear` et `midpoint` rendent un
flottant (`float64` pour `int64`, au moins `float32` sinon).

Limites connues (voir `ISSUES.md`) :

- les valeurs passent par un `double` : un `int64` au-delà de 2^53 perd de la précision,
  et un `int32` avec `linear` ou `midpoint` sort en `float32` ;
- un `NaN` se range après tous les nombres : le percentile 100 d'une ligne qui en contient
  un vaut `NaN`, les autres percentiles l'ignorent (NumPy propage le `NaN`) ;
- `stats_quantile` calcule `q × 100` : l'erreur d'arrondi peut décaler `high` d'une case
  pour la méthode `higher` quand `h` devrait tomber sur un entier.

## Dispersion et forme

`center` est un `center_t` : `CENTER_MEAN`, `CENTER_MEDIAN`, `CENTER_MODE` ou `CENTER_CUSTOM_VALUE` (le centre `c` est alors `value`).

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_var` | Variance Σ (x_i − x̄)² / (n − ddof) (`var.c`). |
| `stats_std` | Écart-type √var (`var.c`). |
| `stats_squared_deviation` | Σ (x_i − c)² / (n − ddof) (`var.c`). |
| `stats_mean_absolute_deviation` | Σ abs(x_i − c) / n (`deviation.c`). |
| `stats_median_absolute_deviation` | Médiane des abs(x_i − c), sans facteur d'échelle (`deviation.c`). |
| `stats_coefficient_of_variation` | σ / x̄. |
| `stats_skew` | Asymétrie m_3 / m_2^1,5, avec m_k = Σ (x_i − x̄)^k / n. |
| `stats_kurtosis` | Aplatissement m_4 / m_2² − 3. |

Les écarts partagent `stats_sub_center` (`center.c`, interne) qui valide les
arguments, calcule le centre avec `keepdim = true` (moyenne, médiane ou mode) et rend
`x − c` par `tensor_sub_broadcast` (ou `tensor_sub_scalar` pour une valeur donnée). La
version moyenne somme `abs(x − c)` et divise par `n` ; la version médiane prend le
percentile 50 de `abs(x − c)`. `CENTER_MEAN` demande un tenseur flottant (`stats_mean`).

`stats_squared_deviation` élève `x − c` au carré, somme, puis divise par `n − ddof` ;
`ddof ≥ n` est une erreur. `stats_var` est le cas `CENTER_MEAN`, `stats_std` en prend la
racine. `caller` (premier paramètre de `stats_var` et `stats_squared_deviation`, NULL permis)
nomme la fonction dans les messages d'erreur. Le résultat est en float64.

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
| `stats_zscore` | (x_i − x̄) / σ (`scale.c`). Un écart-type nul donne `NaN` ou `inf`. |
| `stats_zscore_value` | (x − x̄) / σ pour une valeur `value`, tenseur diffusé contre la moyenne (`scale.c`). |
| `stats_robust_scale` | (x_i − médiane) / IQR (`iqr.c`). Un IQR nul donne `inf` ou `NaN`. |
| `stats_mean_scale` | (x_i − x̄) / (max − min). |
| `stats_minmax_scale` | (x_i − min) / (max − min). |
| `stats_normalize` | x_i / (Σ abs(x_j)^p)^(1/p). |

## Inférence

`n` est la taille de l'échantillon, `population` l'effectif `N` (0 pour une population infinie), `confidence` le niveau (0,95), `alpha` le risque (0,05) et `alternative` le sens du test : `two-sided`, `less` ou `greater`. `z` et `t` sont les quantiles des lois normale et de Student. `out` reçoit la statistique, le seuil, la p-value, `df` et `reject` (vrai si la p-value est inférieure à `alpha`).

| Fonction | Formule ou résultat |
| --- | --- |
| `stats_se_mean` | std / √n, multiplié par √((N − n) / (N − 1)) si population = N > 0 (`se.c`). `N < n` ou `n = 0` : erreur et `NaN`. |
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
| `stats_fisher_z` | ½ ln((1 + r) / (1 − r)) = atanh(r) (`fisher.c`). \|r\| > 1 : erreur et `NaN`. |
| `stats_fisher_z_inverse` | tanh(z). |

## Moments, cumuls et corrélation

- **Moments** (`moment.c`) : `stats_moment` calcule `(x − c)^order` puis le
  passe à `stats_weighted_mean`. Avec des poids et `CENTER_MEAN`, `c` est la
  moyenne pondérée ; sinon `stats_sub_center` fournit le centre. `stats_skew`
  et `stats_kurtosis` combinent `m_2` et `m_3` ou `m_4` (sans poids). Une ligne
  constante donne NaN (0/0).
- **Cumuls** (`cumulative.c`) : l'axe est mis en dernier (`stats_axis_last`),
  chaque ligne est parcourue une fois, puis l'ordre d'origine est rétabli. Somme
  et produit rendent float64 (source flottante) ou int64 (source entière, repli
  modulo 2^64) ; maximum et minimum gardent le dtype de la source. Un NaN
  rencontré reste maximum ou minimum. `stats_cumsum_desc` parcourt à l'envers.
- **Corrélation** (`correlation.c`) : `stats_cov`, `stats_pearson` et
  `stats_linregress` prennent deux vecteurs 1D de même longueur, centrés en
  float64. `stats_cov` refuse `ddof` hors de `[0, n[`. `stats_pearson` donne NaN
  si un vecteur est constant ; `stats_linregress` refuse un `x` constant.
