---
title: Probabilités avec libtorch : événements, combinatoire et lois en C
description: Calculer en C des probabilités d'événements, du dénombrement, des espérances et les lois usuelles (binomiale, Poisson, normale, Student, khi-deux) avec libtorch, et ajuster une loi à des données.
---
# Probabilités

Le module `proba` calcule des probabilités, du dénombrement et les lois usuelles.
Les fonctions qui retournent un `double` renvoient **NaN** en cas d'erreur, et
`last_error()` donne la cause. Celles qui retournent un tenseur renvoient `NULL` ;
celles qui retournent un `bool` renvoient `false`.

## Événements

Un événement est un tenseur qui liste ses résultats. `space` liste **tous** les
résultats possibles, supposés équiprobables : une probabilité est un rapport de
comptes.

| Fonction | Résultat |
| --- | --- |
| `proba_probability(data, x)` | fréquence de `x` dans `data` |
| `proba_complement(data, x)` | 1 − fréquence de `x` |
| `proba_intersection`, `proba_union` | P(A ∩ B), P(A ∪ B) |
| `proba_conditional(space, a, b)` | P(A \| B), NaN si P(B) = 0 |
| `proba_bayes(space, a, b)` | P(A \| B) = P(B \| A) P(A) / P(B) |
| `proba_symmetric_difference` | P(A) + P(B) − 2 P(A ∩ B) |
| `proba_is_independent`, `proba_is_disjoint` | réponse dans `*result` |
| `proba_intersection_many`, `proba_union_many` | de 1 à 64 événements |
| `proba_is_mutually_independent` | de 2 à 16 événements, tous les sous-ensembles |
| `proba_total(priors, likelihoods)` | Σ P(Ai) P(B \| Ai) |
| `proba_bayes_partition` | tenseur des P(Ai \| B) |
| `proba_buffon(l, d)` | aiguille de longueur `l`, lignes espacées de `d` |

```c
double s[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, a[5] = {2, 4, 6, 8, 10}, b[5] = {1, 2, 3, 4, 5};
uint64_t n10 = 10, n5 = 5;
tensor_t *space = tensor_from_data(s, sizeof(s), 1, &n10, DT_FLOAT64);
tensor_t *ea = tensor_from_data(a, sizeof(a), 1, &n5, DT_FLOAT64);
tensor_t *eb = tensor_from_data(b, sizeof(b), 1, &n5, DT_FLOAT64);

double p = proba_conditional(space, ea, eb); /* 0.4 */
```

L'indépendance est testée avec une tolérance de 1e-12.

## Combinatoire

`proba_factorial` (inf au-delà de 170), `proba_arrangement(n, k)`,
`proba_combination(n, k)`, `proba_arrangement_repeat` (n^k),
`proba_permutation_circular` ((n − 1)!), `proba_permutation_repeat(counts)`
(coefficient multinomial), `proba_combination_repeat` (C(n + k − 1, k)) et
`proba_pascal_triangle(n)` (tenseur float64 `(n + 1, n + 1)`, zéros au-dessus de la
diagonale, `n` au plus 4096).

## Variables aléatoires discrètes

`proba_expectation`, `proba_variance`, `proba_cdf(values, probs, x)` et
`proba_moment(values, probs, order, center)`. Les probabilités doivent être dans
[0, 1] et sommer à 1 (à 1e-9), et avoir la taille de `values`.

## Lois

| Loi | Fonctions |
| --- | --- |
| Bernoulli | `proba_bernoulli_pmf(p, x)` |
| Binomiale | `proba_binomial_pmf(p, n, k)`, `proba_binomial_cdf` |
| Poisson | `proba_poisson_pmf(lambda, k)`, `proba_poisson_cdf` |
| Hypergéométrique | `proba_hypergeometric_pmf(total, marked, draws, k)`, `proba_hypergeometric_cdf` |
| Uniforme | `proba_uniform_pdf(x, a, b)`, `proba_uniform_cdf` |
| Cauchy | `proba_cauchy_pdf(x, x0, gamma)`, `proba_cauchy_cdf` |
| Normale | `proba_normal_pdf(x, mu, sigma)`, `proba_normal_cdf`, `proba_normal_ppf(p, mu, sigma)` |
| Student | `proba_student_pdf(t, df)`, `proba_student_cdf`, `proba_student_ppf` |
| Khi-deux | `proba_chi2_pdf(x, df)`, `proba_chi2_cdf`, `proba_chi2_ppf` |

`proba_chebyshev_bound(std, epsilon)` retourne min(1, std² / epsilon²).
Une valeur hors du support donne 0 (ou 1 pour une répartition) ; un paramètre
invalide (p hors de [0, 1], sigma ≤ 0, df ≤ 0…) donne NaN. `ppf(0)` et `ppf(1)`
donnent les bornes du support (±inf pour la normale et Student).

## Ajuster une loi à des données

```c
double p, lambda, mu, sigma;
tensor_t *expected = NULL;

proba_fit_binomial(values, counts, 4, &p, &expected);
proba_fit_poisson(values, counts, &lambda, &expected);
proba_fit_normal(edges, counts, &mu, &sigma, &expected);
```

`values` porte les valeurs observées et `counts` leurs effectifs ; pour la normale,
`edges` donne les m + 1 bornes croissantes des m classes. Les estimations sont
celles du maximum de vraisemblance (la variance normale est divisée par n, avec
les centres de classe). `expected` reçoit les effectifs théoriques (float64, à
libérer) ou peut être `NULL`, ce qui permet ensuite un test du khi-deux.
