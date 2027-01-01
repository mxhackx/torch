---
title: Module proba de libfrost : conception des probabilités et des lois
description: Choix d'architecture du module proba en C : probabilité par comptage, fonctions gamma et bêta incomplètes, inversion par dichotomie, convention NaN et validation des distributions.
---
# Module proba

## Convention d'erreur

Aucune fonction ne modifie d'état : chacune valide ses paramètres, appelle
`set_error("<fonction>: <cause>")` et renvoie NaN, `NULL` ou `false` selon son
type. Les lois renvoient 0 (ou 1 pour une répartition) hors du support et NaN
pour un paramètre invalide.

## Probabilité par comptage

`proba_count` (`common.c`) est le moteur des événements : `space` est l'univers
équiprobable, chaque événement un ensemble de valeurs, et la probabilité est
le nombre de résultats de `space` qui sont dans tous les événements
(intersection) ou dans au moins un (réunion), divisé par la taille de `space`.
Les tenseurs sont copiés en float64 par `proba_load`, et les égalités sont
exactes. La fonction ne traite pas les événements hors de `space`. Les autres
fonctions d'ensembles (conditionnelle, Bayes, indépendance…) sont des
combinaisons de ces comptes.

## Fonctions spéciales

`special.c` fournit deux fonctions internes, sans `API` :

- `proba_gamma_inc(a, x)` : gamma incomplète régularisée P(a, x), par série
  pour x < a + 1 et fraction continue de Lentz sinon ;
- `proba_beta_inc(a, b, x)` : bêta incomplète régularisée I_x(a, b), par
  fraction continue de Lentz (avec la symétrie I_x(a, b) = 1 − I_{1−x}(b, a)).

Elles servent aux répartitions : binomiale (`I_{1−p}(n−k, k+1)`), Poisson
(`1 − P(k+1, λ)`), Student (`I_{df/(df+t²)}(df/2, 1/2)`) et khi-deux
(`P(df/2, x/2)`). Les masses et densités passent par `lgamma`, pour éviter les
débordements des factorielles.

## Quantiles

`proba_invert(f, param, target, decreasing)` cherche x ≥ 0 tel que f(x) = target
pour une fonction monotone : le bracket double jusqu'à encadrer la cible, puis
une dichotomie s'arrête quand le milieu n'est plus représentable. Le quantile
normal et celui de Student inversent la **queue** de la loi (par symétrie, du
côté qui garde la précision) ; le quantile du khi-deux inverse la répartition.
Il n'y a pas de formule de type AS241 : la précision est celle de la queue
(environ 1e-13 relatif).

## Combinatoire

Les dénombrements restent en `double` : `proba_combination` est calculée de
façon multiplicative avec k = min(k, n − k), ce qui donne des résultats exacts
tant que le résultat est inférieur à 2^53. Le coefficient multinomial est le
produit de combinaisons successives. Le triangle de Pascal est construit par
récurrence dans un tenseur carré float64 (au plus 4096 lignes).

## Ajustements

Les estimateurs sont ceux du maximum de vraisemblance : p = Σ k·c / (n Σ c)
pour la binomiale, λ = moyenne pour Poisson, moyenne et écart type (division par
n) sur les centres de classe pour la normale. Les effectifs théoriques sont
`total × pmf` (ou la différence des répartitions aux bornes d'une classe).

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `common.c` | `proba_load`, `proba_check_distribution`, `proba_count` |
| `special.c` | gamma et bêta incomplètes, `proba_invert` |
| `sets.c`, `sets2.c`, `events.c` | événements, Bayes, indépendance, Buffon |
| `discrete.c` | espérance, variance, répartition, moments |
| `combinatorics.c`, `combos.c` | dénombrement et triangle de Pascal |
| `laws.c`, `hyper.c`, `uniform.c`, `cauchy.c` | lois discrètes, uniforme, Cauchy |
| `normal.c`, `normal_ppf.c`, `student.c`, `chi2.c` | lois continues et quantiles |
| `fit.c`, `fit_normal.c` | ajustement de lois |
