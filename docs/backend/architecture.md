---
title: Architecture de libfrost : modules et choix C
description: Découpage de libfrost en modules error, storage, tensor, linalg et stats, visibilité des symboles, organisation des headers et système de build.
---
# Architecture

## Modules

| Module | Rôle | Dépend de |
| --- | --- | --- |
| [error](error.md) | Dernier message d'erreur | rien |
| [storage](storage.md) | Zone mémoire partagée et compteur de références | error |
| [tensor](tensor.md) | Interprétation de la mémoire : forme, strides, type | storage, error |
| [linalg](linalg.md) | Algèbre linéaire : matrices et batch | tensor, storage, error |
| [stats](stats.md) | Statistiques le long d'un axe : moyennes, quantiles, moments, corrélation | tensor, storage, error |
| [random](random.md) | Générateur xoshiro256** et tirages de tenseurs | tensor, error |
| [proba](proba.md) | Probabilités, combinatoire et lois | tensor, error |
| [activation](activation.md) | Fonctions d'activation et dérivées | tensor, error |
| [loss](loss.md) | Fonctions de perte et gradients | tensor, stats |
| [autograd](autograd.md) | Graphe de calcul et rétropropagation | tensor, loss, activation |
| [cuddle](cuddle.md) | Tables de données en colonnes typées, pont avec les tenseurs | tensor, error |

Les [types d'éléments](dtype.md) font partie du module tensor.

Un tenseur ne possède pas directement ses octets : il pointe vers un storage.
Plusieurs tenseurs peuvent ainsi partager les mêmes données sans les copier.

## Fichiers

Un fichier `.c` contient au plus 5 fonctions non statiques et 5 statiques. Les
fonctions de plus de 60 lignes et les fonctions primordiales (`new`, `get`,
`set`) ont leur propre fichier.

| Module | Fichier | Contenu |
| --- | --- | --- |
| error | `error.c` | message d'erreur |
| storage | `new.c` | création |
| storage | `lifecycle.c` | références, libération, redimensionnement |
| storage | `bytes.c` | accès, remplissage, échange |
| storage | `info.c` | taille, compteur, état |
| storage | `copy.c` | copies et clone |
| storage | `write.c` | écriture d'un élément, remplissage par motif |
| tensor | `new.c` | création |
| tensor | `release.c` | libération |
| tensor | `shape_args.c` | vérification de ndim, shape et dtype |
| tensor | `view.c` | création d'une vue |
| tensor | `check_layout.c` | vérification du layout |
| tensor | `is_valid.c` | validité d'un tenseur |
| tensor | `shape_info.c` | nombre d'éléments, forme, vide |
| tensor | `position.c` | indices vérifiés, position en octets |
| tensor | `get.c` | lecture d'un élément |
| tensor | `set.c` | écriture d'un élément |
| tensor | `getters.c` | données, dimensions, strides, tailles |
| tensor | `metadata.c` | dtype, offset, lecture seule |
| tensor | `contiguous.c` | contiguïté |
| tensor | `create.c` | tenseurs vides, de zéros, de uns, d'une valeur |
| tensor | `from_data.c` | tenseur à partir de données |
| tensor | `fill.c` | remplissage, mise à zéro |
| tensor | `byte_offset.c` | position d'un élément dans le storage, élément suivant, plage d'octets |
| tensor | `elementwise.c` | moteur des opérations binaires, dtype promu |
| tensor | `operations.c` | `tensor_add`, `sub`, `mul`, `div`, `mod`, `pow` (générées) |
| tensor | `unary.c` | moteur des opérations unaires |
| tensor | `unary_ops.c` | `tensor_neg`, `abs`, `log`, `exp`, `sqrt`, `square`, `sign` (générées) |
| tensor | `custom_ops.c` | opérations avec les fonctions de l'appelant |
| tensor | `compare.c` | moteur et fonctions de comparaison (générées) |
| tensor | `sharing.c` | position, vue, partage et chevauchement du storage |
| tensor | `swap.c` | échange de deux tenseurs |
| tensor | `equal_exact.c` | égalité stricte |
| tensor | `print.c` | affichage |
| tensor | `permute.c` | `transpose`, `permute` |
| tensor | `squeeze.c` | `unsqueeze`, `squeeze` |
| tensor | `slice.c` | `narrow`, `slice` |
| tensor | `reshape.c` | `reshape` |
| tensor | `convert.c` | `contiguous`, `make_contiguous`, `cast` |
| tensor | `allclose.c` | égalité approchée |
| tensor | `broadcast.c` | diffusion : shape commune et vues étendues |
| stats | `sort.c`, `sort_cmp.c`, `sort_rows.c` | `stats_sort`, `stats_argsort`, comparaisons et déplacement de l'axe |
| stats | `mode.c`, `reduce.c` | `stats_mode` ; produit, moyennes, `any`, `all` |
| stats | `percentile.c` | `stats_percentile`, seule dans son fichier (plus de 60 lignes) |
| stats | `quantile.c` | `stats_quantile`, `stats_quartile`, `stats_median` |
| stats | `iqr.c` | `stats_iqr`, `stats_outlier_bounds`, `stats_robust_scale` |
| stats | `axis.c`, `weights.c` | `stats_check_axis` (tenseur utilisable et axe valide, normalisé) ; `stats_weighted_mean`, sommes pondérées diffusées et conversions partagées par les moyennes |
| stats | `center.c` | `stats_sub_center` : x − c diffusé sur l'axe |
| stats | `deviation.c` | écarts absolus moyen et médian autour d'un centre |
| stats | `fisher.c`, `se.c` | transformée de Fisher ; erreurs standard `stats_se_mean` et `stats_se_freq` |
| stats | `scale.c`, `ptp.c`, `classes.c` | `zscore`, `zscore_value`, `mean_scale`, `minmax_scale` ; `ptp`, `count_nonzero` ; `class_centers` |
| stats | `moment.c` | `stats_moment` (via `stats_moment_as`, qui nomme l'appelant), `stats_skew`, `stats_kurtosis` |
| stats | `cumulative.c` | `stats_cumsum`, `stats_cumprod`, `stats_cummax`, `stats_cummin`, `stats_cumsum_desc`, tous sur un seul parcours `cumulate` |
| stats | `correlation.c` | `stats_cov`, `stats_pearson`, `stats_linregress` sur deux vecteurs 1D |
| stats | `cov.c` | `stats_gmean`, `stats_hmean`, `stats_qmean`, `stats_weighted_var` (à renommer `means.c`) |
| stats | `var.c` | `stats_squared_deviation`, `stats_var`, `stats_std`, `stats_coefficient_of_variation` |
| tensor | `broadcast_op.c` | opération binaire avec diffusion |
| tensor | `operations_scalar.c`, `operations_broadcast.c` | `tensor_<op>_scalar` et `tensor_<op>_broadcast`, générées |
| tensor | `scalar.c`, `check_scalar.c` | opération entre un tenseur et un scalaire, et ses vérifications |
| tensor | `reduce.c`, `reduce_check.c` | moteur des réductions, dtype du résultat et contrôles |
| tensor | `reductions.c`, `arg_reductions.c` | les six réductions |
| tensor | `matmul.c` | `dot`, `matmul` |
| tensor | `value.c` | écriture d'un élément selon son dtype |
| tensor | `int_math.c` | division, modulo et puissance entiers sans comportement indéfini |
| tensor | `clone.c` | copie indépendante, copie dans un tenseur existant |
| tensor | `dtype.c` | tables des tailles, des noms et de la promotion |
| tensor | `apply.c` | `apply_op`, `apply_scalar_op` : une opération sur deux éléments, dans le dtype promu |
| tensor | `dtype_kind.c` | table des familles de types |

Les listes X-macro sont dans `api/src/tensor/include/` : `dtype_list.def`
(types), `binary_op_list.def`, `unary_op_list.def` (opérations) et `compare_list.def`
(comparaisons).

## Visibilité des symboles

La bibliothèque est compilée avec `-fvisibility=hidden`. Seules les fonctions
marquées `API` sont exportées. Les fonctions `storage_*`, `dtype_*` et
`set_error` restent internes, ce qui permet de les changer librement.

## Headers

Chaque module a son dossier `include/` avec `main.h`, `proto.h` et au besoin
`struct.h`. Le module tensor a aussi `macros.h`, qui regroupe les macros-fonctions
et les fonctions `static inline` des opérations élément par élément, pour ne pas
alourdir `main.h`. Le Makefile place le dossier du module en premier dans le chemin de
recherche. `api/include/` regroupe l'ensemble pour les utilisateurs.

**Public et interne.** `main.h` d'un module est son entrée *interne* : il
inclut aussi la définition privée de `tensor_t` (`tensor/include/private.h`)
et les macros. Les `proto.h` et `struct.h`, eux, n'incluent que les headers
publics du tensor (`tensor/include/proto.h`), pour que `api/include/` n'expose
jamais les champs. Les tests, qui vérifient aussi l'interne, sont compilés
avec `-include src/tensor/include/main.h`.

## Build et tests

- `make` : `libfrost.so`, optimisée (`-O2`).
- `make tests_run` : tests Criterion avec AddressSanitizer et UBSan.
- `make coverage` : couverture avec gcovr.

Les tests sont liés aux objets, pas à la bibliothèque : ils peuvent donc
appeler les fonctions internes.
