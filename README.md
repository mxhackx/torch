# libfrost

<img src="docs/assets/logo.svg" alt="Logo libfrost" width="120">

Une bibliothèque de tenseurs multidimensionnels écrite en C11.

**Documentation : https://mxhackx.github.io/torch/**

> Projet en cours de développement. Tenseurs jusqu'à 8 dimensions (vues, diffusion,
> opérations élément par élément, réductions, produit de matrices), algèbre
> linéaire de base, une grande partie des statistiques (48 fonctions : moyennes,
> quantiles, moments, corrélation, régression) et un générateur aléatoire
> (xoshiro256**, 12 lois et tirages, dont mélange et permutation).
>
> Le cœur d'apprentissage est en place : **29 fonctions de perte**, **9 activations**
> et un **autograd** dynamique (27 opérations, 38 opérations fusionnées,
> rétropropagation), chacun avec ses gradients vérifiés par différences finies. La
> structure des **30 optimiseurs** est posée ; leur code, les couches, la
> sérialisation et le reste de `linalg` et `stats` restent à écrire.

## Le projet en bref

Une pile d'apprentissage automatique complète, en C11 pur et sans dépendance :
tenseurs, calcul scientifique, autograd, réseaux de neurones et modèles classiques,
dans une seule bibliothèque partagée (`libfrost.so`) qu'on appelle depuis C, ou depuis
tout langage capable de charger une bibliothèque C (Python via `ctypes`, Rust, Go...).

| Module | Équivalent dans l'écosystème Python |
| --- | --- |
| `tensor`, `random`, `linalg` | NumPy (`ndarray`, `numpy.random`, `numpy.linalg`) |
| `stats`, `proba` | `scipy.stats`, `statistics`, `math.comb` |
| `activation`, `loss` | `torch.nn.functional` |
| `autograd` | `torch.autograd` |
| `optim` | `torch.optim` |
| `layers`, `nn` | `torch.nn` (`Linear`, `Sequential`...) |
| `cnn` | `torch.nn` (`Conv2d`, `MaxPool2d`...) |
| `models` | scikit-learn |
| `cuddle` | pandas (`read_csv`, `DataFrame`, `groupby`...) |

À l'état actuel, `tensor`, `random`, `stats` (en partie), `proba`, `activation`, `loss` et
`autograd` et `cuddle` sont écrits et testés ; `optim`, `layers`, `cnn`, `nn` et `models` ont leur
structure posée, leur code reste à écrire.

**À quoi ça sert**

- **apprendre** : chaque algorithme (rétropropagation, Adam, arbre de décision...) se
  lit en quelques dizaines de lignes de C, sans couche d'abstraction ;
- **embarquer** : exécuter des modèles sur des machines sans Python (microcontrôleurs,
  systèmes temps réel, serveurs minimaux), avec une empreinte mémoire maîtrisée ;
- **intégrer** : une seule bibliothèque à lier, utilisable depuis n'importe quel langage ;
- **référence** : des fonctions testées contre NumPy et SciPy, avec les messages
  d'erreur et la documentation de chaque choix de conception.

## Fonctionnalités présentes

### Tenseurs

- Jusqu'à 8 dimensions, ainsi que les scalaires et les tenseurs vides.
- Ordre des dimensions **(z, y, x)** : x, la dernière, est contiguë en mémoire.
- Lecture et écriture d'un élément, avec indices négatifs comptés depuis la fin.
- Propriétés : données, dimensions, strides, tailles, type, contiguïté.
- Vérification de la validité d'un tenseur et des débordements de taille.

### Algèbre linéaire

- `linalg_eye` : matrice identité, carrée, rectangulaire ou en batch.
- `linalg_diag` : vecteur vers matrice diagonale, ou matrice vers sa diagonale (avec décalage `k`).
- `linalg_diagonal` : diagonale `k` de chaque matrice d'un batch.
- `linalg_tril`, `linalg_triu` : parties triangulaires inférieure et supérieure (avec décalage `k`).
- `linalg_vander` : matrice de Vandermonde d'un vecteur ou d'un batch, en ordre croissant ou décroissant.
- `linalg_outer` : produit extérieur de deux vecteurs, ou de deux lots de vecteurs.

Les autres fonctions de `linalg` (normes, inverse, décompositions, valeurs propres,
SVD) sont déclarées mais pas encore écrites.

### Aléatoire

`random_seed`, `random_rand`, `random_randn`, `random_randint`, `random_uniform`,
`random_normal`, `random_bernoulli`, `random_binomial`, `random_poisson`,
`random_cauchy`, `random_choice`, `random_shuffle` et `random_permutation`. Le
générateur est xoshiro256**, avec un état par thread et une graine reproductible.

### Fonctions de perte

29 pertes, chacune avec son gradient (`loss_xxx` et `loss_xxx_grad`) et les réductions
`REDUCTION_NONE`, `REDUCTION_MEAN` et `REDUCTION_SUM` :

- **régression** : `mse`, `mae`, `huber`, `smooth_l1`, `log_cosh`, `poisson`, `mape`,
  `mspe`, `msle`, `pinball`, `weighted_mse`, `rmse` ;
- **classification binaire** : `bce`, `bce_with_logits`, `hinge`, `squared_hinge`,
  `exponential`, `focal` ;
- **distributions** : `kl_div`, `cce` ;
- **classes** : `cross_entropy`, `nll`, `sparse_cce`, `brier` ;
- **vecteurs** : `dice`, `wasserstein`, `contrastive`, `cosine_embedding`, `triplet`.

### Activations

`activation_identity`, `relu`, `sigmoid`, `tanh`, `gelu`, `leaky_relu`, `elu`, `softmax`
et `log_softmax`, avec leur dérivée (`_grad`). Pour softmax, `_grad(x, upstream)` donne
directement le produit jacobienne-vecteur, sans construire la jacobienne.

### Probabilités

Le module `proba` (51 fonctions) couvre :

- **événements** : fréquence, complément, intersection, réunion, conditionnelle, Bayes,
  indépendance, probabilités totales, aiguille de Buffon ;
- **combinatoire** : factorielle, arrangements, combinaisons (avec ou sans répétition),
  permutations, triangle de Pascal ;
- **variables discrètes** : espérance, variance, répartition, moments ;
- **lois** : Bernoulli, binomiale, Poisson, hypergéométrique, uniforme, Cauchy, normale,
  Student et khi-deux (masse ou densité, répartition, quantiles), borne de Tchebychev ;
- **ajustement** de lois binomiale, de Poisson et normale à des données groupées.

Une erreur donne NaN (ou `NULL`, ou `false`) et `last_error()` en donne la cause.

### Autograd

Un graphe de calcul construit à l'exécution, à la manière de PyTorch :

- nœuds, feuilles et constantes, comptés en références, et un mode sans gradient ;
- 27 opérations de base (`autograd_add`, `mul`, `matmul`, `sum`, `transpose`...) et
  38 opérations fusionnées (les activations et les pertes) ;
- `autograd_backward(loss)` calcule le gradient de toutes les feuilles qui le demandent,
  `autograd_zero_grad` le remet à zéro.

### Optimiseurs (structure posée)

30 optimiseurs prévus : SGD, momentum, NAG, AdaGrad, RMSprop, Adadelta, Adam, AdamW,
AMSGrad, Nadam, Adamax, RAdam, AdaBelief, Yogi, Adafactor, Lion, Adan, AdEMAMix, ADOPT,
Prodigy, Muon, D-Muon, Sophia, SOAP, Shampoo, MARS, GaLore, K-FAC, LAMB et LARS. Leurs
constructeurs sont déclarés (`optim_adam(params, n, lr, beta1, ...)`), pas encore
implémentés.

### Couches, CNN, réseaux et modèles (structure posée)

Les prototypes, les listes `.def` et les types sont posés, le code reste à écrire :

- `layers` : 20 couches à la `torch.nn` (linéaire, activations, normalisations,
  récurrentes, attention), avec `layer_forward` commun ;
- `cnn` : 10 couches de convolution et de pooling, plus `im2col` ;
- `nn` : réseau séquentiel, perceptron multicouche, `nn_fit`, sauvegarde ;
- `models` : 20 modèles à la scikit-learn (régressions, SVM, arbres, forêts,
  k plus proches voisins, k-means, PCA...) avec `model_fit` et `model_predict`.

### Tables de données (`cuddle`)

Un dataframe en colonnes typées, branché sur les tenseurs : chaque colonne numérique est un
`tensor_t` 1D contigu, donc utilisable sans copie par `stats`, `autograd` ou les modèles.

- **Lecture et écriture de CSV** avec déduction des types (`bool`, `int64`, `float64`, texte),
  guillemets et valeurs manquantes : `df_read_csv`, `df_write_csv` ;
- **lignes et colonnes** : `df_head`, `df_tail`, `df_filter`, `df_sort` (tri stable),
  `df_where_num`, `df_select`, `df_drop`, `df_astype`, `df_apply` ;
- **manquants** : `df_dropna`, `df_fillna_num`, `df_fillna_str` ;
- **analyse** : `df_groupby`, `df_unique`, `df_value_counts`, `df_describe`, `df_corr` ;
- **pont avec les tenseurs** : `df_to_tensor`, `df_from_tensor`, `df_split_xy`.

`examples/cuddle_train.c` lit un CSV, nettoie les données et entraîne une régression linéaire
avec l'autograd. Sur 1 000 000 de lignes, `df_read_csv` prend environ 440 ms (`csv.reader`
de Python seul : 630 ms).

### Types d'éléments

`bool`, `uint8`, `int32`, `int64`, `float32`, `float64`.

### Erreurs

Chaque échec donne un message `fonction: cause`, propre à chaque thread :

```
tensor_get: index 3 out of range for dim 1 of size 3
```

### API publique

| Fonction | Rôle |
| --- | --- |
| `tensor_new` | Créer un tenseur (données non initialisées) |
| `tensor_release` | Libérer un tenseur |
| `tensor_get` | Lire un élément |
| `tensor_set` | Écrire un élément |
| `tensor_view` | Créer une vue qui partage les données |
| `tensor_empty`, `tensor_zeros`, `tensor_ones`, `tensor_full` | Créer un tenseur vide, de zéros, de uns, d'une valeur |
| `tensor_from_data` | Créer un tenseur à partir de données copiées |
| `tensor_fill` | Remplir tous les éléments avec une valeur |
| `tensor_clone` | Copie indépendante, même disposition que la source |
| `tensor_add`, `tensor_sub`, `tensor_mul`, `tensor_div`, `tensor_mod`, `tensor_pow`, `tensor_maximum`, `tensor_minimum` | Opérations binaires élément par élément, dtype promu |
| `tensor_add_scalar`, `tensor_sub_scalar`, `tensor_mul_scalar`, `tensor_div_scalar`, `tensor_mod_scalar`, `tensor_pow_scalar`, `tensor_maximum_scalar`, `tensor_minimum_scalar` | Un tenseur et un nombre (valeur et dtype), dtype promu |
| `tensor_add_broadcast`, `tensor_sub_broadcast`, `tensor_mul_broadcast`, `tensor_div_broadcast`, `tensor_mod_broadcast`, `tensor_pow_broadcast`, `tensor_maximum_broadcast`, `tensor_minimum_broadcast` | Opérations binaires avec diffusion : `(2, 3)` avec `(3)` |
| `tensor_neg`, `tensor_abs`, `tensor_log`, `tensor_exp`, `tensor_sqrt`, `tensor_square`, `tensor_sign` | Opérations unaires élément par élément |
| `tensor_equal`, `tensor_not_equal`, `tensor_greater`, `tensor_less`, `tensor_greater_equal`, `tensor_less_equal` | Comparaisons élément par élément, résultat `bool` |
| `tensor_custom_binary_op`, `tensor_custom_unary_op` | Opération élément par élément avec vos propres fonctions |
| `tensor_reshape`, `tensor_transpose`, `tensor_permute` | Changer la shape ou l'ordre des dimensions |
| `tensor_unsqueeze`, `tensor_squeeze` | Ajouter ou retirer des dimensions de taille 1 |
| `tensor_slice`, `tensor_narrow` | Extraire une partie d'une dimension |
| `tensor_sum`, `tensor_mean`, `tensor_max`, `tensor_min`, `tensor_argmax`, `tensor_argmin` | Réductions le long d'un axe |
| `stats_prod`, `stats_mean`, `stats_average`, `stats_mode`, `stats_any`, `stats_all`, `stats_sort`, `stats_argsort` | Produit, moyenne, moyenne pondérée, valeur la plus fréquente, au moins un / tous non nuls, tri et indices de tri, le long d'un axe |
| `stats_percentile`, `stats_quantile`, `stats_quartile`, `stats_median`, `stats_iqr`, `stats_outlier_bounds`, `stats_robust_scale` | Percentiles (5 méthodes d'interpolation), quantiles, quartiles, médiane, écart interquartile, bornes de Tukey, mise à l'échelle robuste |
| `stats_var`, `stats_std`, `stats_squared_deviation` | Variance, écart-type et somme des carrés des écarts autour d'un centre (`ddof`) |
| `stats_logsumexp` | Logarithme d'une somme d'exponentielles, sans débordement (base de softmax et des pertes) |
| `stats_coefficient_of_variation`, `stats_ptp`, `stats_count_nonzero`, `stats_zscore`, `stats_zscore_value`, `stats_mean_scale`, `stats_minmax_scale` | Coefficient de variation, étendue, comptage des valeurs non nulles, z-score et échelles |
| `stats_se_mean`, `stats_se_freq`, `stats_class_centers`, `stats_fisher_z`, `stats_fisher_z_inverse` | Erreurs standard (population finie), centres de classes, transformée de Fisher |
| `stats_mean_absolute_deviation`, `stats_median_absolute_deviation` | Écart absolu moyen ou médian autour d'une moyenne, d'une médiane, d'un mode ou d'une valeur |
| `stats_gmean`, `stats_hmean`, `stats_qmean`, `stats_weighted_var`, `stats_moment`, `stats_skew`, `stats_kurtosis` | Moyennes géométrique, harmonique et quadratique (pondérées), variance pondérée, moments, asymétrie et aplatissement |
| `stats_cumsum`, `stats_cumprod`, `stats_cummax`, `stats_cummin`, `stats_cumsum_desc` | Cumuls le long d'un axe |
| `stats_cov`, `stats_pearson`, `stats_linregress` | Covariance, corrélation de Pearson et régression linéaire de deux vecteurs |
| `tensor_dot`, `tensor_matmul` | Produit scalaire, produit de matrices |
| `tensor_expand`, `tensor_broadcast`, `tensor_broadcast_to`, `tensor_broadcast_shape` | Diffusion |
| `tensor_contiguous`, `tensor_make_contiguous`, `tensor_cast`, `tensor_allclose` | Copie contiguë, conversion, égalité approchée |
| `tensor_zero` | Mettre tous les éléments à 0 |
| `tensor_storage_offset`, `tensor_is_view`, `tensor_same_storage`, `tensor_aliases` | Position et partage du storage |
| `tensor_equal_exact` | Savoir si deux tenseurs sont identiques |
| `tensor_swap`, `tensor_print` | Échanger deux tenseurs, afficher un tenseur |
| `tensor_copy` | Copier les éléments d'un tenseur dans un autre |
| `tensor_data`, `tensor_ndim`, `tensor_strides` | Données, dimensions et pas |
| `tensor_nbytes`, `tensor_itemsize`, `tensor_dtype` | Tailles et type |
| `tensor_offset`, `tensor_const_data` | Position de départ, données en lecture seule |
| `tensor_is_contiguous` | Savoir si les éléments sont rangés d'un seul bloc |
| `tensor_shape` | Obtenir la taille de chaque dimension |
| `tensor_numel` | Compter les éléments |
| `tensor_is_empty` | Savoir si le tenseur est vide |
| `tensor_is_valid` | Vérifier sa cohérence |
| `linalg_eye`, `linalg_diag`, `linalg_diagonal`, `linalg_tril`, `linalg_triu`, `linalg_vander`, `linalg_outer` | Matrice identité, diagonales, parties triangulaires, Vandermonde, produit extérieur |
| `random_*` | Tirages de tenseurs (voir Aléatoire) |
| `loss_*`, `activation_*` | Pertes, activations et leurs gradients (voir ci-dessus) |
| `proba_*` | Probabilités, combinatoire et lois (voir Probabilités) |
| `autograd_*` | Graphe de calcul et rétropropagation (voir Autograd) |
| `last_error`, `clear_error` | Lire et effacer le dernier message d'erreur |

`include/main.h` déclare aussi des fonctions internes : seules celles du tableau
sont exportées par la bibliothèque.

### En interne

- `storage` : mémoire partagée avec compteur de références, copie, clonage et
  redimensionnement.
- `dtype` : tailles, noms, familles, promotion, conversion et comparaison des types.

## Démarrage rapide

Il faut `gcc` et `make`.

```sh
cd api
make
```

Exemple, dans un fichier `demo.c` à la racine :

```c
#include <inttypes.h>
#include "main.h"

int main(void)
{
    const uint64_t shape[2] = {2, 3};
    tensor_t *t = tensor_new(2, shape, DT_INT32);

    if (!t){
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    printf("elements: %zu\n", tensor_numel(t));
    printf("shape: %" PRIu64 "x%" PRIu64 "\n",
        tensor_shape(t)[0], tensor_shape(t)[1]);
    tensor_release(t);
    return 0;
}
```

```sh
gcc -std=c11 demo.c -Iapi/include -Lapi -lfrost -o demo
LD_LIBRARY_PATH=api ./demo
```

```
elements: 6
shape: 2x3
```

## Performances

`bench/compare.py` compare libfrost, NumPy, une classe `Matrix` en Python pur et
une version Python optimisée à la main (listes natives, `sum(map(mul, ...))`),
fonction par fonction (`matmul`, `dot`, `add`), et vérifie que les résultats
sont identiques. Exemple (un seul cœur, `-O3 -flto`, médiane de 3 mesures,
`matmul` 1000 x 1000) :

| dtype | Python pur | NumPy | libfrost |
| --- | ---: | ---: | ---: |
| int32 | non mesuré (trop lent) | 2 205 ms | 1 430 ms |
| float64 | non mesuré (trop lent) | 1 346 ms | 996 ms |

Les temps absolus varient avec la fréquence du processeur ; les rapports restent
stables. `add` et `dot` sont en revanche 5 à 50 fois plus lents que NumPy : ils passent
par le moteur générique élément par élément. Résultats complets : [bench/resultats.md](bench/resultats.md).

## Tests

Les tests utilisent [Criterion](https://github.com/Snaipe/Criterion), avec
AddressSanitizer et UBSan.

```sh
cd api
make tests_run    # lancer les tests
make coverage     # couverture, avec gcovr
```

Les 768 tests passent (couverture : 95 % des lignes).

## Problèmes connus

Ils sont listés dans [ISSUES.md](ISSUES.md).

```sh
make issues       # les afficher dans le terminal
```

## Organisation

```
api/
├── include/        headers communs
├── src/
│   ├── error/      messages d'erreur
│   ├── storage/    mémoire
│   ├── tensor/     tenseurs et dtypes
│   ├── linalg/     algèbre linéaire
│   ├── stats/      statistiques
│   ├── random/     générateur aléatoire (xoshiro256**, tirages de tenseurs)
│   ├── activation/ fonctions d'activation et dérivées (9 activations)
│   ├── optim/      optimiseurs (structure posée, 30 prévus)
│   ├── layers/     couches à la torch.nn (structure posée)
│   ├── cnn/        convolutions et pooling (structure posée)
│   ├── nn/         réseaux séquentiels et entraînement (structure posée)
│   ├── models/     20 modèles à la scikit-learn (structure posée)
│   ├── cuddle/     tables de données en colonnes typées (CSV, filtres, groupby)
│   ├── proba/      probabilités, combinatoire et lois (51 fonctions)
│   ├── loss/       fonctions de perte et gradients (29 pertes)
│   └── autograd/   graphe de calcul (nœuds, feuilles, références, 27 opérations, 38 opérations fusionnées, rétropropagation)
└── tests/src/      tests
examples/           programmes d'exemple (cuddle_train.c)
bench/              comparaison avec NumPy et une classe Python pure
roadmap/            feuille de route du projet
docs/               documentation et site
tools/              scripts du projet (gen_protos.py génère PROTOTYPES.h)
```

Conventions : au plus 5 fonctions non statiques et 5 statiques par fichier ; les
fonctions de plus de 60 lignes et les fonctions primordiales (`new`, `get`,
`set`) ont leur propre fichier ; le code est commenté pour Doxygen.

## Documentation

- [Guide et référence de l'API](docs/api/index.md)
- [Conception interne](docs/backend/architecture.md)
- Pour la générer en local, avec Python 3.12, Doxygen et Graphviz :
  `cd docs && make`

## Licence

[MIT](LICENSE)
