---
title: Opérations élément par élément de libtorch : X-macros et moteurs
description: Conception des opérations binaires, unaires et personnalisées de libtorch en C : listes X-macro, moteurs tensor_elementwise et tensor_unary, calculs entiers sans comportement indéfini.
---
# Opérations élément par élément

## Trois listes, une seule énumération

Les opérations sont décrites comme les dtypes, par des listes X-macro dans
`api/src/tensor/include/` :

```c
/* compare_list.def : enum, nom, expression sur le code de comparaison */
COMPARE_OP(CMP_LT, less, x < y)

/* unary_op_list.def : enum, nom, calcul entier, calcul flottant */
UNARY_OP(UOP_LOG, log, 0, log(x))

/* binary_op_list.def : enum, nom, calcul entier, calcul flottant */
BINARY_OP(OP_ADD, add, (int64_t)((uint64_t)x + (uint64_t)y), x + y)
```

Les trois listes alimentent **une seule énumération**, `tensor_op_t`
(`struct.h`), dans l'ordre comparaisons, unaires, binaires. Deux marqueurs,
`OP_UNARY_FIRST` et `OP_BINARY_FIRST`, séparent les genres : `op_kind(op)`
(`macros.h`) répond `OPK_CMP`, `OPK_UNARY` ou `OPK_BINARY` par deux
comparaisons, et chaque moteur refuse une opération d'un autre genre.

Dans les calculs, `x` et `y` valent des `int64_t` pour la partie entière et des
`double` pour la partie flottante. Les opérations `log`, `exp` et `sqrt` n'ont
pas de calcul entier utile (`0`) : leur résultat est calculé en flottant, car
`unary_out_dtype` (`unary.c`) donne un `float32` pour un entier ou un bool.

Une même ligne produit, à des endroits différents :

| Fichier | Ce qui est généré |
| --- | --- |
| `struct.h` | la constante de `tensor_op_t` |
| `proto.h` | le prototype `tensor_<nom>` |
| `operations.c`, `unary_ops.c` | la fonction `tensor_<nom>`, qui passe son nom au moteur |
| `macros.h` | le calcul, dans le `switch` de `binary_i/f`, `unary_i/f` ou `cmp_i/f` |

**Ajouter une opération** revient à ajouter une ligne dans la liste, puis des
tests et une ligne dans la doc : les messages d'erreur citent automatiquement le
bon nom de fonction.

## Les moteurs

`tensor_elementwise` (binaire), `tensor_unary` (unaire) et `tensor_compare`
(comparaison) font le même travail :

1. vérifier les arguments (tenseurs valides, shapes égales, opération du bon
   genre) ;
2. créer le résultat contigu, au dtype choisi : dtype promu (binaire),
   `unary_out_dtype` (unaire) ou `DT_BOOL` (comparaison) ;
3. pour chaque élément, calculer la position avec `tensor_byte_offset` (strides
   et offset pris en compte) puis avancer avec `tensor_next_index` ;
4. appeler `apply_op` (`apply.c`) ;
5. pour une opération personnalisée, lire avec `READ_AS`, appeler `fns->i` et
   `fns->f`, puis écrire avec `tensor_store_value`.

`apply_op` lit chaque opérande avec son dtype (`READ_AS`), le convertit dans le
dtype promu, calcule avec `APPLY_OP`, puis écrit le résultat dans le dtype de
sortie avec `tensor_store_value`. Le calcul se fait donc dans le vrai type de
l'opération : `int32_t`, `float`, etc., et non toujours en `int64_t` ou `double`.

### Les macros et fonctions inline (`macros.h`)

| Nom | Rôle |
| --- | --- |
| `READ_AS(T, p, d)` | lit `*p` selon le dtype `d` et convertit en `T` (0 si `p` est `NULL`) |
| `READ_INT(p, d)` | comme `READ_AS(int64_t, …)`, mais 0 pour un flottant (évite la conversion indéfinie d'un `NaN`) |
| `PICK_OP_FUNC(k, op, x, y)` | choisit, avec `_Generic`, la variante flottante ou entière selon le type de `x` |
| `APPLY_OP(T, kind, op, x, y)` | choisit la famille (binaire, unaire, comparaison) et convertit le résultat en `T` |
| `binary_i/f`, `unary_i/f`, `cmp_i/f` | les six calculs : un `switch` sur la constante, généré par les listes |
| `op_kind(op)` | genre d'une opération |

Ces définitions sont dans un header à part pour ne pas alourdir `main.h`.

## Calculs entiers sans comportement indéfini

L'AddressSanitizer et l'UBSan sont actifs pour les tests : un débordement d'entier
signé arrêterait la suite.

- `+`, `-`, `*` et la puissance se font en `uint64_t`, puis reviennent en
  `int64_t` : le débordement est un retour modulo 2^64.
- `op_int_div` et `op_int_mod` (`int_math.c`) renvoient 0 pour un diviseur nul et
  traitent `INT64_MIN / -1`. Le moteur refuse la division entière par zéro
  avant d'appeler le calcul, avec un message d'erreur.
- `op_int_pow` utilise l'exponentiation rapide ; un exposant négatif donne 0,
  sauf pour `1` et `-1`.

Les calculs flottants suivent la norme IEEE : `inf`, `-inf` et `NaN` ne sont
pas des erreurs.

## Opérations personnalisées

`BINARY_OP_CUSTOM(enum, nom)` et `UNARY_OP_CUSTOM(enum, nom)` déclarent une
opération dont les calculs viennent de l'appelant. Seule la constante est
générée : `tensor_custom_binary_op` et `tensor_custom_unary_op`
(`custom_ops.c`) sont écrites à la main, avec un paramètre `fns` de plus. Leurs calculs sont
appelés par le moteur, hors de `apply_op`.

Les moteurs prennent `fns` : `NULL` pour une opération de la liste, non nul pour
une opération personnalisée. Toute autre combinaison est refusée avec un
message, de même qu'une fonction `NULL` dans `fns`.

Comme les listes sont incluses à plusieurs endroits, chaque `.def` commence par
définir à vide la macro `*_CUSTOM` si l'inclusion ne la définit pas, et la
retire à la fin : un fichier n'a besoin de définir que les macros qui
l'intéressent.

## Opérations avec diffusion

`tensor_elementwise` exige deux shapes identiques et ne change pas. Pour
combiner des shapes différentes (des poids de 2 dimensions avec un tenseur de
4, un vecteur avec une matrice), `tensor_broadcast_elementwise`
(`broadcast_op.c`) fait trois choses :

1. valide les deux tenseurs, avec le nom de l'appelant dans le message ;
2. demande à `tensor_broadcast` deux vues de même shape, sans copie (stride nul
   sur les dimensions répétées) ;
3. appelle `tensor_elementwise` sur ces vues, puis libère les vues.

Les fonctions publiques `tensor_<op>_broadcast` (`operations_broadcast.c`) et
`tensor_<op>_scalar` (`operations_scalar.c`) sont générées depuis
`binary_op_list.def`, comme `tensor_<op>`. Les premières appellent cette
fonction ; les secondes appellent `tensor_scalar` avec la valeur et le dtype de
l'appelant. Les prototypes sont générés de la même façon, dans `proto.h`.

Les dimensions sont alignées à droite : elles doivent être égales, ou l'une des
deux vaut 1. Un poids par ligne d'une matrice `(n, 3)` doit donc avoir la shape
`(n, 1)`, pas `(n)`. La fonction est interne (pas de `API`) : `stats` l'appelle
avec `OP_MUL`, `OP_SUB` ou `OP_DIV`.

## Opérations avec un scalaire

`tensor_scalar` (`scalar.c`) combine un tenseur et une seule valeur, lue avec
son propre dtype. Le paramètre `rop` donne l'ordre : `false` calcule
`tenseur op scalaire`, `true` calcule `scalaire op tenseur`, ce qui compte pour
`-`, `/`, `%` et `**`. Le scalaire est lu une seule fois, sous la forme entière
ou flottante qui correspond au dtype promu, puis `apply_scalar_op` (`apply.c`)
calcule chaque élément. Une division ou un modulo entier par zéro est refusé,
que le zéro soit le scalaire ou un élément du tenseur. Les vérifications sont
dans `check_scalar_args` (`check_scalar.c`), pour que `tensor_scalar`, qui
dépasse 60 lignes, reste seule dans son fichier.

## Comparaisons

Les comparaisons ont leur propre liste, `compare_list.def` (constante, nom,
expression), et leur propre moteur, `tensor_compare` (`compare.c`), qui rend un
tenseur `DT_BOOL`. Pour chaque élément :

1. `apply_op` lit les deux valeurs, les convertit vers le dtype promu ;
2. `cmp_i` ou `cmp_f` calcule un code -1, 0 ou 1 (plus petit, égal, plus
   grand) ;
3. l'expression de la liste est évaluée avec `x` égal à ce code et `y` égal à 0
   (`x > y` signifie donc « a plus grand que b ») ;
4. si un opérande est `NaN`, `cmp_f` répond directement : seule `CMP_NE` est
   vraie.

Une comparaison de plus s'ajoute par une ligne dans la liste et un prototype
dans `proto.h`.

## Choix et limites

- **Pas de diffusion** : les shapes doivent être égales.
- **Un `switch` plutôt qu'une table de pointeurs** : les calculs restent sous les
  yeux dans la liste, sans fonction générée par opération.
- **Division entière** : elle tronque vers zéro et le modulo suit le signe de `a`.
  PyTorch fait une division vraie et un reste de même signe que le diviseur
  (voir `ISSUES.md`, n° 17).
- **Appel indirect** pour les opérations personnalisées : une fonction par
  élément, plus lente que les opérations de la liste.
