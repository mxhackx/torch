---
title: Opérations élément par élément de libbackend : X-macros et moteurs
description: Conception des opérations binaires, unaires et personnalisées de libbackend en C : listes X-macro, moteurs tensor_elementwise et tensor_unary, calculs entiers sans comportement indéfini.
---
# Opérations élément par élément

## Deux listes, une ligne par opération

Les opérations sont décrites comme les dtypes, par des listes X-macro dans
`api/src/tensor/include/` :

```c
/* binary_op_list.def : enum, nom, calcul entier, calcul flottant */
BINARY_OP(OP_ADD, add, (int64_t)((uint64_t)x + (uint64_t)y), x + y)

/* unary_op_list.def : enum, nom, calcul entier, calcul flottant, dtype */
UNARY_OP(UOP_LOG, log, 0, log(x), FLOAT)
```

Dans les calculs, `x` et `y` valent des `int64_t` pour la partie entière et des
`double` pour la partie flottante. Le dernier champ d'une opération unaire donne
le dtype du résultat : `SAME` (celui de l'entrée) ou `FLOAT` (un `float32` pour
un entier ou un bool, sinon celui de l'entrée).

Une même ligne produit, à des endroits différents :

| Fichier | Ce qui est généré |
| --- | --- |
| `struct.h` | la constante de `tensor_op_t` ou `tensor_unary_op_t` |
| `proto.h` | le prototype `tensor_<nom>` |
| `operations.c`, `unary_ops.c` | la fonction `tensor_<nom>`, qui passe son nom au moteur |
| `elementwise.c`, `unary.c` | le calcul, dans le `switch` de `apply_binary` ou d'`apply_unary` |

**Ajouter une opération** revient à ajouter une ligne dans la liste, puis des
tests et une ligne dans la doc : les messages d'erreur citent automatiquement le
bon nom de fonction.

## Les moteurs

`tensor_elementwise` (binaire) et `tensor_unary` (unaire) font le même travail :

1. vérifier les arguments (tenseurs valides, shapes égales, opération valide) ;
2. créer le résultat contigu, au dtype promu ou au dtype choisi par la liste ;
3. pour chaque élément, avancer avec `tensor_next_index`, calculer la position
   avec `tensor_byte_offset` (strides et offset pris en compte), puis lire avec
   `tensor_load_value` ;
4. appliquer le calcul, entier et flottant ;
5. écrire avec `tensor_store_value`, qui convertit dans le dtype du résultat.

Les deux calculs sont faits à chaque élément et un seul est utilisé : l'entier
si le dtype du résultat est entier ou bool, le flottant sinon. Cela évite une
table de décision par dtype. Le coût est négligeable, et les calculs entiers
doivent donc être sûrs même quand leur résultat n'est pas utilisé.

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
(`custom_ops.c`) sont écrites à la main, avec un paramètre `fns` de plus.

Les moteurs prennent `fns` : `NULL` pour une opération de la liste, non nul pour
une opération personnalisée. Toute autre combinaison est refusée avec un
message, de même qu'une fonction `NULL` dans `fns`.

Comme les listes sont incluses à plusieurs endroits, chaque `.def` commence par
définir à vide la macro `*_CUSTOM` si l'inclusion ne la définit pas, et la
retire à la fin : un fichier n'a besoin de définir que les macros qui
l'intéressent.

## Comparaisons

Les comparaisons ont leur propre liste, `compare_list.def` (constante, nom,
expression), et leur propre moteur, `tensor_compare` (`compare.c`), qui rend un
tenseur `DT_BOOL`.

Elles ne passent pas par `tensor_load_value`. Pour chaque élément :

1. `dtype_compare` lit les deux valeurs avec leur dtype, les convertit vers le
   dtype promu et retourne -1, 0, 1, ou 2 si elles ne sont pas ordonnées (NaN) ;
2. `apply_compare` évalue l'expression de la liste avec `x` égal à ce code et
   `y` égal à 0 (`x > y` signifie donc « a plus grand que b ») ;
3. le code 2 est traité à part : seule `CMP_NE` est vraie.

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
