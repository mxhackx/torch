/**
 * @file
 * @brief Prototypes des tenseurs et des dtypes.
 */
#ifndef TENSOR_PROTO_H
    #define TENSOR_PROTO_H
    #include "struct.h"
int dtype_is_valid(const char *caller, int d);
int dtype_is_float(int d);
int dtype_is_int(int d);
int dtype_is_bool(int d);

size_t dtype_size(int d);
const char *dtype_name(int d);
void *free_and_return_null(void *data);
int dtype_promote(int a, int b);
int dtype_can_cast(int from, int to);
int dtype_kind(int d);
bool check_tensor_layout(const tensor_t *tensor);
int apply_op(const char *caller, const void *va, const void *vb, dtype_t da, dtype_t db, dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype, op_kind_t op_type);
size_t tensor_byte_offset(const tensor_t *tensor, const uint64_t *indices);
void tensor_next_index(const tensor_t *tensor, uint64_t *indices);
void tensor_byte_range(const tensor_t *tensor, size_t *first, size_t *last);
void tensor_store_value(void *p, dtype_t dtype, int64_t i, double f);
int64_t op_int_div(int64_t x, int64_t y);
int64_t op_int_mod(int64_t x, int64_t y);
int64_t op_int_pow(int64_t base, int64_t exponent);
tensor_t *tensor_elementwise(const char *caller, const tensor_t *a,
    const tensor_t *b, tensor_op_t op, const binary_fns_t *fns);
bool check_scalar_args(const char *caller, const tensor_t *tensor,
    const void *value, dtype_t value_dtype, tensor_op_t op, const binary_fns_t *fns);
tensor_t *tensor_scalar(const char *caller, const tensor_t *a, const void *value,
    dtype_t dtype_value, tensor_op_t op, const binary_fns_t *fns, bool rop);
tensor_t *tensor_broadcast_elementwise(const char *caller, const tensor_t *a,
    const tensor_t *b, tensor_op_t op, const binary_fns_t *fns);
tensor_t *tensor_unary(const char *caller, const tensor_t *tensor,
    tensor_op_t op, const unary_fns_t *fns);
tensor_t *tensor_compare(const char *caller, const tensor_t *a,
    const tensor_t *b, tensor_op_t op);
dtype_t reduce_dtype(dtype_t dtype, tensor_reduce_t op);
bool check_reduce(const char *caller, const tensor_t *tensor, int *axis,
    tensor_reduce_t op);
tensor_t *tensor_reduce(const char *caller, const tensor_t *tensor, int axis,
    bool keepdim, tensor_reduce_t op);
int64_t to_int(double f);
bool check_shape_args(const char *caller, uint8_t ndim, const uint64_t *shape,
    size_t shape_len, dtype_t dtype);
bool tensor_position(const char *caller, const tensor_t *t, const int64_t *indices,
    size_t len, size_t *byte_offset);
int apply_bit_scalar_op(const char *caller, const void *va, int64_t vi, double vf, dtype_t da, dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype, op_kind_t op_type);
int apply_scalar_op(const char *caller, int64_t vai, double vaf, int64_t vbi, double vbf, dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype, op_kind_t op_type);
/* device_t : à adapter (ici supposé défini dans le module storage) */

/*
 * Conventions supposées (à adapter) :
 *  - Les fonctions qui créent un Tensor renvoient un tensor_t * (NULL en cas d'échec).
 *  - Les fonctions qui modifient un Tensor existant renvoient bool (true = succès).
 *  - Les opérations numériques renvoient un nouveau Tensor (NULL en cas d'échec).
 *  - Les vues partagent le Storage : elles appellent storage_retain,
 *    et tensor_release appelle storage_release.
 *  - Les valeurs (value, out) sont des pointeurs vers un élément du dtype du Tensor.
 *  - Les axes sont des int : un axe négatif compte depuis la fin.
 *  - shape/strides sont des tableaux de MAX_NDIM int64_t dans tensor_t ;
 *    ndim (uint8_t) donne le nombre de dimensions utilisées.
 *  - offset est exprimé en nombre d'éléments dans le Storage.
 *    tensor_offset et tensor_storage_offset lisent donc le même champ.
 */

/* Dans chaque partie : de la plus importante (1) à la moins importante (74). */

/* ============================================================
 * Fonctions implémentées
 * ============================================================ */

/** @brief Crée un Tensor avec une shape et un dtype (n° 1) */
API tensor_t *tensor_new(uint8_t ndim, const uint64_t *shape, size_t shape_len, dtype_t dtype);

/** @brief Détruit le Tensor et libère son Storage si nécessaire (n° 2) */
API void tensor_release(tensor_t *tensor);

/** @brief Vérifie que les invariants du Tensor sont respectés (n° 3) */
bool tensor_is_valid(const char *caller, const tensor_t *tensor);

/** @brief Nombre total d'éléments (n° 4) */
API size_t tensor_numel(const tensor_t *tensor);

/** @brief Taille de chaque dimension (n° 5) */
API const uint64_t *tensor_shape(const tensor_t *tensor);

/** @brief Lit un élément à partir de ses indices (copié dans out) (n° 6) */
API bool tensor_get(const tensor_t *tensor, const int64_t *indices, size_t indices_len, void *out);

/** @brief Modifie un élément à partir de ses indices (n° 7) */
API bool tensor_set(tensor_t *tensor, const int64_t *indices, size_t indices_len, const void *value);

/** @brief Accès direct aux données (lecture/écriture) (n° 8) */
API void *tensor_data(tensor_t *tensor);

/** @brief Nombre de dimensions (n° 9) */
API uint8_t tensor_ndim(const tensor_t *tensor);

/** @brief Pas en mémoire pour avancer dans chaque dimension (n° 10) */
API const uint64_t *tensor_strides(const tensor_t *tensor);

/** @brief Taille totale des données en octets (n° 11) */
API size_t tensor_nbytes(const tensor_t *tensor);

/** @brief Taille d'un élément en octets (n° 12) */
API size_t tensor_itemsize(const tensor_t *tensor);

/** @brief Type des éléments (n° 13) */
API dtype_t tensor_dtype(const tensor_t *tensor);

/** @brief Vérifie si les données sont rangées d'un seul bloc, dans l'ordre (n° 14) */
API bool tensor_is_contiguous(const tensor_t *tensor);

/** @brief Crée une vue partageant le Storage (n° 15) */
API tensor_t *tensor_view(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape, size_t shape_len, const uint64_t *strides, size_t offset);

/** @brief Fait une copie indépendante (n° 18) */
API tensor_t *tensor_clone(const tensor_t *tensor);

/** @brief Copie les données de src dans dst (n° 19) */
API bool tensor_copy(tensor_t *dst, const tensor_t *src);

/** @brief Crée un Tensor à partir de données existantes (copiées) (n° 20) */
API tensor_t *tensor_from_data(const void *data, size_t data_nbytes, uint8_t ndim,
    const uint64_t *shape, size_t shape_len, dtype_t dtype);

/** @brief Crée un Tensor rempli de 0 (n° 21) */
API tensor_t *tensor_zeros(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype);

/** @brief Crée un Tensor rempli de 1 (n° 22) */
API tensor_t *tensor_ones(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype);

/** @brief Crée un Tensor rempli avec une valeur (n° 23) */
API tensor_t *tensor_full(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype, const void *value);

/** @brief Crée un Tensor sans initialiser les données (n° 24) */
API tensor_t *tensor_empty(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype);

/** @brief Position de départ des données en mémoire (n° 25) */
API uint64_t tensor_offset(const tensor_t *tensor);

/** @brief Vérifie si le Tensor est vide (n° 26) */
API bool tensor_is_empty(const tensor_t *tensor);

/** @brief Remplit tous les éléments avec une valeur (n° 28) */
API bool tensor_fill(tensor_t *tensor, const void *value);

/** @brief Accès aux données en lecture seule (n° 29) */
API const void *tensor_const_data(const tensor_t *tensor);

/**
 * @name Opérations binaires élément par élément (n° 30-33, 58)
 * Générées depuis binary_op_list.def : tensor_add, tensor_sub, tensor_mul,
 * tensor_div, tensor_mod et tensor_pow, toutes de la forme (a, b).
 * @{
 */
    #define BINARY_OP(enu, name, op_i, op_f) \
API tensor_t *tensor_##name(const tensor_t *a, const tensor_t *b);
    #include "binary_op_list.def"
    #undef BINARY_OP
/** @} */

/** @brief Opération binaire personnalisée : fns->i pour les entiers, fns->f pour les flottants */
API tensor_t *tensor_custom_binary_op(const tensor_t *a, const tensor_t *b,
    const binary_fns_t *fns);

/**
 * @name Opérations unaires élément par élément (n° 59-63)
 * Générées depuis unary_op_list.def : tensor_neg, tensor_abs, tensor_log,
 * tensor_exp et tensor_sqrt, toutes de la forme (tensor).
 * @{
 */
    #define UNARY_OP(enu, name, op_i, op_f) \
API tensor_t *tensor_##name(const tensor_t *tensor);
    #include "unary_op_list.def"
    #undef UNARY_OP
/** @} */

/** @brief Compare : « égal ? » (résultat : Tensor booléen) (n° 46) */
API tensor_t *tensor_equal(const tensor_t *a, const tensor_t *b);

/** @brief Compare : « différent ? » (n° 47) */
API tensor_t *tensor_not_equal(const tensor_t *a, const tensor_t *b);

/** @brief Compare : « strictement plus grand ? » (n° 48) */
API tensor_t *tensor_greater(const tensor_t *a, const tensor_t *b);

/** @brief Compare : « strictement plus petit ? » (n° 49) */
API tensor_t *tensor_less(const tensor_t *a, const tensor_t *b);

/** @brief Compare : « plus grand ou égal ? » (n° 50) */
API tensor_t *tensor_greater_equal(const tensor_t *a, const tensor_t *b);

/** @brief Compare : « plus petit ou égal ? » (n° 51) */
API tensor_t *tensor_less_equal(const tensor_t *a, const tensor_t *b);

/** @brief Opération unaire personnalisée : fns->i pour les entiers, fns->f pour les flottants */
API tensor_t *tensor_custom_unary_op(const tensor_t *tensor,
    const unary_fns_t *fns);

/** @brief Met tous les éléments à 0 (n° 27) */
API bool tensor_zero(tensor_t *tensor);

/** @brief Position de départ du Tensor dans son Storage (n° 65) */
API int64_t tensor_storage_offset(const tensor_t *tensor);

/** @brief Dit si le Tensor est une vue (n° 66) */
API bool tensor_is_view(const tensor_t *tensor);

/** @brief Vérifie si deux Tensors partagent le même Storage (n° 67) */
API bool tensor_same_storage(const tensor_t *a, const tensor_t *b);

/** @brief Dit si deux Tensors peuvent toucher les mêmes zones mémoire (n° 68) */
API bool tensor_aliases(const tensor_t *a, const tensor_t *b);

/** @brief Vérifie que deux Tensors sont strictement identiques (n° 69) */
API bool tensor_equal_exact(const tensor_t *a, const tensor_t *b);

/** @brief Échange les contenus de deux Tensors (n° 73) */
API void tensor_swap(tensor_t *a, tensor_t *b);

/** @brief Affiche le tensor_t (n° 74) */
API void tensor_print(const tensor_t *tensor);

/** @brief Change la shape (partage le Storage si possible, sinon copie) (n° 16) */
API tensor_t *tensor_reshape(const tensor_t *tensor, uint8_t ndim, const int64_t *shape);

/** @brief Échange deux dimensions (n° 36) */
API tensor_t *tensor_transpose(const tensor_t *tensor, uint8_t dim0, uint8_t dim1);

/** @brief Réordonne les dimensions (dims : tableau de ndim indices) (n° 37) */
API tensor_t *tensor_permute(const tensor_t *tensor, const uint8_t *dims);

/** @brief Ajoute une dimension de taille 1 (n° 38) */
API tensor_t *tensor_unsqueeze(const tensor_t *tensor, uint8_t dim);

/** @brief Supprime les dimensions de taille 1 (n° 39) */
API tensor_t *tensor_squeeze(const tensor_t *tensor);

/** @brief Extrait une tranche [start, stop) avec un pas (n° 40) */
API tensor_t *tensor_slice(const tensor_t *tensor, uint8_t dim, int64_t start,
                         int64_t stop, int64_t step);

/** @brief Extrait une portion d'une dimension (début + longueur) (n° 41) */
API tensor_t *tensor_narrow(const tensor_t *tensor, uint8_t dim, int64_t start,
                          int64_t length);

/** @brief Renvoie une version contiguë (copie seulement si nécessaire) (n° 17) */
API tensor_t *tensor_contiguous(const tensor_t *tensor);

/** @brief Multiplication de matrices (n° 34) */
API tensor_t *tensor_matmul(const tensor_t *a, const tensor_t *b);

/** @brief Somme des valeurs (sur un axe) (n° 35) */
API tensor_t *tensor_sum(const tensor_t *tensor, int axis, bool keepdim);

/** @brief Étend virtuellement des dimensions, sans copie (strides à 0) (n° 42) */
API tensor_t *tensor_expand(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape);

/** @brief Aligne deux Tensors de shapes différentes (vues broadcastées) (n° 43) */
API bool tensor_broadcast(const tensor_t *a, const tensor_t *b,
                          tensor_t **out_a, tensor_t **out_b);

/** @brief Adapte un Tensor à une shape cible (n° 44) */
API tensor_t *tensor_broadcast_to(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape);

/** @brief Calcule la shape commune de deux shapes (false si incompatibles) (n° 45) */
API bool tensor_broadcast_shape(uint8_t ndim_a, const uint64_t *shape_a,
    uint8_t ndim_b, const uint64_t *shape_b, uint8_t *out_ndim, uint64_t *out_shape);

/** @brief Produit scalaire de deux vecteurs (n° 52) */
API tensor_t *tensor_dot(const tensor_t *a, const tensor_t *b);

/** @brief Moyenne des valeurs (sur un axe) (n° 53) */
API tensor_t *tensor_mean(const tensor_t *tensor, int axis, bool keepdim);

/** @brief Plus grande valeur (sur un axe) (n° 54) */
API tensor_t *tensor_max(const tensor_t *tensor, int axis, bool keepdim);

/** @brief Plus petite valeur (sur un axe) (n° 55) */
API tensor_t *tensor_min(const tensor_t *tensor, int axis, bool keepdim);

/** @brief Position de la plus grande valeur (sur un axe) (n° 56) */
API tensor_t *tensor_argmax(const tensor_t *tensor, int axis, bool keepdim);

/** @brief Position de la plus petite valeur (sur un axe) (n° 57) */
API tensor_t *tensor_argmin(const tensor_t *tensor, int axis, bool keepdim);

/** @brief Transforme le Tensor lui-même en disposition contiguë (n° 64) */
API bool tensor_make_contiguous(tensor_t *tensor);

/** @brief Compare deux Tensors avec une petite tolérance (n° 70) */
API bool tensor_allclose(const tensor_t *a, const tensor_t *b, double rtol, double atol);

/** @brief Change le type des éléments (n° 71) */
API tensor_t *tensor_cast(const tensor_t *tensor, dtype_t dtype);

/* ============================================================
 * Fonctions à implémenter
 * ============================================================ */

/** @brief Envoie le Tensor vers un autre device ou backend (n° 72) */
//API tensor_t *tensor_to(const tensor_t *tensor, device_t device);
/* Éléments par élément (sign et square passent par unary_op_list.def,
   maximum et minimum par binary_op_list.def : prototypes générés) */
API tensor_t *tensor_sign(const tensor_t *tensor);
API tensor_t *tensor_square(const tensor_t *tensor);
API tensor_t *tensor_maximum(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_minimum(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_clamp(const tensor_t *tensor, double min, double max);
API tensor_t *tensor_where(const tensor_t *cond, const tensor_t *a,
                           const tensor_t *b);

/**
 * @name Opérations avec un scalaire et avec diffusion (n° 30-33, 58)
 * Générées depuis binary_op_list.def : tensor_<nom>_scalar (tenseur, valeur,
 * dtype) et tensor_<nom>_broadcast (a, b), pour add, sub, mul, div, mod et pow.
 * @{
 */
    #define BINARY_OP(enu, name, op_i, op_f) \
API tensor_t *tensor_##name##_scalar(const tensor_t *tensor, const void *value, \
    dtype_t dtype); \
API tensor_t *tensor_##name##_broadcast(const tensor_t *a, const tensor_t *b);
    #include "binary_op_list.def"
    #undef BINARY_OP
/** @} */

/* Aléatoire */
API tensor_t *tensor_randn(uint8_t ndim, const uint64_t *shape,
                           size_t shape_len, dtype_t dtype, uint64_t seed);

/* En place */
API bool tensor_add_(tensor_t *dst, const tensor_t *src, double alpha);
API bool tensor_addcmul_(tensor_t *dst, const tensor_t *a, const tensor_t *b,
                         double value);
#endif
