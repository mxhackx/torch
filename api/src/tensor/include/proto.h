#ifndef TENSOR_PROTO_H
    #define TENSOR_PROTO_H
    #include "struct.h"
    
int dtype_is_valid(int d);
int dtype_is_float(int d);
int dtype_is_int(int d);
int dtype_is_bool(int d);

size_t dtype_size(int d);
const char *dtype_name(int d);

int dtype_promote(int a, int b);
int dtype_can_cast(int from, int to);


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

/* ============================================================
 * Ordre : de la plus importante (1) à la moins importante (74)
 * ============================================================ */

/* 1  Crée un Tensor avec une shape et un dtype */
API tensor_t *tensor_new(uint8_t ndim, const uint64_t *shape, size_t shape_len, dtype_t dtype);

/* 2  Détruit le Tensor et libère son Storage si nécessaire */
API void tensor_release(tensor_t *tensor);

/* 3  Vérifie que les invariants du Tensor sont respectés */
API bool tensor_is_valid(const tensor_t *tensor);

/* 4  Nombre total d'éléments */
API size_t tensor_numel(const tensor_t *t);

/* 5  Taille de chaque dimension */
API const uint64_t *tensor_shape(const tensor_t *t);

/* 6  Lit un élément à partir de ses indices (copié dans out) */
API bool tensor_get(const tensor_t *t, const int64_t *indices, void *out);

/* 7  Modifie un élément à partir de ses indices */
API bool tensor_set(tensor_t *t, const int64_t *indices, const void *value);

/* 8  Accès direct aux données (lecture/écriture) */
API void *tensor_data(tensor_t *t);

/* 9  Nombre de dimensions */
API uint8_t tensor_ndim(const tensor_t *t);

/* 10 Pas en mémoire pour avancer dans chaque dimension */
API const int64_t *tensor_strides(const tensor_t *t);

/* 11 Taille totale des données en octets */
API size_t tensor_nbytes(const tensor_t *t);

/* 12 Taille d'un élément en octets */
API size_t tensor_itemsize(const tensor_t *t);

/* 13 Type des éléments */
API dtype_t tensor_dtype(const tensor_t *t);

/* 14 Vérifie si les données sont rangées d'un seul bloc, dans l'ordre */
API bool tensor_is_contiguous(const tensor_t *t);

/* 15 Crée une vue partageant le Storage */
API tensor_t *tensor_view(const tensor_t *t, uint8_t ndim, const int64_t *shape,
                        const int64_t *strides, int64_t offset);

/* 16 Change la shape (partage le Storage si possible, sinon copie) */
API tensor_t *tensor_reshape(const tensor_t *t, uint8_t ndim, const int64_t *shape);

/* 17 Renvoie une version contiguë (copie seulement si nécessaire) */
API tensor_t *tensor_contiguous(const tensor_t *t);

/* 18 Fait une copie indépendante */
API tensor_t *tensor_clone(const tensor_t *t);

/* 19 Copie les données de src dans dst */
API bool tensor_copy(tensor_t *dst, const tensor_t *src);

/* 20 Crée un Tensor à partir de données existantes (copiées) */
API tensor_t *tensor_from_data(const void *data, uint8_t ndim, const int64_t *shape,
                             dtype_t dtype);

/* 21 Crée un Tensor rempli de 0 */
API tensor_t *tensor_zeros(uint8_t ndim, const int64_t *shape, dtype_t dtype);

/* 22 Crée un Tensor rempli de 1 */
API tensor_t *tensor_ones(uint8_t ndim, const int64_t *shape, dtype_t dtype);

/* 23 Crée un Tensor rempli avec une valeur */
API tensor_t *tensor_full(uint8_t ndim, const int64_t *shape, dtype_t dtype,
                        const void *value);

/* 24 Crée un Tensor sans initialiser les données */
API tensor_t *tensor_empty(uint8_t ndim, const int64_t *shape, dtype_t dtype);

/* 25 Position de départ des données en mémoire */
API int64_t tensor_offset(const tensor_t *t);

/* 26 Vérifie si le Tensor est vide */
API bool tensor_is_empty(const tensor_t *t);

/* 27 Met tous les éléments à 0 */
API bool tensor_zero(tensor_t *t);

/* 28 Remplit tous les éléments avec une valeur */
API bool tensor_fill(tensor_t *t, const void *value);

/* 29 Accès aux données en lecture seule */
API const void *tensor_const_data(const tensor_t *t);

/* 30 Additionne élément par élément */
API tensor_t *tensor_add(const tensor_t *a, const tensor_t *b);

/* 31 Multiplie élément par élément */
API tensor_t *tensor_mul(const tensor_t *a, const tensor_t *b);

/* 32 Soustrait élément par élément */
API tensor_t *tensor_sub(const tensor_t *a, const tensor_t *b);

/* 33 Divise élément par élément */
API tensor_t *tensor_div(const tensor_t *a, const tensor_t *b);

/* 34 Multiplication de matrices */
API tensor_t *tensor_matmul(const tensor_t *a, const tensor_t *b);

/* 35 Somme des valeurs (sur un axe) */
API tensor_t *tensor_sum(const tensor_t *t, int axis, bool keepdim);

/* 36 Échange deux dimensions */
API tensor_t *tensor_transpose(const tensor_t *t, uint8_t dim0, uint8_t dim1);

/* 37 Réordonne les dimensions (dims : tableau de ndim indices) */
API tensor_t *tensor_permute(const tensor_t *t, const uint8_t *dims);

/* 38 Ajoute une dimension de taille 1 */
API tensor_t *tensor_unsqueeze(const tensor_t *t, uint8_t dim);

/* 39 Supprime les dimensions de taille 1 */
API tensor_t *tensor_squeeze(const tensor_t *t);

/* 40 Extrait une tranche [start, stop) avec un pas */
API tensor_t *tensor_slice(const tensor_t *t, uint8_t dim, int64_t start,
                         int64_t stop, int64_t step);

/* 41 Extrait une portion d'une dimension (début + longueur) */
API tensor_t *tensor_narrow(const tensor_t *t, uint8_t dim, int64_t start,
                          int64_t length);

/* 42 Étend virtuellement des dimensions, sans copie (strides à 0) */
API tensor_t *tensor_expand(const tensor_t *t, uint8_t ndim, const int64_t *shape);

/* 43 Aligne deux Tensors de shapes différentes (vues broadcastées) */
API bool tensor_broadcast(const tensor_t *a, const tensor_t *b,
                          tensor_t **out_a, tensor_t **out_b);

/* 44 Adapte un Tensor à une shape cible */
API tensor_t *tensor_broadcast_to(const tensor_t *t, uint8_t ndim, const int64_t *shape);

/* 45 Calcule la shape commune de deux shapes (false si incompatibles) */
API bool tensor_broadcast_shape(uint8_t ndim_a, const int64_t *shape_a,
                                uint8_t ndim_b, const int64_t *shape_b,
                            uint8_t *out_ndim, int64_t *out_shape);

/* 46 Compare : « égal ? » (résultat : Tensor booléen) */
API tensor_t *tensor_equal(const tensor_t *a, const tensor_t *b);

/* 47 Compare : « différent ? » */
API tensor_t *tensor_not_equal(const tensor_t *a, const tensor_t *b);

/* 48 Compare : « strictement plus grand ? » */
API tensor_t *tensor_greater(const tensor_t *a, const tensor_t *b);

/* 49 Compare : « strictement plus petit ? » */
API tensor_t *tensor_less(const tensor_t *a, const tensor_t *b);

/* 50 Compare : « plus grand ou égal ? » */
API tensor_t *tensor_greater_equal(const tensor_t *a, const tensor_t *b);

/* 51 Compare : « plus petit ou égal ? » */
API tensor_t *tensor_less_equal(const tensor_t *a, const tensor_t *b);

/* 52 Produit scalaire de deux vecteurs */
API tensor_t *tensor_dot(const tensor_t *a, const tensor_t *b);

/* 53 Moyenne des valeurs (sur un axe) */
API tensor_t *tensor_mean(const tensor_t *t, int axis, bool keepdim);

/* 54 Plus grande valeur (sur un axe) */
API tensor_t *tensor_max(const tensor_t *t, int axis, bool keepdim);

/* 55 Plus petite valeur (sur un axe) */
API tensor_t *tensor_min(const tensor_t *t, int axis, bool keepdim);

/* 56 Position de la plus grande valeur (sur un axe) */
API tensor_t *tensor_argmax(const tensor_t *t, int axis, bool keepdim);

/* 57 Position de la plus petite valeur (sur un axe) */
API tensor_t *tensor_argmin(const tensor_t *t, int axis, bool keepdim);

/* 58 Élève chaque élément à une puissance */
API tensor_t *tensor_pow(const tensor_t *base, const tensor_t *exponent);

/* 59 Logarithme de chaque élément */
API tensor_t *tensor_log(const tensor_t *t);

/* 60 Exponentielle de chaque élément */
API tensor_t *tensor_exp(const tensor_t *t);

/* 61 Racine carrée de chaque élément */
API tensor_t *tensor_sqrt(const tensor_t *t);

/* 62 Valeur absolue de chaque élément */
API tensor_t *tensor_abs(const tensor_t *t);

/* 63 Opposé de chaque élément */
API tensor_t *tensor_neg(const tensor_t *t);

/* 64 Transforme le Tensor lui-même en disposition contiguë */
API bool tensor_make_contiguous(tensor_t *t);

/* 65 Position de départ du Tensor dans son Storage */
API int64_t tensor_storage_offset(const tensor_t *t);

/* 66 Dit si le Tensor est une vue */
API bool tensor_is_view(const tensor_t *t);

/* 67 Vérifie si deux Tensors partagent le même Storage */
API bool tensor_same_storage(const tensor_t *a, const tensor_t *b);

/* 68 Dit si deux Tensors peuvent toucher les mêmes zones mémoire */
API bool tensor_aliases(const tensor_t *a, const tensor_t *b);

/* 69 Vérifie que deux Tensors sont strictement identiques */
API bool tensor_equal_exact(const tensor_t *a, const tensor_t *b);

/* 70 Compare deux Tensors avec une petite tolérance */
API bool tensor_allclose(const tensor_t *a, const tensor_t *b, double rtol, double atol);

/* 71 Change le type des éléments */
API tensor_t *tensor_cast(const tensor_t *t, dtype_t dtype);

/* 72 Envoie le Tensor vers un autre device ou backend */
//API tensor_t *tensor_to(const tensor_t *t, device_t device);

/* 73 Échange les contenus de deux Tensors */
API void tensor_swap(tensor_t *a, tensor_t *b);

/* 74 Affiche le tensor_t */
API void tensor_print(const tensor_t *t);

#endif