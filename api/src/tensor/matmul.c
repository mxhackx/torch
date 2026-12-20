/**
 * @file
 * @brief Produit scalaire et produit de matrices.
 */
#include "main.h"

/**
 * @brief Calcule un élément du produit : somme des a[k] * b[k].
 *
 * @param a Tenseur de gauche, 1 ou 2 dimensions.
 * @param b Tenseur de droite, 1 ou 2 dimensions.
 * @param row Ligne de a.
 * @param col Colonne de b.
 * @param out Adresse du résultat.
 * @param dtype Type du résultat.
 */
static void product(const tensor_t *a, const tensor_t *b, uint64_t row,
    uint64_t col, char *out, dtype_t dtype)
{
    uint64_t inner = a->shape[a->ndim - 1];
    uint64_t sum_i = 0;
    double sum_f = 0;
    int64_t i;
    int64_t j;
    double x;
    double y;

    for (uint64_t k = 0; k < inner; k++){
        size_t pa = a->offset + k * a->strides[a->ndim - 1]
            + (a->ndim == 2 ? row * a->strides[0] : 0);
        size_t pb = b->offset + k * b->strides[0]
            + (b->ndim == 2 ? col * b->strides[1] : 0);

        const char *ea = (const char *)storage_const_data(a->storage)
            + pa * dtype_size(a->dtype);
        const char *eb = (const char *)storage_const_data(b->storage)
            + pb * dtype_size(b->dtype);

        i = READ_INT(ea, a->dtype);
        j = READ_INT(eb, b->dtype);
        x = READ_AS(double, ea, a->dtype);
        y = READ_AS(double, eb, b->dtype);
        sum_i += (uint64_t)i * (uint64_t)j;
        sum_f += x * y;
    }
    tensor_store_value(out, dtype, (int64_t)sum_i, sum_f);
}

/**
 * @brief Moteur commun à dot et matmul, après vérification des dimensions.
 *
 * @param caller Nom de la fonction publique.
 * @param a Tenseur de gauche valide.
 * @param b Tenseur de droite valide.
 * @return Le produit, ou NULL en cas d'échec.
 */
static tensor_t *multiply(const char *caller, const tensor_t *a, const tensor_t *b)
{
    uint64_t rows = a->ndim == 2 ? a->shape[0] : 1;
    uint64_t cols = b->ndim == 2 ? b->shape[1] : 1;
    uint64_t shape[2] = {0};
    uint8_t ndim = 0;
    tensor_t *out;

    if (a->shape[a->ndim - 1] != b->shape[0]){
        set_error("%s: inner sizes differ (%" PRIu64 " and %" PRIu64 ")",
            caller, a->shape[a->ndim - 1], b->shape[0]);
        return NULL;
    }
    if (a->ndim == 2)
        shape[ndim++] = rows;
    if (b->ndim == 2)
        shape[ndim++] = cols;
    out = tensor_new(ndim, shape, ndim, dtype_promote(a->dtype, b->dtype));
    if (!out)
        return NULL;
    for (size_t n = 0; n < tensor_numel(out); n++)
        product(a, b, n / cols, n % cols, (char *)storage_data(out->storage)
            + n * dtype_size(out->dtype), out->dtype);
    return out;
}

/**
 * @brief Produit scalaire de deux vecteurs.
 *
 * @param a Vecteur.
 * @param b Vecteur de même taille.
 * @return Un scalaire du dtype promu, ou NULL en cas d'échec.
 */
tensor_t *tensor_dot(const tensor_t *a, const tensor_t *b)
{
    if (!tensor_is_valid("tensor_dot", a) || !tensor_is_valid("tensor_dot", b))
        return NULL;
    if (a->ndim != 1 || b->ndim != 1){
        set_error("tensor_dot: expects 1 dim, got %u and %u", a->ndim, b->ndim);
        return NULL;
    }
    return multiply("tensor_dot", a, b);
}

/**
 * @brief Produit de matrices.
 *
 * @param a Vecteur ou matrice.
 * @param b Vecteur ou matrice.
 * @return Le produit du dtype promu, ou NULL en cas d'échec.
 * @note Un vecteur à gauche compte comme une ligne, à droite comme une colonne,
 * et cette dimension disparaît du résultat.
 * @note Les lots (plus de 2 dimensions) ne sont pas gérés.
 */
tensor_t *tensor_matmul(const tensor_t *a, const tensor_t *b)
{
    if (!tensor_is_valid("tensor_matmul", a) || !tensor_is_valid("tensor_matmul", b))
        return NULL;
    if (!a->ndim || a->ndim > 2 || !b->ndim || b->ndim > 2){
        set_error("tensor_matmul: expects 1 or 2 dims, got %u and %u", a->ndim, b->ndim);
        return NULL;
    }
    return multiply("tensor_matmul", a, b);
}
