/**
 * @file
 * @brief Égalité approchée de deux tenseurs.
 */
#include <math.h>
#include "main.h"

/**
 * @brief Vérifie que tous les éléments sont proches.
 *
 * @param a Premier tenseur.
 * @param b Second tenseur, référence de la tolérance relative.
 * @param rtol Tolérance relative, positive ou nulle.
 * @param atol Tolérance absolue, positive ou nulle.
 * @return true si |a - b| <= atol + rtol * |b| partout ; false aussi en cas d'erreur.
 * @note Un NaN n'est proche de rien. Deux infinis de même signe sont égaux.
 * @note Les shapes doivent être égales ; les dtypes peuvent différer.
 */
bool tensor_allclose(const tensor_t *a, const tensor_t *b, double rtol, double atol)
{
    uint64_t indices[MAX_NDIM] = {0};
    double x;
    double y;
    const void *a_data;
    const void *b_data;

    if (!tensor_is_valid("tensor_allclose", a) || !tensor_is_valid("tensor_allclose", b))
        return false;
    if (a->ndim != b->ndim || memcmp(a->shape, b->shape, a->ndim * sizeof(*a->shape))
        || !(rtol >= 0) || !(atol >= 0)){
        set_error("tensor_allclose: shape mismatch or negative tolerance");
        return false;
    }
    a_data = storage_const_data(a->storage);
    b_data = storage_const_data(b->storage);
    for (size_t n = 0; n < tensor_numel(a); n++){
        x = READ_AS(double, a_data + tensor_byte_offset(a, indices), a->dtype);
        y = READ_AS(double, b_data + tensor_byte_offset(b, indices), b->dtype);
        if (x != y && !(isfinite(x) && isfinite(y) && fabs(x - y) <= atol + rtol * fabs(y)))
            return false;
        tensor_next_index(a, indices);
    }
    return true;
}
