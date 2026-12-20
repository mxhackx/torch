/**
 * @file
 * @brief Copie contiguë et changement de dtype.
 */
#include "main.h"

/**
 * @brief Donne une version contiguë d'un tenseur.
 *
 * @param tensor Tenseur source.
 * @return Un tenseur à libérer, ou NULL en cas d'échec.
 * @note Source déjà contiguë : le storage est partagé. Sinon les éléments sont copiés.
 */
tensor_t *tensor_contiguous(const tensor_t *tensor)
{
    tensor_t *out;

    if (!tensor_is_valid("tensor_contiguous", tensor))
        return NULL;
    if (tensor_is_contiguous(tensor))
        return tensor_view(tensor, tensor->ndim, tensor->shape, tensor->ndim,
            tensor->strides, tensor->offset);
    out = tensor_new(tensor->ndim, tensor->shape, tensor->ndim, tensor->dtype);
    if (out && !tensor_copy(out, tensor)){
        tensor_release(out);
        return NULL;
    }
    return out;
}

/**
 * @brief Rend le tenseur lui-même contigu.
 *
 * @param tensor Tenseur modifié.
 * @return true en cas de succès, false sinon (le tenseur ne change pas).
 * @note Un tenseur non contigu reçoit un nouveau storage : il ne partage plus
 * ses données avec les autres vues.
 */
bool tensor_make_contiguous(tensor_t *tensor)
{
    tensor_t *copy;

    if (!tensor_is_valid("tensor_make_contiguous", tensor))
        return false;
    if (tensor_is_contiguous(tensor))
        return true;
    copy = tensor_contiguous(tensor);
    if (!copy)
        return false;
    tensor_swap(tensor, copy);
    tensor_release(copy);
    return true;
}

/**
 * @brief Convertit un flottant en int64_t sans comportement indéfini.
 *
 * @param f Valeur.
 * @return La valeur tronquée vers zéro, bornée aux limites ; 0 pour un NaN.
 */
static int64_t to_int(double f)
{
    if (f != f)
        return 0;
    if (f >= 9223372036854775807.0)
        return INT64_MAX;
    if (f <= -9223372036854775808.0)
        return INT64_MIN;
    return (int64_t)f;
}

/**
 * @brief Crée une copie dans un autre dtype.
 *
 * @param tensor Tenseur source.
 * @param dtype Type voulu.
 * @return Un nouveau tenseur contigu, ou NULL en cas d'échec.
 * @note Flottant vers entier : troncature vers zéro. Vers bool : vrai si la
 * valeur n'est pas nulle. Les données sont copiées même si le dtype est le même.
 */
tensor_t *tensor_cast(const tensor_t *tensor, dtype_t dtype)
{
    uint64_t indices[MAX_NDIM] = {0};
    tensor_t *out;
    const char *data;
    char *dst;
    int64_t i;
    double f;
    dtype_kind_t kind;
    bool src_kind;

    if (!tensor_is_valid("tensor_cast", tensor) || !dtype_is_valid("tensor_cast", dtype))
        return NULL;
    out = tensor_new(tensor->ndim, tensor->shape, tensor->ndim, dtype);
    if (!out)
        return NULL;
    data = storage_const_data(tensor->storage);
    dst = storage_data(out->storage);
    kind = dtype_kind(dtype);
    src_kind = dtype_is_float(tensor->dtype);
    for (size_t n = 0; n < tensor_numel(out); n++){
        const char *p = data + tensor_byte_offset(tensor, indices);

        if (src_kind){
            f = READ_AS(double, p, tensor->dtype);
            if (kind == KIND_BOOL)
                i = f != 0;                                  /* NaN donne vrai, comme NumPy */
            else
                i = to_int(f);
        } else {
            i = READ_AS(int64_t, p, tensor->dtype);          /* exact */
            f = (double)i;
        }
        tensor_store_value(dst + n * dtype_size(dtype), dtype, i, f);
        tensor_next_index(tensor, indices);
    }
    return out;
}
