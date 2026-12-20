/**
 * @file
 * @brief Changement de shape.
 */
#include "main.h"

/**
 * @brief Calcule la shape demandée, en déduisant la dimension notée -1.
 *
 * @param ndim Nombre de dimensions demandées.
 * @param wanted Shape demandée.
 * @param numel Nombre d'éléments à conserver.
 * @param shape Reçoit la shape complète.
 * @return true si la shape contient exactement numel éléments.
 */
static bool resolve_shape(uint8_t ndim, const int64_t *wanted, size_t numel,
    uint64_t *shape)
{
    size_t known = 1;
    int unknown = -1;

    for (uint8_t i = 0; i < ndim; i++){
        if (wanted[i] == -1 && unknown < 0){
            unknown = i;
            continue;
        }
        if (wanted[i] < 0 || __builtin_mul_overflow(known, wanted[i], &known))
            return false;
        shape[i] = wanted[i];
    }
    if (unknown < 0)
        return known == numel;
    if (known == 0 || numel % known)
        return false;
    shape[unknown] = numel / known;
    return true;
}

/**
 * @brief Crée une vue contiguë d'une autre shape sur un tenseur contigu.
 *
 * @param tensor Tenseur contigu et non vide.
 * @param ndim Nombre de dimensions.
 * @param shape Shape, avec le même nombre d'éléments.
 * @return La vue, ou NULL en cas d'échec.
 */
static tensor_t *contiguous_view(const tensor_t *tensor, uint8_t ndim,
    const uint64_t *shape)
{
    uint64_t strides[MAX_NDIM] = {0};
    uint64_t stride = 1;

    for (int i = ndim - 1; i >= 0; i--){
        strides[i] = stride;
        stride *= shape[i];
    }
    return tensor_view(tensor, ndim, shape, ndim, strides, tensor->offset);
}

/**
 * @brief Change la shape en gardant les éléments dans l'ordre (z, y, x).
 *
 * @param tensor Tenseur source.
 * @param ndim Nombre de dimensions, de 0 à MAX_NDIM.
 * @param shape Shape voulue ; une dimension peut valoir -1, elle est déduite.
 * NULL accepté si ndim vaut 0.
 * @return Un tenseur contigu, ou NULL en cas d'échec.
 * @note Tenseur contigu : le storage est partagé. Sinon : les éléments sont
 * copiés. Un tenseur vide donne un nouveau tenseur vide.
 */
tensor_t *tensor_reshape(const tensor_t *tensor, uint8_t ndim,
    const int64_t *shape)
{
    uint64_t full[MAX_NDIM] = {0};
    tensor_t *copy;
    tensor_t *result = NULL;

    if (!tensor_is_valid("tensor_reshape", tensor)){
        set_error("tensor_reshape: tensor is not valid");
        return NULL;
    }
    if (ndim > MAX_NDIM || (ndim && !shape) ||
        !resolve_shape(ndim, shape, tensor_numel(tensor), full)){
        set_error("tensor_reshape: shape incompatible with %zu elements",
            tensor_numel(tensor));
        return NULL;
    }
    if (tensor_numel(tensor) == 0)
        return tensor_new(ndim, full, ndim, tensor->dtype);
    if (tensor_is_contiguous(tensor))
        return contiguous_view(tensor, ndim, full);
    copy = tensor_new(tensor->ndim, tensor->shape, tensor->ndim, tensor->dtype);
    if (copy && tensor_copy(copy, tensor))
        result = contiguous_view(copy, ndim, full);
    tensor_release(copy);
    return result;
}
