/**
 * @file
 * @brief Vues sur une partie d'une dimension.
 */
#include "main.h"

/**
 * @brief Construit la vue d'une partie d'une dimension.
 *
 * @param tensor Tenseur source valide.
 * @param dim Dimension réduite, valide.
 * @param start Premier indice gardé.
 * @param length Nombre d'éléments gardés.
 * @param step Écart entre deux indices gardés, au moins 1.
 * @return La vue, ou NULL en cas d'échec.
 * @note Un résultat vide a son propre storage : un tenseur vide ne peut pas
 * partager un storage non vide.
 */
static tensor_t *cut(const tensor_t *tensor, uint8_t dim, uint64_t start,
    uint64_t length, uint64_t step)
{
    uint64_t shape[MAX_NDIM];
    uint64_t strides[MAX_NDIM];
    size_t offset = tensor->offset;

    memcpy(shape, tensor->shape, sizeof(shape));
    memcpy(strides, tensor->strides, sizeof(strides));
    shape[dim] = length;
    for (uint8_t i = 0; i < tensor->ndim; i++)
        if (shape[i] == 0)
            return tensor_new(tensor->ndim, shape, tensor->ndim, tensor->dtype);
    offset += start * strides[dim];
    if (length > 1)
        strides[dim] *= step;
    return tensor_view(tensor, tensor->ndim, shape, tensor->ndim, strides,
        offset);
}

/**
 * @brief Extrait length éléments d'une dimension à partir de start.
 *
 * @param tensor Tenseur source.
 * @param dim Dimension à réduire.
 * @param start Premier indice ; négatif, il compte depuis la fin.
 * @param length Nombre d'éléments, 0 accepté.
 * @return Une vue sur le même storage, ou NULL en cas d'échec.
 * @note Avec une longueur de 0, le résultat vide ne partage pas le storage.
 */
tensor_t *tensor_narrow(const tensor_t *tensor, uint8_t dim, int64_t start,
    int64_t length)
{
    int64_t size;
    int64_t first;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_narrow: tensor is not valid");
        return NULL;
    }
    if (dim >= tensor->ndim){
        set_error("tensor_narrow: dim %u, tensor has %u dims", dim,
            tensor->ndim);
        return NULL;
    }
    size = (int64_t)tensor->shape[dim];
    first = start < 0 ? start + size : start;
    if (first < 0 || first > size || length < 0 || length > size - first){
        set_error("tensor_narrow: start %" PRId64 " and length %" PRId64
            " out of range for size %" PRId64, start, length, size);
        return NULL;
    }
    return cut(tensor, dim, first, length, 1);
}

/**
 * @brief Ramène une borne de tranche dans [0, size], comme en Python.
 *
 * @param bound Borne ; négative, elle compte depuis la fin.
 * @param size Taille de la dimension.
 * @return La borne ramenée.
 */
static int64_t clamp_bound(int64_t bound, int64_t size)
{
    if (bound < 0)
        bound = bound < -size ? 0 : bound + size;
    return bound > size ? size : bound;
}

/**
 * @brief Extrait la tranche [start, stop) d'une dimension, avec un pas.
 *
 * @param tensor Tenseur source.
 * @param dim Dimension à découper.
 * @param start Premier indice ; négatif, il compte depuis la fin.
 * @param stop Indice de fin, exclu ; hors limites, il est ramené à la taille.
 * @param step Pas, au moins 1.
 * @return Une vue sur le même storage, ou NULL en cas d'échec.
 * @note Un pas négatif est refusé : les strides sont non signés.
 * @note Une tranche vide ne partage pas le storage.
 */
tensor_t *tensor_slice(const tensor_t *tensor, uint8_t dim, int64_t start,
    int64_t stop, int64_t step)
{
    int64_t size;
    int64_t length = 0;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_slice: tensor is not valid");
        return NULL;
    }
    if (dim >= tensor->ndim || step < 1){
        set_error("tensor_slice: invalid dim %u (tensor has %u) or step %"
            PRId64 " (must be positive)", dim, tensor->ndim, step);
        return NULL;
    }
    size = (int64_t)tensor->shape[dim];
    start = clamp_bound(start, size);
    stop = clamp_bound(stop, size);
    if (stop > start)
        length = (stop - start - 1) / step + 1;
    return cut(tensor, dim, start, length, step);
}
