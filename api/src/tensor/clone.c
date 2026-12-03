/**
 * @file
 * @brief Copie indépendante d'un tenseur (tensor_clone) et copie des éléments
 * dans un tenseur existant (tensor_copy).
 */
#include "main.h"

/**
 * @brief Crée une copie indépendante, avec la même forme et la même disposition.
 *
 * @param tensor Tenseur à copier, contigu ou non (vue comprise).
 * @return La copie, ou NULL en cas d'échec.
 * @note La copie garde le ndim, le dtype, la shape, les strides et l'offset de
 * la source. Son storage est une copie de celui de la source : modifier l'un
 * ne modifie pas l'autre.
 * @note Une vue clonée emporte tout le storage de sa source, pas seulement ses
 * propres éléments.
 */
tensor_t *tensor_clone(const tensor_t *tensor)
{
    tensor_t *clone;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_clone: tensor is not valid");
        return NULL;
    }
    clone = calloc(1, sizeof(*clone));
    if (!clone){
        set_error("tensor_clone: tensor allocation failed");
        return NULL;
    }
    *clone = *tensor;
    clone->storage = storage_clone(tensor->storage);
    if (!clone->storage){
        set_error("tensor_clone: cannot clone the storage of %zu bytes", storage_nbytes(tensor->storage));
        return free_and_return_null(clone);
    }
    return clone;
}

/**
 * @brief Donne la plage d'octets du storage touchée par un tenseur.
 *
 * @param tensor Tenseur valide et non vide.
 * @param first Premier octet touché.
 * @param last Dernier octet touché, inclus.
 */
static void byte_range(const tensor_t *tensor, size_t *first, size_t *last)
{
    size_t itemsize = dtype_size(tensor->dtype);
    size_t extent = 0;

    for (uint8_t i = 0; i < tensor->ndim; i++)
        extent += (tensor->shape[i] - 1) * tensor->strides[i];
    *first = tensor->offset * itemsize;
    *last = (tensor->offset + extent + 1) * itemsize - 1;
}

/**
 * @brief Vérifie que deux tenseurs peuvent échanger leurs éléments.
 *
 * @param dst Tenseur destination.
 * @param src Tenseur source.
 * @return true si dtype et shape sont identiques et si les plages d'octets ne
 * se chevauchent pas, false sinon.
 */
static bool check_copy_args(const tensor_t *dst, const tensor_t *src)
{
    size_t dst_first;
    size_t dst_last;
    size_t src_first;
    size_t src_last;

    if (dst->dtype != src->dtype){
        set_error("tensor_copy: dtype mismatch (%s into %s)",
            dtype_name(src->dtype), dtype_name(dst->dtype));
        return false;
    }
    if (dst->ndim != src->ndim ||
        memcmp(dst->shape, src->shape, dst->ndim * sizeof(*dst->shape))){
        set_error("tensor_copy: shape mismatch (ndim %u into ndim %u or "
            "different sizes)", src->ndim, dst->ndim);
        return false;
    }
    if (dst->storage != src->storage || tensor_numel(dst) == 0)
        return true;
    byte_range(dst, &dst_first, &dst_last);
    byte_range(src, &src_first, &src_last);
    if (dst_first <= src_last && src_first <= dst_last){
        set_error("tensor_copy: source and destination overlap in the same "
            "storage");
        return false;
    }
    return true;
}

/**
 * @brief Copie les éléments de src dans dst, dans l'ordre logique (z, y, x).
 *
 * @param dst Tenseur destination, modifié.
 * @param src Tenseur source.
 * @return true en cas de succès, false sinon.
 * @note dst et src doivent avoir le même dtype et la même shape. Leurs strides
 * et leurs offsets peuvent différer : contigu vers non contigu, et inversement.
 * @note Copier un tenseur sur lui-même ne fait rien. Deux tenseurs du même
 * storage dont les plages d'octets se chevauchent sont refusés, même si leurs
 * éléments sont entrelacés (deux moitiés de colonnes, par exemple).
 */
bool tensor_copy(tensor_t *dst, const tensor_t *src)
{
    uint64_t indices[MAX_NDIM] = {0};
    size_t itemsize;
    char *dst_data;
    const char *src_data;

    if (!tensor_is_valid(dst) || !tensor_is_valid(src)){
        set_error("tensor_copy: dst or src is not valid");
        return false;
    }
    if (dst == src)
        return true;
    if (!check_copy_args(dst, src))
        return false;
    if (tensor_numel(dst) == 0)
        return true;
    itemsize = dtype_size(dst->dtype);
    dst_data = storage_data(dst->storage);
    src_data = storage_const_data(src->storage);
    for (uint64_t n = tensor_numel(dst); n > 0; n--){
        memmove(dst_data + tensor_byte_offset(dst, indices),
            src_data + tensor_byte_offset(src, indices), itemsize);
        for (int i = dst->ndim - 1;
            i >= 0 && ++indices[i] == dst->shape[i]; i--)
            indices[i] = 0;
    }
    return true;
}
