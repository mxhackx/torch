/**
 * @file
 * @brief Création d'une vue sur un tenseur.
 */
#include "main.h"

/**
 * @brief Remplit shape et strides de la vue, et calcule son étendue.
 *
 * @param view Vue à remplir.
 * @param shape Taille de chaque dimension.
 * @param strides Pas de chaque dimension, en éléments.
 * @param ndim Nombre de dimensions.
 * @param nelems Étendue de la vue en éléments (0 si elle est vide).
 * @return true en cas de succès, false en cas de débordement.
 */
static bool compute_view_extent(tensor_t *view, const uint64_t *shape,
    const uint64_t *strides, uint8_t ndim, size_t *nelems)
{
    uint64_t dim = 0;
    uint64_t numel = 1;
    uint64_t expected = 1;
    bool empty = false;
    bool contiguous = true;

    *nelems = 0;
    view->numel = 0;
    view->contiguous = true;
    for (int i = ndim - 1; i >= 0; i--){
        if (__builtin_mul_overflow(shape[i] == 0 ? 0 : shape[i] - 1,
            strides[i], &dim)){
            set_error("compute_view_extent: overflow between shape[%d] and strides[%d]",
                i, i);
            return false;
        }
        empty = empty || shape[i] == 0;
        view->shape[i] = shape[i];
        view->strides[i] = strides[i];
        if (__builtin_mul_overflow(numel, shape[i] == 0 ? 1 : shape[i], &numel)){
            set_error("compute_view_extent: numel overflows at shape[%d]", i);
            return false;
        }
        if (__builtin_add_overflow(*nelems, dim, nelems)){
            set_error("compute_view_extent: extent overflows");
            return false;
        }
    }
    if (empty){
        *nelems = 0;
        return true;
    }
    for (int i = ndim - 1; i >= 0; i--){
        contiguous = contiguous && strides[i] == expected;
        expected *= shape[i];
    }
    view->numel = numel;
    view->contiguous = contiguous;
    return !__builtin_add_overflow(*nelems, 1, nelems);
}

/**
 * @brief Crée une vue qui partage le storage du tenseur.
 *
 * @param tensor Tenseur source.
 * @param ndim Nombre de dimensions de la vue, de 0 à MAX_NDIM.
 * @param shape Taille de chaque dimension, ordre (z, y, x).
 * @param strides Pas de chaque dimension, en éléments (NULL si ndim vaut 0).
 * @param offset Premier élément de la vue, en éléments, compté depuis le premier
 * élément de tensor (0 pour commencer au même endroit).
 * @return La vue, ou NULL en cas d'échec.
 * @note Le storage est partagé, pas copié : libérer la vue avec tensor_release.
 * @note La vue doit tenir dans le storage, à partir de tensor->offset + offset.
 */
tensor_t *tensor_view(const tensor_t *tensor, uint8_t ndim,
    const uint64_t *shape, const uint64_t *strides,
    size_t offset)
{
    tensor_t *view;
    size_t itemsize;
    size_t nbytes;
    size_t offset_bytes;
    size_t first;

    if (!tensor_usable("tensor_view", tensor) || !check_shape_args("tensor_view", ndim, shape, tensor->dtype))
        return NULL;
    if (ndim > 0 && !strides){
        set_error("tensor_view: strides is NULL for %u dimensions", ndim);
        return NULL;
    }
    view = calloc(1, sizeof(*view));
    if (!view){
        set_error("tensor_view: tensor allocation failed");
        return NULL;
    }
    itemsize = dtype_size(tensor->dtype);
    if (__builtin_add_overflow(offset, tensor->offset, &first)
        || !compute_view_extent(view, shape, strides, ndim, &nbytes)
        || __builtin_mul_overflow(first, itemsize, &offset_bytes)
        || __builtin_mul_overflow(nbytes, itemsize, &nbytes)
        || __builtin_add_overflow(nbytes, offset_bytes, &nbytes)){
        set_error("tensor_view: view size or offset overflows");
        return free_and_return_null(view);
    }
    if (nbytes > storage_nbytes(tensor->storage)){
        set_error("tensor_view: view needs %zu bytes, storage holds %zu",
            nbytes, storage_nbytes(tensor->storage));
        return free_and_return_null(view);
    }
    view->ndim = ndim;
    view->dtype = tensor->dtype;
    view->offset = first;
    view->storage = tensor->storage;
    storage_retain(tensor->storage);
    return view;
}
