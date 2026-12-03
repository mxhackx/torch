/**
 * @file
 * @brief Création d'un tenseur.
 */
#include "main.h"

/**
 * @brief Remplit shape et strides, et calcule la taille en octets.
 *
 * @param tensor Tenseur à remplir.
 * @param shape Taille de chaque dimension.
 * @param ndim Nombre de dimensions.
 * @param nbytes En entrée la taille d'un élément, en sortie la taille totale.
 * @return true en cas de succès, false en cas de débordement.
 * @note Strides en éléments, ordre ligne.
 */
static bool compute_layout(tensor_t *tensor, const uint64_t *shape,
    uint8_t ndim, size_t *nbytes)
{
    uint64_t numel = 1;
    uint64_t dim = 0;
    bool empty = false;

    for (int i = ndim - 1; i >= 0; i--){
        dim = shape[i] == 0 ? 1 : shape[i];
        empty = empty || shape[i] == 0;
        tensor->shape[i] = shape[i];
        tensor->strides[i] = (uint64_t)numel;
        if (__builtin_mul_overflow(numel, dim, &numel))
            return false;
    }
    if (numel > SIZE_MAX / *nbytes)
        return false;
    *nbytes = empty ? 0 : *nbytes * numel;
    return true;
}

/**
 * @brief Crée un tenseur contigu en ordre ligne.
 *
 * @param ndim Nombre de dimensions, de 0 à MAX_NDIM.
 * @param shape Taille de chaque dimension, dans l'ordre (z, y, x) : la plus
 * externe d'abord, x en dernier. NULL accepté si ndim vaut 0.
 * @param shape_len Longueur de shape, égale à ndim.
 * @param dtype Type des éléments.
 * @return Le tenseur, ou NULL en cas d'échec.
 * @note Les données ne sont pas initialisées. Libérer avec tensor_release.
 * @note Les éléments voisins en x sont contigus en mémoire (stride de 1).
 */
tensor_t *tensor_new(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype)
{
    tensor_t *tensor = NULL;
    size_t nbytes;

    if (!check_shape_args("tensor_new", ndim, shape, shape_len, dtype))
        return NULL;
    nbytes = dtype_size(dtype);
    tensor = calloc(1, sizeof(*tensor));
    if (!tensor){
        set_error("tensor_new: tensor allocation failed");
        return NULL;
    }
    if (!compute_layout(tensor, shape, ndim, &nbytes)){
        set_error("tensor_new: shape too large, size overflows");
        return free_and_return_null(tensor);
    }
    tensor->ndim = ndim;
    tensor->dtype = dtype;
    tensor->offset = 0;
    tensor->storage = storage_new(nbytes);
    if (!tensor->storage){
        set_error("tensor_new: cannot allocate %zu bytes", nbytes);
        return free_and_return_null(tensor);
    }
    return tensor;
}
