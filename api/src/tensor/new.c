/**
 * @file
 * @brief Création d'un tenseur.
 */
#include "main.h"

/**
 * @brief Libère un pointeur et retourne NULL.
 *
 * @param data Mémoire à libérer, NULL accepté.
 * @return NULL.
 */
void *free_and_return_null(void *data)
{
    free(data);
    return NULL;
}

/**
 * @brief Vérifie les arguments de tensor_new.
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param shape_len Longueur de shape.
 * @param dtype Type des éléments.
 * @return 0 si les arguments sont valides, -1 sinon.
 */
static int check_args(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype)
{
    if (ndim > MAX_NDIM || ndim != shape_len || (ndim > 0 && !shape)){
        set_error("tensor_new: invalid ndim or shape (ndim %u, "
            "shape_len %zu, max %d)", ndim, shape_len, MAX_NDIM);
        return (-1);
    }
    if ((unsigned int)dtype >= DT_COUNT){
        set_error("tensor_new: invalid dtype %d", (int)dtype);
        return (-1);
    }
    return (0);
}

/**
 * @brief Remplit shape et strides, et calcule la taille en octets.
 *
 * @param tensor Tenseur à remplir.
 * @param shape Taille de chaque dimension.
 * @param ndim Nombre de dimensions.
 * @param nbytes En entrée la taille d'un élément, en sortie la taille totale.
 * @return 0 en cas de succès, -1 en cas de débordement.
 * @note Strides en éléments, ordre ligne.
 */
static int fill_layout(tensor_t *tensor, const uint64_t *shape, uint8_t ndim,
    size_t *nbytes)
{
    uint64_t numel = 1;
    uint64_t dim = 0;
    bool empty = false;

    for (int i = ndim - 1; i >= 0; i--){
        dim = shape[i] == 0 ? 1 : shape[i];
        empty = empty || shape[i] == 0;
        tensor->shape[i] = shape[i];
        if (numel > UINT64_MAX / dim)
            return (-1);
        tensor->strides[i] = (int64_t)numel;
        numel *= dim;
    }
    if (numel > SIZE_MAX / *nbytes)
        return (-1);
    *nbytes = empty ? 0 : *nbytes * numel;
    return (0);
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

    if (check_args(ndim, shape, shape_len, dtype) == -1)
        return NULL;
    nbytes = dtype_size(dtype);
    tensor = calloc(1, sizeof(*tensor));
    if (!tensor){
        set_error("tensor_new: tensor allocation failed");
        return NULL;
    }
    if (fill_layout(tensor, shape, ndim, &nbytes) == -1){
        set_error("tensor_new: shape too large, size overflows");
        return free_and_return_null(tensor);
    }
    tensor->ndim = ndim;
    tensor->dtype = dtype;
    tensor->storage = storage_new(nbytes);
    if (!tensor->storage){
        set_error("tensor_new: cannot allocate %zu bytes", nbytes);
        return free_and_return_null(tensor);
    } 
    return tensor;
}
