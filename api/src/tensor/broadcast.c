/**
 * @file
 * @brief Diffusion (broadcast) : shape commune et vues étendues.
 */
#include "main.h"

/**
 * @brief Calcule la shape commune de deux shapes.
 *
 * @param ndim_a Nombre de dimensions de la première.
 * @param shape_a Première shape.
 * @param ndim_b Nombre de dimensions de la seconde.
 * @param shape_b Seconde shape.
 * @param out_ndim Reçoit le nombre de dimensions du résultat.
 * @param out_shape Reçoit la shape, tableau d'au moins MAX_NDIM.
 * @return false si les shapes sont incompatibles ou les arguments invalides.
 * @note Les dimensions sont alignées à droite ; une taille 1 s'étend.
 */
bool tensor_broadcast_shape(uint8_t ndim_a, const uint64_t *shape_a,
    uint8_t ndim_b, const uint64_t *shape_b, uint8_t *out_ndim, uint64_t *out_shape)
{
    uint8_t ndim = ndim_a > ndim_b ? ndim_a : ndim_b;

    if (ndim > MAX_NDIM || !out_ndim || !out_shape
        || (ndim_a && !shape_a) || (ndim_b && !shape_b)){
        set_error("tensor_broadcast_shape: invalid ndim or NULL argument");
        return false;
    }
    for (int i = 0; i < ndim; i++){
        int64_t x = i < ndim_a ? shape_a[ndim_a - 1 - i] : 1;
        int64_t y = i < ndim_b ? shape_b[ndim_b - 1 - i] : 1;

        if (x < 0 || y < 0 || (x != y && x != 1 && y != 1)){
            set_error("tensor_broadcast_shape: sizes %" PRId64 " and %" PRId64
                " are incompatible", x, y);
            return false;
        }
        out_shape[ndim - 1 - i] = x == 1 ? y : x;
    }
    *out_ndim = ndim;
    return true;
}

/**
 * @brief Crée la vue étendue, avec un stride nul sur les dimensions répétées.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param tensor Tenseur source.
 * @param ndim Nombre de dimensions voulu.
 * @param wanted Shape voulue ; -1 garde la taille d'une dimension existante.
 * @return La vue, ou NULL en cas d'échec.
 */
static tensor_t *expand_as(const char *caller, const tensor_t *tensor,
    uint8_t ndim, const uint64_t *wanted)
{
    uint64_t shape[MAX_NDIM] = {0};
    uint64_t strides[MAX_NDIM] = {0};
    bool empty = false;

    if (!tensor_is_valid(NULL, tensor) || ndim > MAX_NDIM || (ndim && !wanted)
        || ndim < tensor->ndim){
        set_error("%s: invalid tensor, ndim or shape", caller);
        return NULL;
    }
    for (int i = ndim - 1; i >= 0; i--){
        int from = i - (ndim - tensor->ndim);
        int64_t size = wanted[i];

        if (size == -1 && from >= 0)
            size = tensor->shape[from];
        if (size < 0 || (from >= 0 && tensor->shape[from] != 1
            && tensor->shape[from] != (uint64_t)size)){
            set_error("%s: cannot expand dim %d to %" PRId64, caller, i, wanted[i]);
            return NULL;
        }
        shape[i] = size;
        if (from >= 0 && tensor->shape[from] == (uint64_t)size)
            strides[i] = tensor->strides[from];
        empty = empty || size == 0;
    }
    if (empty)
        return tensor_new(ndim, shape, ndim, tensor->dtype);
    return tensor_view(tensor, ndim, shape, ndim, strides, 0);
}

/**
 * @brief Étend des dimensions de taille 1 sans copier.
 *
 * @param tensor Tenseur source.
 * @param ndim Nombre de dimensions voulu, au moins celui de la source.
 * @param shape Shape voulue ; -1 garde une dimension existante.
 * @return Une vue (stride 0 sur les répétitions), ou NULL en cas d'échec.
 * @note Écrire dans une dimension étendue modifie toutes ses répétitions.
 */
tensor_t *tensor_expand(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape)
{
    return expand_as("tensor_expand", tensor, ndim, shape);
}

/**
 * @brief Adapte un tenseur à une shape cible selon les règles de diffusion.
 *
 * @param tensor Tenseur source.
 * @param ndim Nombre de dimensions voulu.
 * @param shape Shape cible.
 * @return Une vue, ou NULL en cas d'échec.
 */
tensor_t *tensor_broadcast_to(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape)
{
    return expand_as("tensor_broadcast_to", tensor, ndim, shape);
}

/**
 * @brief Donne deux vues de même shape à partir de deux tenseurs compatibles.
 *
 * @param a Premier tenseur.
 * @param b Second tenseur.
 * @param out_a Reçoit la vue de a (NULL en cas d'échec).
 * @param out_b Reçoit la vue de b (NULL en cas d'échec).
 * @return true en cas de succès. Les deux vues sont alors à libérer.
 */
bool tensor_broadcast(const tensor_t *a, const tensor_t *b,
    tensor_t **out_a, tensor_t **out_b)
{
    uint64_t shape_a[MAX_NDIM];
    uint64_t shape_b[MAX_NDIM];
    uint64_t shape[MAX_NDIM];
    uint8_t ndim = 0;

    if (!out_a || !out_b){
        set_error("tensor_broadcast: output pointer is NULL");
        return false;
    }
    if (!tensor_is_valid("tensor_broadcast", a) || !tensor_is_valid("tensor_broadcast", b))
        return false;
    *out_a = NULL;
    *out_b = NULL;
    for (int i = 0; i < MAX_NDIM; i++){
        shape_a[i] = (int64_t)a->shape[i];
        shape_b[i] = (int64_t)b->shape[i];
    }
    if (!tensor_broadcast_shape(a->ndim, shape_a, b->ndim, shape_b, &ndim, shape))
        return false;
    *out_a = expand_as("tensor_broadcast", a, ndim, shape);
    *out_b = expand_as("tensor_broadcast", b, ndim, shape);
    if (*out_a && *out_b)
        return true;
    tensor_release(*out_a);
    tensor_release(*out_b);
    *out_a = NULL;
    *out_b = NULL;
    return false;
}
