/**
 * @file
 * @brief Vérification des arguments de forme et de type.
 */
#include "main.h"

/**
 * @brief Vérifie ndim, shape et dtype, pour tensor_new et tensor_view.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param dtype Type des éléments.
 * @return true si les arguments sont valides, false sinon.
 */
bool check_shape_args(const char *caller, uint8_t ndim, const uint64_t *shape, dtype_t dtype)
{
    if (ndim > MAX_NDIM || (ndim > 0 && !shape)){
        set_error("%s: invalid ndim or shape (ndim %u, "
            "shape %s, max %d)", caller, ndim, shape ? "set" : "NULL",
            MAX_NDIM);
        return false;
    }
    if ((unsigned int)dtype >= DT_COUNT){
        set_error("%s: invalid dtype %d", caller, (int)dtype);
        return false;
    }
    return true;
}
