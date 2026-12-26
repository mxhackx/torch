/**
 * @file
 * @brief Validation commune du tenseur et de l'axe des fonctions stats.
 */
#include "main.h"

/**
 * @brief Vérifie que le tenseur est utilisable et que l'axe est valide, puis normalise l'axe.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur à contrôler.
 * @param axis Axe, négatif depuis la fin ; reçoit l'axe positif.
 * @return true si tout est valide, false sinon (un message est écrit).
 * @note L'axe doit être dans [-ndim, ndim[.
 */
bool stats_check_axis(const char *caller, const tensor_t *tensor, int *axis)
{
    if (!tensor_usable(caller, tensor))
        return false;
    if (*axis < -tensor->ndim || *axis >= tensor->ndim){
        set_error("%s: invalid axis got %d must be between [%d, %d[", caller, *axis, -tensor->ndim, tensor->ndim);
        return false;
    }
    if (*axis < 0)
        *axis += tensor->ndim;
    return true;
}
