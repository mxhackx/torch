/**
 * @file
 * @brief Contiguïté d'un tenseur.
 */
#include "main.h"

/**
 * @brief Indique si les éléments sont rangés d'un seul bloc, dans l'ordre.
 *
 * @param tensor Tenseur.
 * @return true si le tenseur est contigu ; false aussi si le tenseur est NULL.
 * @note Un tenseur vide ou scalaire est contigu.
 * @note Lit le champ calculé à la création : aucun parcours des strides.
 */
bool tensor_is_contiguous(const tensor_t *tensor)
{
    if (!tensor_usable("tensor_is_contiguous", tensor)){
        set_error("tensor_is_contiguous: tensor is not valid");
        return false;
    }
    return tensor->contiguous;
}
