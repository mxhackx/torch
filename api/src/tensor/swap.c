/**
 * @file
 * @brief Échange des contenus de deux tenseurs.
 */
#include "main.h"

/**
 * @brief Échange les contenus (storage, shape, strides, offset, dtype).
 *
 * @param a Premier tenseur.
 * @param b Second tenseur.
 * @note Si un tenseur est invalide, rien ne change et un message est écrit.
 * Aucune donnée n'est copiée.
 */
void tensor_swap(tensor_t *a, tensor_t *b)
{
    tensor_t tmp;

    if (!tensor_is_valid(a) || !tensor_is_valid(b)){
        set_error("tensor_swap: a or b is not valid");
        return;
    }
    tmp = *a;
    *a = *b;
    *b = tmp;
}
