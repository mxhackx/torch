/**
 * @file
 * @brief Relation d'un tenseur avec son storage : position, vue, partage.
 */
#include "main.h"

/**
 * @brief Retourne la position du tenseur dans son storage.
 *
 * @param tensor Tenseur.
 * @return L'offset en éléments, ou -1 si le tenseur est invalide.
 */
int64_t tensor_storage_offset(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_storage_offset: tensor is not valid");
        return -1;
    }
    return (int64_t)tensor->offset;
}

/**
 * @brief Indique si le tenseur voit son storage autrement qu'en entier et dans l'ordre.
 *
 * @param tensor Tenseur.
 * @return true si l'offset n'est pas nul, si le tenseur n'est pas contigu ou
 * s'il ne couvre pas tout le storage ; false aussi si le tenseur est invalide.
 * @note Une vue qui couvre tout le storage dans l'ordre (autre shape) n'est pas
 * reconnue : tensor_t ne garde pas l'origine d'un tenseur.
 */
bool tensor_is_view(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_is_view: tensor is not valid");
        return false;
    }
    if (tensor->offset != 0 || !tensor_is_contiguous(tensor))
        return true;
    return tensor_numel(tensor) * dtype_size(tensor->dtype)
        != storage_nbytes(tensor->storage);
}

/**
 * @brief Indique si deux tenseurs partagent le même storage.
 *
 * @param a Premier tenseur.
 * @param b Second tenseur.
 * @return true si le storage est le même ; false aussi si un tenseur est invalide.
 */
bool tensor_same_storage(const tensor_t *a, const tensor_t *b)
{
    if (!tensor_is_valid(a) || !tensor_is_valid(b)){
        set_error("tensor_same_storage: a or b is not valid");
        return false;
    }
    return a->storage == b->storage;
}

/**
 * @brief Indique si deux tenseurs peuvent toucher les mêmes octets.
 *
 * @param a Premier tenseur.
 * @param b Second tenseur.
 * @return true si leurs plages d'octets se chevauchent dans le même storage ;
 * false aussi si un tenseur est invalide.
 * @note Le test est prudent : deux colonnes entrelacées sont déclarées en
 * conflit. Un tenseur vide ne touche rien.
 */
bool tensor_aliases(const tensor_t *a, const tensor_t *b)
{
    size_t a_first;
    size_t a_last;
    size_t b_first;
    size_t b_last;

    if (!tensor_is_valid(a) || !tensor_is_valid(b)){
        set_error("tensor_aliases: a or b is not valid");
        return false;
    }
    if (a->storage != b->storage || !tensor_numel(a) || !tensor_numel(b))
        return false;
    tensor_byte_range(a, &a_first, &a_last);
    tensor_byte_range(b, &b_first, &b_last);
    return a_first <= b_last && b_first <= a_last;
}
