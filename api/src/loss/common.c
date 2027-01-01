/**
 * @file
 * @brief Vérifications et construction des résultats communes aux pertes.
 */
#include "main.h"
#include <string.h>

/**
 * @brief Vérifie que deux tenseurs sont utilisables, de même forme et non vides.
 * @param caller Nom de la fonction appelante, pour l'erreur.
 * @param pred Premier tenseur.
 * @param target Second tenseur.
 * @return true si tout est valide, false sinon (set_error).
 */
bool loss_check_pair(const char *caller, const tensor_t *pred, const tensor_t *target)
{
    if (!tensor_usable(caller, pred) || !tensor_usable(caller, target))
        return false;
    if (tensor_ndim(pred) != tensor_ndim(target)
        || memcmp(tensor_shape(pred), tensor_shape(target),
                  tensor_ndim(pred) * sizeof(uint64_t)) != 0){
        set_error("%s: pred and target must have the same shape", caller);
        return false;
    }
    if (tensor_numel(pred) == 0){
        set_error("%s: pred and target must not be empty", caller);
        return false;
    }
    return true;
}

/**
 * @brief Vérifie un mode de réduction.
 * @param caller Nom de la fonction appelante, pour l'erreur.
 * @param reduction Mode demandé.
 * @return true s'il est connu, false sinon (set_error).
 */
bool loss_check_reduction(const char *caller, reduction_t reduction)
{
    if ((int)reduction >= 0 && reduction < REDUCTION_COUNT)
        return true;
    set_error("%s: reduction %d is invalid", caller, (int)reduction);
    return false;
}

/**
 * @brief Somme ou moyenne de n valeurs.
 * @param values Les valeurs.
 * @param n Leur nombre, non nul.
 * @param reduction REDUCTION_MEAN pour la moyenne, tout autre mode pour la somme.
 * @return Le résultat.
 */
double loss_fold(const double *values, size_t n, reduction_t reduction)
{
    double sum = 0.0;

    for (size_t i = 0; i < n; i++)
        sum += values[i];
    return reduction == REDUCTION_MEAN && n > 0 ? sum / (double)n : sum;
}

/**
 * @brief Facteur que le gradient d'une perte réduite applique à chaque terme.
 * @param reduction Mode de réduction.
 * @param n Nombre de termes réduits.
 * @return 1/n pour REDUCTION_MEAN, 1 sinon.
 */
double loss_scale(reduction_t reduction, size_t n)
{
    return reduction == REDUCTION_MEAN && n > 0 ? 1.0 / (double)n : 1.0;
}

/**
 * @brief Crée le tenseur résultat d'une perte à partir de valeurs en double.
 * @param like Dtype de l'entrée : float32 le reste, tout autre dtype donne float64.
 * @param ndim Nombre de dimensions du résultat (0 pour un scalaire).
 * @param shape Forme du résultat, ignorée si ndim vaut 0.
 * @param values Les valeurs, dans l'ordre ligne.
 * @return Le tenseur, ou NULL (set_error).
 */
tensor_t *loss_make(dtype_t like, uint8_t ndim, const uint64_t *shape, const double *values)
{
    dtype_t dtype = like == DT_FLOAT32 ? DT_FLOAT32 : DT_FLOAT64;
    tensor_t *out = tensor_new(ndim, shape, dtype);
    char *data;
    size_t size;

    if (!out)
        return NULL;
    data = tensor_data(out);
    size = tensor_itemsize(out);
    for (size_t i = 0; i < tensor_numel(out); i++)
        tensor_store_value(data + i * size, dtype, 0, values[i]);
    return out;
}
