/**
 * @file
 * @brief Vérifications et construction des résultats communes aux activations.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Vérifie qu'un tenseur est utilisable et non vide.
 * @param caller Nom de la fonction appelante, pour l'erreur.
 * @param x Le tenseur.
 * @return true s'il convient, false sinon (set_error).
 */
bool activation_check_input(const char *caller, const tensor_t *x)
{
    if (!tensor_usable(caller, x))
        return false;
    if (tensor_numel(x) == 0){
        set_error("%s: x must not be empty", caller);
        return false;
    }
    return true;
}

/**
 * @brief Crée le tenseur résultat d'une activation à partir de valeurs en double.
 * @param like Dtype de l'entrée : float32 le reste, tout autre dtype donne float64.
 * @param ndim Nombre de dimensions du résultat.
 * @param shape Forme du résultat.
 * @param values Les valeurs, dans l'ordre ligne.
 * @return Le tenseur, ou NULL (set_error).
 */
tensor_t *activation_make(dtype_t like, uint8_t ndim, const uint64_t *shape, const double *values)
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

/**
 * @brief Somme des exp(v - max) d'une ligne, pour une exponentielle stable.
 * @param row Les n valeurs.
 * @param n Taille de la ligne, non nulle.
 * @param max Reçoit le maximum de la ligne.
 * @return La somme, au moins 1.
 */
double activation_sum_exp(const double *row, size_t n, double *max)
{
    double sum = 0.0;

    *max = row[0];
    for (size_t i = 1; i < n; i++)
        if (row[i] > *max)
            *max = row[i];
    for (size_t i = 0; i < n; i++)
        sum += exp(row[i] - *max);
    return sum;
}
