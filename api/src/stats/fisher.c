/**
 * @file
 * @brief Transformation de Fisher d'un coefficient de corrélation, et son inverse.
 */
#include "main.h"

/**
 * @brief Transformée de Fisher ½ ln((1 + r) / (1 − r)) = atanh(r).
 *
 * @param r Coefficient de corrélation, entre -1 et 1.
 * @return z, ±inf pour r = ±1, ou NAN en cas d'erreur.
 */
double stats_fisher_z(double r)
{
    if (isnan(r) || fabs(r) > 1.0){
        set_error("stats_fisher_z: invalid r got %f must be between [-1, 1]", r);
        return NAN;
    }
    return atanh(r);
}

/**
 * @brief Inverse de la transformée de Fisher, tanh(z).
 *
 * @param z Valeur transformée.
 * @return r, entre -1 et 1 (NAN si z est NAN).
 */
double stats_fisher_z_inverse(double z)
{
    return tanh(z);
}
