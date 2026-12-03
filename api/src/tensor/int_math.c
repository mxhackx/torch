/**
 * @file
 * @brief Calculs entiers sans comportement indéfini, pour les opérations binaires.
 */
#include "main.h"

/**
 * @brief Divise deux entiers.
 *
 * @param x Dividende.
 * @param y Diviseur.
 * @return x / y tronqué vers 0 ; 0 si y vaut 0.
 * @note INT64_MIN / -1 revient à INT64_MIN. Le cas y == 0 est refusé avant
 * l'appel par tensor_elementwise.
 */
int64_t op_int_div(int64_t x, int64_t y)
{
    if (y == 0)
        return 0;
    if (y == -1)
        return (int64_t)(0 - (uint64_t)x);
    return x / y;
}

/**
 * @brief Calcule le reste de la division de deux entiers.
 *
 * @param x Dividende.
 * @param y Diviseur.
 * @return Le reste, de même signe que x ; 0 si y vaut 0 ou -1.
 */
int64_t op_int_mod(int64_t x, int64_t y)
{
    if (y == 0 || y == -1)
        return 0;
    return x % y;
}

/**
 * @brief Élève un entier à une puissance entière.
 *
 * @param base Base.
 * @param exponent Exposant.
 * @return base ^ exponent, qui revient à zéro en cas de débordement.
 * @note Un exposant négatif donne 0, sauf pour une base de 1 ou de -1.
 */
int64_t op_int_pow(int64_t base, int64_t exponent)
{
    uint64_t result = 1;
    uint64_t factor = (uint64_t)base;

    if (exponent < 0){
        if (base == 1 || base == -1)
            return exponent % 2 == 0 ? 1 : base;
        return 0;
    }
    for (uint64_t e = (uint64_t)exponent; e > 0; e >>= 1){
        if (e & 1)
            result *= factor;
        factor *= factor;
    }
    return (int64_t)result;
}
