/**
 * @file
 * @brief Comparaisons pour qsort : valeurs seules, ou valeurs avec leur position.
 */
#include "main.h"

/**
 * @brief Compare deux entiers 64 bits.
 *
 * @param a Adresse du premier entier.
 * @param b Adresse du second entier.
 * @return Négatif, nul ou positif selon l'ordre croissant.
 */
int stats_cmp_i64(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a;
    int64_t y = *(const int64_t *)b;

    return (x > y) - (x < y);
}

/**
 * @brief Compare deux flottants ; les NaN sont rangés à la fin.
 *
 * @param a Adresse du premier flottant.
 * @param b Adresse du second flottant.
 * @return Négatif, nul ou positif selon l'ordre croissant.
 * @note Deux NaN sont considérés comme égaux.
 */
int stats_cmp_f64(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;

    if (x != x || y != y)
        return (x != x) - (y != y);
    return (x > y) - (x < y);
}

/**
 * @brief Compare deux paires d'entiers : la valeur, puis la position.
 *
 * @param a Adresse de la première paire.
 * @param b Adresse de la seconde paire.
 * @return Négatif, nul ou positif ; deux valeurs égales gardent leur ordre d'origine.
 */
int stats_cmp_pair_i(const void *a, const void *b)
{
    const stats_pair_t *x = a;
    const stats_pair_t *y = b;
    int order = stats_cmp_i64(&x->key.i, &y->key.i);

    return order ? order : (x->index > y->index) - (x->index < y->index);
}

/**
 * @brief Compare deux paires de flottants : la valeur, puis la position.
 *
 * @param a Adresse de la première paire.
 * @param b Adresse de la seconde paire.
 * @return Négatif, nul ou positif ; les NaN sont à la fin et gardent leur ordre d'origine.
 */
int stats_cmp_pair_f(const void *a, const void *b)
{
    const stats_pair_t *x = a;
    const stats_pair_t *y = b;
    int order = stats_cmp_f64(&x->key.f, &y->key.f);

    return order ? order : (x->index > y->index) - (x->index < y->index);
}
