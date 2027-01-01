/**
 * @file
 * @brief Combinatoire : permutations avec répétition, combinaisons avec répétition, triangle de Pascal.
 */
#include "main.h"

/** @brief Taille maximale du triangle de Pascal (n + 1 lignes). */
#define PASCAL_MAX 4096

/**
 * @brief Permutations d'objets répétés : (somme c)! / produit (c!).
 * @param counts Nombre d'exemplaires de chaque objet (entiers positifs ou nuls).
 * @return Le coefficient multinomial, ou NaN (set_error).
 */
double proba_permutation_repeat(const tensor_t *counts)
{
    tensor_t *c;
    const double *v;
    size_t n = 0;
    double result = 1.0;
    int64_t total = 0;

    c = proba_load("proba_permutation_repeat", counts, &n);
    if (!c)
        return NAN;
    v = tensor_data(c);
    for (size_t i = 0; i < n; i++){
        if (v[i] < 0.0 || v[i] != floor(v[i]) || v[i] > 1e15){
            set_error("proba_permutation_repeat: counts must be non-negative integers, got %g at index %zu",
                      v[i], i);
            result = NAN;
            break;
        }
        total += (int64_t)v[i];
        result *= proba_combination(total, (int64_t)v[i]);
    }
    tensor_release(c);
    return result;
}

/**
 * @brief Combinaisons avec répétition : C(n + k - 1, k).
 * @param n Nombre de types d'objets.
 * @param k Taille du tirage.
 * @return Le nombre de combinaisons, ou NaN (set_error).
 */
double proba_combination_repeat(int64_t n, int64_t k)
{
    if (n < 0 || k < 0){
        set_error("proba_combination_repeat: n and k must not be negative, got n=%" PRId64 " and k=%" PRId64, n, k);
        return NAN;
    }
    if (n == 0)
        return k == 0 ? 1.0 : 0.0;
    return proba_combination(n + k - 1, k);
}

/**
 * @brief Remplit le triangle de Pascal dans un tableau carré.
 * @param d Les données, (n + 1) x (n + 1), initialisées à zéro.
 * @param n Indice de la dernière ligne.
 */
static void fill_pascal(double *d, size_t n)
{
    size_t w = n + 1;

    for (size_t i = 0; i <= n; i++){
        d[i * w] = 1.0;
        for (size_t j = 1; j <= i; j++)
            d[i * w + j] = d[(i - 1) * w + j - 1] + (j < i ? d[(i - 1) * w + j] : 0.0);
    }
}

/**
 * @brief Construit le triangle de Pascal jusqu'à la ligne n.
 * @param n Indice de la dernière ligne, au plus 4096.
 * @return Un tenseur float64 (n + 1, n + 1), zéros au-dessus de la diagonale, ou NULL (set_error).
 */
tensor_t *proba_pascal_triangle(uint64_t n)
{
    tensor_t *t;
    uint64_t shape[2];

    if (n > PASCAL_MAX){
        set_error("proba_pascal_triangle: n must be at most %d, got %" PRIu64, PASCAL_MAX, n);
        return NULL;
    }
    shape[0] = shape[1] = n + 1;
    t = tensor_zeros(2, shape, DT_FLOAT64);
    if (t)
        fill_pascal(tensor_data(t), (size_t)n);
    return t;
}
