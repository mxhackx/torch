/**
 * @file
 * @brief Agrégation d'une série de lignes d'une colonne numérique.
 */
#include "main.h"

/**
 * @brief Agrège les valeurs non manquantes de la colonne aux lignes idx[from..to - 1].
 * @param c La colonne numérique ou booléenne.
 * @param idx Indices de lignes.
 * @param from Début (inclus).
 * @param to Fin (exclue).
 * @param agg L'agrégation.
 * @param present Reçoit false si le résultat est manquant (aucune valeur, sauf somme et effectif).
 * @return Le résultat.
 */
double agg_run(const column_t *c, const size_t *idx, size_t from, size_t to, agg_kind_t agg,
               bool *present)
{
    double sum = 0.0;
    double lo = INFINITY;
    double hi = -INFINITY;
    double v;
    size_t count = 0;

    for (size_t i = from; i < to; i++){
        if (column_is_null(c, idx[i]))
            continue;
        v = column_number(c, idx[i]);
        sum += v;
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
        count++;
    }
    *present = count > 0 || agg == AGG_COUNT || agg == AGG_SUM;
    if (agg == AGG_COUNT)
        return (double)count;
    if (agg == AGG_SUM)
        return sum;
    if (agg == AGG_MIN)
        return lo;
    return agg == AGG_MAX ? hi : (count ? sum / (double)count : NAN);
}
