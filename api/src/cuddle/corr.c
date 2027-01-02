/**
 * @file
 * @brief Matrice de corrélation de Pearson.
 */
#include "main.h"

/**
 * @brief Corrélation de Pearson de deux colonnes sur les lignes où les deux sont présentes.
 * @param a Première colonne numérique.
 * @param b Seconde colonne numérique.
 * @param n Nombre de lignes.
 * @return La corrélation, ou NaN (moins de 2 points ou variance nulle).
 */
static double pearson(const column_t *a, const column_t *b, size_t n)
{
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, x, y;
    size_t m = 0;

    for (size_t r = 0; r < n; r++){
        x = column_number(a, r);
        y = column_number(b, r);
        if (isnan(x) || isnan(y))
            continue;
        sa += x;
        sb += y;
        saa += x * x;
        sbb += y * y;
        sab += x * y;
        m++;
    }
    if (m < 2)
        return NAN;
    return (sab - sa * sb / (double)m)
           / sqrt((saa - sa * sa / (double)m) * (sbb - sb * sb / (double)m));
}

/**
 * @brief Matrice de corrélation des colonnes numériques.
 * @param df Le dataframe.
 * @return Un dataframe : une colonne "column" de texte puis une colonne flottante par colonne
 * numérique ; NULL en cas d'erreur (df_error). Une corrélation impossible est manquante.
 */
dataframe_t *df_corr(const dataframe_t *df)
{
    const column_t **num = df ? calloc(df->ncols + 1, sizeof(*num)) : NULL;
    size_t k = 0;
    dataframe_t *out = NULL;

    for (size_t c = 0; num && c < df->ncols; c++)
        if (df->cols[c].type != COL_STRING)
            num[k++] = &df->cols[c];
    if (!num || k == 0 || df->nrows == 0){
        set_error("df_corr: the dataframe needs numeric columns and at least one row");
        free(num);
        return NULL;
    }
    out = df_alloc(k + 1, k);
    if (out && !column_init(&out->cols[0], "column", COL_STRING, k))
        df_free(out), out = NULL;
    for (size_t j = 0; out && j < k; j++)
        if (!column_init(&out->cols[j + 1], num[j]->name, DT_FLOAT64, k)
            || !(out->cols[0].strings[j] = df_strdup(num[j]->name))){
            df_free(out);
            out = NULL;
        }
    for (size_t i = 0; out && i < k; i++)
        for (size_t j = 0; j < k; j++){
            double v = pearson(num[i], num[j], df->nrows);

            if (isnan(v))
                column_set_null(&out->cols[j + 1], i, k);
            else
                column_set_number(&out->cols[j + 1], i, v);
        }
    free(num);
    return out;
}
