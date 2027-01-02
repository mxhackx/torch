/**
 * @file
 * @brief Statistiques descriptives : describe et matrice de corrélation.
 */
#include "main.h"

/** @brief Noms des lignes de df_describe. */
static const char *const STATS[8] = {"count", "mean", "std", "min", "25%", "50%", "75%", "max"};

/**
 * @brief Compare deux doubles, pour qsort.
 * @param a Premier.
 * @param b Second.
 * @return Négatif, nul ou positif.
 */
static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;

    return (x > y) - (x < y);
}

/**
 * @brief Quantile par interpolation linéaire (méthode par défaut de pandas).
 * @param sorted Valeurs triées.
 * @param n Leur nombre (au moins 1).
 * @param q Le quantile, dans [0, 1].
 * @return La valeur.
 */
static double quantile(const double *sorted, size_t n, double q)
{
    double pos = q * (double)(n - 1);
    size_t lo = (size_t)pos;

    if (lo + 1 >= n)
        return sorted[n - 1];
    return sorted[lo] + (pos - (double)lo) * (sorted[lo + 1] - sorted[lo]);
}

/**
 * @brief Calcule les 8 statistiques d'une colonne.
 * @param c La colonne numérique.
 * @param nrows Nombre de lignes.
 * @param out Reçoit 8 valeurs (NaN si la colonne n'a aucune valeur, ou un seul point pour std).
 * @return true en cas de succès, false sinon (df_error).
 */
static bool column_stats(const column_t *c, size_t nrows, double *out)
{
    double *v = malloc((nrows + 1) * sizeof(double));
    size_t n = 0;
    double sum = 0.0;
    double ss = 0.0;

    if (!v){
        set_error("df_describe: out of memory");
        return false;
    }
    for (size_t r = 0; r < nrows; r++)
        if (!column_is_null(c, r))
            sum += (v[n++] = column_number(c, r));
    for (size_t i = 0; i < n; i++)
        ss += (v[i] - sum / (double)n) * (v[i] - sum / (double)n);
    qsort(v, n, sizeof(double), cmp_double);
    out[0] = (double)n;
    out[1] = n ? sum / (double)n : NAN;
    out[2] = n > 1 ? sqrt(ss / (double)(n - 1)) : NAN;
    for (int i = 0; i < 5; i++)
        out[3 + i] = n ? quantile(v, n, i == 0 ? 0.0 : i == 4 ? 1.0 : 0.25 * i) : NAN;
    free(v);
    return true;
}

/**
 * @brief Statistiques des colonnes numériques.
 * @param df Le dataframe.
 * @return Un dataframe : une colonne "stat" de texte (count, mean, std, min, 25%, 50%, 75%, max)
 * puis une colonne flottante par colonne numérique ; NULL en cas d'erreur (df_error).
 * @note L'écart type est corrigé (n - 1), comme dans pandas.
 */
dataframe_t *df_describe(const dataframe_t *df)
{
    size_t k = 0;
    dataframe_t *out = NULL;
    double s[8];

    for (size_t c = 0; df && c < df->ncols; c++)
        k += df->cols[c].type != COL_STRING;
    if (!df || k == 0){
        set_error("df_describe: the dataframe must have at least one numeric column");
        return NULL;
    }
    out = df_alloc(k + 1, 8);
    for (size_t r = 0; out && r < 8; r++)
        if ((r == 0 && !column_init(&out->cols[0], "stat", COL_STRING, 8))
            || !(out->cols[0].strings[r] = df_strdup(STATS[r]))){
            df_free(out);
            return NULL;
        }
    for (size_t c = 0, j = 1; out && c < df->ncols; c++){
        if (df->cols[c].type == COL_STRING)
            continue;
        if (!column_init(&out->cols[j], df->cols[c].name, DT_FLOAT64, 8)
            || !column_stats(&df->cols[c], df->nrows, s)){
            df_free(out);
            return NULL;
        }
        for (size_t r = 0; r < 8; r++)
            column_set_number(&out->cols[j], r, s[r]);
        j++;
    }
    return out;
}
