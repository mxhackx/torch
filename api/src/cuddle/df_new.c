/**
 * @file
 * @brief Allocation d'un dataframe dont les colonnes sont vides.
 */
#include "main.h"

/**
 * @brief Alloue un dataframe dont les colonnes sont vides (à initialiser).
 * @param ncols Nombre de colonnes.
 * @param nrows Nombre de lignes.
 * @return Le dataframe, ou NULL (df_error).
 */
dataframe_t *df_alloc(size_t ncols, size_t nrows)
{
    dataframe_t *df = calloc(1, sizeof(*df));

    if (!df){
        set_error("df_alloc: out of memory");
        return NULL;
    }
    df->nrows = nrows;
    df->ncols = ncols;
    df->cols = ncols ? calloc(ncols, sizeof(column_t)) : NULL;
    if (ncols && !df->cols){
        free(df);
        set_error("df_alloc: out of memory for %zu columns", ncols);
        return NULL;
    }
    return df;
}
