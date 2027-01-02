/**
 * @file
 * @brief Libération d'un dataframe, de ses colonnes et de leurs chaînes.
 */
#include "main.h"

/**
 * @brief Libère un dataframe, ses colonnes et leurs chaînes.
 * @param df Le dataframe (NULL accepté).
 */
void df_free(dataframe_t *df)
{
    if (!df)
        return;
    for (size_t c = 0; c < df->ncols; c++){
        if (df->cols[c].strings)
            for (size_t r = 0; r < df->nrows; r++)
                free(df->cols[c].strings[r]);
        column_free(&df->cols[c]);
    }
    free(df->cols);
    free(df);
}
