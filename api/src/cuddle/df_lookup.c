/**
 * @file
 * @brief Recherche d'une colonne d'un dataframe : pointeur, indice et tenseur.
 */
#include "main.h"

/**
 * @brief Cherche une colonne par son nom.
 * @param df Le dataframe.
 * @param name Le nom.
 * @return La colonne, ou NULL (df_error).
 */
column_t *df_find(const dataframe_t *df, const char *name)
{
    if (!df || !name){
        set_error("df_find: the dataframe and the column name must not be NULL");
        return NULL;
    }
    for (size_t c = 0; c < df->ncols; c++)
        if (strcmp(df->cols[c].name, name) == 0)
            return &df->cols[c];
    set_error("df_find: column '%s' not found", name);
    return NULL;
}

/**
 * @brief Indice d'une colonne.
 * @param df Le dataframe.
 * @param name Le nom.
 * @return L'indice, ou -1 (df_error).
 */
int df_column_index(const dataframe_t *df, const char *name)
{
    column_t *c = df_find(df, name);

    return c ? (int)(c - df->cols) : -1;
}

/**
 * @brief Tenseur des valeurs d'une colonne numérique ou booléenne.
 * @param df Le dataframe.
 * @param name Le nom de la colonne.
 * @return Le tenseur (propriété du dataframe), ou NULL (df_error).
 */
const tensor_t *df_column_tensor(const dataframe_t *df, const char *name)
{
    column_t *c = df_find(df, name);

    if (!c)
        return NULL;
    if (c->type == COL_STRING || !c->values){
        set_error("df_column_tensor: column '%s' has no tensor (text or empty column)", name);
        return NULL;
    }
    return c->values;
}
