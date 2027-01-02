/**
 * @file
 * @brief Lecture d'une cellule : entier, flottant, texte, valeur manquante.
 */
#include "main.h"

/**
 * @brief Trouve une colonne et vérifie la ligne.
 * @param caller Nom de la fonction publique.
 * @param df Le dataframe.
 * @param row La ligne.
 * @param column Le nom de la colonne.
 * @return La colonne, ou NULL (df_error).
 */
static column_t *locate(const char *caller, const dataframe_t *df, size_t row, const char *column)
{
    column_t *c = df_find(df, column);

    if (c && row >= df->nrows){
        set_error("%s: row %zu out of range, the dataframe has %zu rows", caller, row, df->nrows);
        return NULL;
    }
    return c;
}

/**
 * @brief Entier d'une cellule.
 * @param df Le dataframe.
 * @param row La ligne.
 * @param column La colonne (entière ou booléenne).
 * @param out Reçoit la valeur.
 * @return true en cas de succès, false si elle est manquante ou d'un autre type (df_error).
 */
bool df_get_int(const dataframe_t *df, size_t row, const char *column, int64_t *out)
{
    column_t *c = locate("df_get_int", df, row, column);

    if (!c || !out)
        return false;
    if (c->type == COL_STRING || column_is_float(c) || column_is_null(c, row)){
        set_error("df_get_int: column '%s' is not an integer or bool column or row %zu is missing", column, row);
        return false;
    }
    *out = column_int(c, row);
    return true;
}

/**
 * @brief Flottant d'une cellule (les colonnes entières et booléennes sont converties).
 * @param df Le dataframe.
 * @param row La ligne.
 * @param column La colonne numérique.
 * @param out Reçoit la valeur.
 * @return true en cas de succès, false si elle est manquante ou de texte (df_error).
 */
bool df_get_float(const dataframe_t *df, size_t row, const char *column, double *out)
{
    column_t *c = locate("df_get_float", df, row, column);

    if (!c || !out)
        return false;
    if (c->type == COL_STRING || column_is_null(c, row)){
        set_error("df_get_float: column '%s' is a text column or row %zu is missing", column, row);
        return false;
    }
    *out = column_number(c, row);
    return true;
}

/**
 * @brief Texte d'une cellule.
 * @param df Le dataframe.
 * @param row La ligne.
 * @param column La colonne (COL_STRING).
 * @return La chaîne (propriété du dataframe), ou NULL (df_error).
 */
const char *df_get_string(const dataframe_t *df, size_t row, const char *column)
{
    column_t *c = locate("df_get_string", df, row, column);

    if (!c)
        return NULL;
    if (c->type != COL_STRING || !c->strings[row]){
        set_error("df_get_string: column '%s' is not a text column or row %zu is missing", column, row);
        return NULL;
    }
    return c->strings[row];
}

/**
 * @brief Dit si une cellule est manquante.
 * @param df Le dataframe.
 * @param row La ligne.
 * @param column La colonne.
 * @return true si manquante (false aussi en cas d'erreur, voir last_error).
 */
bool df_is_null(const dataframe_t *df, size_t row, const char *column)
{
    column_t *c = locate("df_is_null", df, row, column);

    return c && (column_is_null(c, row) || (c->type == COL_STRING && !c->strings[row]));
}
