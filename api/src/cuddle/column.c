/**
 * @file
 * @brief Colonne : libération, valeurs manquantes et copie d'une cellule.
 */
#include "main.h"

/**
 * @brief Libère le contenu d'une colonne (pas la colonne elle-même).
 * @param c La colonne.
 * @note Le nombre de chaînes n'est pas connu ici : column_free ne libère que le tableau
 * de pointeurs, df_free libère les chaînes avant.
 */
void column_free(column_t *c)
{
    free(c->name);
    free(c->strings);
    free(c->valid);
    if (c->values)
        tensor_release(c->values);
    memset(c, 0, sizeof(*c));
}

/**
 * @brief Marque une valeur comme manquante.
 * @param c La colonne.
 * @param row La ligne.
 * @param nrows Nombre de lignes de la colonne.
 * @return true en cas de succès, false sinon (df_error).
 */
bool column_set_null(column_t *c, size_t row, size_t nrows)
{
    if (!c->valid){
        c->valid = malloc(nrows);
        if (!c->valid){
            set_error("column_set_null: out of memory for column '%s'", c->name);
            return false;
        }
        memset(c->valid, 1, nrows);
    }
    c->valid[row] = 0;
    if (column_is_float(c))
        column_set_number(c, row, NAN);
    return true;
}

/**
 * @brief Dit si une valeur est manquante.
 * @param c La colonne.
 * @param row La ligne.
 * @return true si elle est manquante.
 */
bool column_is_null(const column_t *c, size_t row)
{
    return c->valid && !c->valid[row];
}

/**
 * @brief Copie une cellule d'une colonne vers une autre du même type.
 * @param dst Colonne de destination.
 * @param i Ligne de destination.
 * @param src Colonne source.
 * @param j Ligne source.
 * @param nrows Nombre de lignes de la destination.
 * @return true en cas de succès, false sinon (df_error).
 */
bool column_copy_cell(column_t *dst, size_t i, const column_t *src, size_t j, size_t nrows)
{
    if (column_is_null(src, j))
        return column_set_null(dst, i, nrows);
    if (src->type == COL_STRING && src->strings[j]){
        dst->strings[i] = df_strdup(src->strings[j]);
        if (!dst->strings[i]){
            set_error("column_copy_cell: out of memory copying a string of '%s'", src->name);
            return false;
        }
    } else if (src->type != COL_STRING){
        size_t sz = tensor_itemsize(src->values);

        memcpy((char *)column_data(dst) + i * sz, (char *)column_data(src) + j * sz, sz);
    }
    return true;
}
