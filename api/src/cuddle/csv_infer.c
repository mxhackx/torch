/**
 * @file
 * @brief Déduction du type d'une colonne à partir de ses cellules texte.
 */
#include <errno.h>
#include "main.h"

/**
 * @brief Dit si une cellule est vide ou vaut NA, NaN ou null.
 * @param s La cellule.
 * @return true si elle représente une valeur manquante.
 */
bool cell_is_null(const char *s)
{
    return !*s || !strcmp(s, "NA") || !strcmp(s, "NaN") || !strcmp(s, "null")
           || !strcmp(s, "NULL");
}

/**
 * @brief Dit si une cellule est un booléen : true ou false, sans tenir compte de la casse.
 * @param s La cellule.
 * @return true si c'est un booléen.
 */
bool cell_is_bool(const char *s)
{
    return !text_casecmp(s, "true") || !text_casecmp(s, "false");
}

/**
 * @brief Dit si une cellule est un entier décimal qui tient dans 64 bits.
 * @param s La cellule.
 * @return true si c'est un entier.
 */
bool cell_is_int(const char *s)
{
    char *end;

    errno = 0;
    strtoll(s, &end, 10);
    return *s && !*end && !errno;
}

/**
 * @brief Dit si une cellule est un nombre flottant.
 * @param s La cellule.
 * @return true si c'est un flottant.
 */
bool cell_is_float(const char *s)
{
    char *end;

    strtod(s, &end);
    return *s && !*end && text_casecmp(s, "nan") && text_casecmp(s, "inf")
           && text_casecmp(s, "-inf") && text_casecmp(s, "infinity");
}

/**
 * @brief Déduit le type d'une colonne : le plus étroit qui convient à toutes les cellules non vides.
 * @param cells Les cellules de la colonne.
 * @param n Leur nombre.
 * @return DT_BOOL, DT_INT64, DT_FLOAT64 ou COL_STRING (COL_STRING si tout est vide).
 */
col_type_t csv_infer_type(char *const *cells, size_t n)
{
    bool b = true;
    bool i = true;
    bool f = true;
    bool seen = false;

    for (size_t r = 0; r < n; r++){
        if (cell_is_null(cells[r]))
            continue;
        seen = true;
        b = b && cell_is_bool(cells[r]);
        i = i && cell_is_int(cells[r]);
        f = f && cell_is_float(cells[r]);
    }
    if (!seen)
        return COL_STRING;
    return b ? DT_BOOL : i ? DT_INT64 : f ? DT_FLOAT64 : COL_STRING;
}
