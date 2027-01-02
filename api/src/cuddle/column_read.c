/**
 * @file
 * @brief Lecture d'une valeur d'une colonne : données, nombre et entier.
 */
#include "main.h"

/** @brief Données d'une colonne numérique. @param c La colonne. @return Le tableau (NULL si vide). */
void *column_data(const column_t *c)
{
    return c->values ? tensor_data(c->values) : NULL;
}

/**
 * @brief Valeur d'une cellule numérique en double.
 * @param c La colonne (pas de chaînes).
 * @param row La ligne.
 * @return La valeur, NaN si elle est manquante.
 */
double column_number(const column_t *c, size_t row)
{
    const void *p = column_data(c);

    if (column_is_null(c, row))
        return NAN;
    switch (c->type){
        #define X(enu, type, name, kind) case enu: return (double)((const type *)p)[row];
        #include "../tensor/include/dtype_list.def"
        #undef X
    }
    return NAN;
}

/**
 * @brief Valeur d'une cellule entière ou booléenne en int64 (exacte, sans passer par double).
 * @param c La colonne (pas de chaînes).
 * @param row La ligne.
 * @return La valeur, ou la troncature si la colonne est flottante.
 */
int64_t column_int(const column_t *c, size_t row)
{
    const void *p = column_data(c);

    if (column_is_float(c))
        return (int64_t)column_number(c, row);
    switch (c->type){
        #define X(enu, type, name, kind) case enu: return (int64_t)((const type *)p)[row];
        #include "../tensor/include/dtype_list.def"
        #undef X
    }
    return 0;
}
