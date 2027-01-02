/**
 * @file
 * @brief Écriture d'une valeur dans une colonne numérique : nombre et entier.
 */
#include "main.h"

/**
 * @brief Écrit un nombre dans une colonne numérique, converti au dtype de la colonne.
 * @param c La colonne (pas de chaînes).
 * @param row La ligne.
 * @param value La valeur (un booléen vaut vrai si elle est non nulle).
 * @return true.
 */
bool column_set_number(column_t *c, size_t row, double value)
{
    void *p = column_data(c);
    double safe = isfinite(value) ? value : 0.0;

    switch (c->type){
        #define X(enu, type, name, kind) case enu: ((type *)p)[row] = \
            (kind) == KIND_BOOL ? (type)(value != 0.0) : (kind) == KIND_FLOAT ? (type)value : (type)safe; break;
        #include "../tensor/include/dtype_list.def"
        #undef X
    }
    return true;
}

/**
 * @brief Écrit un entier dans une colonne numérique, converti au dtype de la colonne.
 * @param c La colonne (pas de chaînes).
 * @param row La ligne.
 * @param value La valeur.
 * @return true.
 */
bool column_set_int(column_t *c, size_t row, int64_t value)
{
    void *p = column_data(c);

    switch (c->type){
        #define X(enu, type, name, kind) case enu: ((type *)p)[row] = \
            (kind) == KIND_BOOL ? (type)(value != 0) : (type)value; break;
        #include "../tensor/include/dtype_list.def"
        #undef X
    }
    return true;
}
