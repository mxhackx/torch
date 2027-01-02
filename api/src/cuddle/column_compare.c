/**
 * @file
 * @brief Valeurs manquantes et comparaison de deux cellules d'une colonne.
 */
#include "main.h"

/**
 * @brief Dit si une cellule est manquante (valeur absente ou chaîne NULL).
 * @param c La colonne.
 * @param row La ligne.
 * @return true si elle est manquante.
 */
bool column_missing(const column_t *c, size_t row)
{
    return column_is_null(c, row) || (c->type == COL_STRING && !c->strings[row]);
}

/**
 * @brief Compare deux cellules d'une colonne, les manquantes après toutes les autres.
 * @param c La colonne.
 * @param i Première ligne.
 * @param j Seconde ligne.
 * @return Négatif, nul ou positif comme strcmp. Les entiers sont comparés exactement.
 */
int column_compare(const column_t *c, size_t i, size_t j)
{
    bool ni = column_missing(c, i);
    bool nj = column_missing(c, j);
    double a;
    double b;

    if (ni || nj)
        return ni == nj ? 0 : (ni ? 1 : -1);
    if (c->type == COL_STRING)
        return strcmp(c->strings[i], c->strings[j]);
    if (!column_is_float(c))
        return (column_int(c, i) > column_int(c, j)) - (column_int(c, i) < column_int(c, j));
    a = column_number(c, i);
    b = column_number(c, j);
    return (a > b) - (a < b);
}
