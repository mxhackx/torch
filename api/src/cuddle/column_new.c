/**
 * @file
 * @brief Initialisation d'une colonne de n valeurs.
 */
#include "main.h"

/**
 * @brief Initialise une colonne de n valeurs à zéro (ou chaînes NULL).
 * @param c La colonne.
 * @param name Son nom (copié).
 * @param type Son type.
 * @param n Nombre de lignes.
 * @return true en cas de succès, false sinon (df_error).
 */
bool column_init(column_t *c, const char *name, col_type_t type, size_t n)
{
    uint64_t shape = n;

    memset(c, 0, sizeof(*c));
    if (type < 0 || type > COL_STRING){
        set_error("column_init: invalid type %d for column '%s'", type, name);
        return false;
    }
    c->type = type;
    c->name = df_strdup(name);
    if (!c->name){
        set_error("column_init: out of memory for column '%s'", name);
        return false;
    }
    if (n == 0)
        return true;
    if (type == COL_STRING)
        c->strings = calloc(n, sizeof(char *));
    else
        c->values = tensor_zeros(1, &shape, (dtype_t)type);
    if (!c->strings && !c->values){
        set_error("column_init: cannot allocate %zu values for column '%s'", n, name);
        free(c->name);
        c->name = NULL;
        return false;
    }
    return true;
}
