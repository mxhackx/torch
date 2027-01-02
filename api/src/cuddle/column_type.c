/**
 * @file
 * @brief Types des colonnes : nom, famille et affichage d'une cellule, générés depuis dtype_list.def.
 * @note Tout est généré depuis tensor/include/dtype_list.def : ajouter un dtype là-bas l'ajoute ici.
 */
#include "main.h"

/** @brief Famille de chaque dtype. */
static const dtype_kind_t KINDS[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = kind,
    #include "../tensor/include/dtype_list.def"
    #undef X
};

/** @brief Nom de chaque type de colonne, COL_STRING en dernier. */
static const char *const NAMES[DT_COUNT + 1] = {
    #define X(enu, type, name, kind) [enu] = #name,
    #include "../tensor/include/dtype_list.def"
    #undef X
    [DT_COUNT] = "string"
};

/** @brief Nom d'un type de colonne. @param type Le type. @return "float64", "string"... */
const char *column_type_name(col_type_t type)
{
    return type >= 0 && type <= DT_COUNT ? NAMES[type] : "unknown";
}

/** @brief Dit si un type est un flottant. @param type Le type. @return true si oui. */
bool type_is_float(col_type_t type)
{
    return type >= 0 && type < DT_COUNT && KINDS[type] == KIND_FLOAT;
}

/** @brief Dit si une colonne contient des flottants. @param c Colonne. @return true si oui. */
bool column_is_float(const column_t *c)
{
    return type_is_float(c->type);
}

/** @brief Dit si une colonne est numérique ou booléenne. @param c Colonne. @return true si oui. */
bool is_numeric(const column_t *c)
{
    return c->type != COL_STRING;
}

/**
 * @brief Écrit une cellule sous forme de texte.
 * @param c La colonne.
 * @param row La ligne.
 * @param buf Tampon de sortie.
 * @param size Taille du tampon.
 * @param full true pour tous les chiffres significatifs (écriture CSV), false pour l'affichage.
 * @note Un manquant donne "NA" ; un booléen donne true ou false.
 */
void column_format(const column_t *c, size_t row, char *buf, size_t size, bool full)
{
    if (column_missing(c, row))
        snprintf(buf, size, "NA");
    else if (c->type == COL_STRING)
        snprintf(buf, size, "%s", c->strings[row]);
    else if (KINDS[c->type] == KIND_BOOL)
        snprintf(buf, size, "%s", column_int(c, row) ? "true" : "false");
    else if (KINDS[c->type] == KIND_INT)
        snprintf(buf, size, "%lld", (long long)column_int(c, row));
    else
        snprintf(buf, size, full ? (c->type == DT_FLOAT32 ? "%.9g" : "%.17g") : "%.6g",
                 column_number(c, row));
}
