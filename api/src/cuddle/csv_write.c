/**
 * @file
 * @brief Écriture d'un dataframe en CSV.
 */
#include "main.h"

/**
 * @brief Écrit un texte, entre guillemets s'il contient le séparateur, un guillemet ou une ligne.
 * @param f Le fichier.
 * @param s Le texte.
 * @param sep Le séparateur.
 */
static void write_text(FILE *f, const char *s, char sep)
{
    bool quote = strchr(s, sep) || strchr(s, '"') || strchr(s, '\n') || strchr(s, '\r');

    if (!quote){
        fputs(s, f);
        return;
    }
    fputc('"', f);
    for (; *s; s++){
        if (*s == '"')
            fputc('"', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

/**
 * @brief Écrit une cellule (rien si elle est manquante).
 * @param f Le fichier.
 * @param c La colonne.
 * @param row La ligne.
 * @param sep Le séparateur.
 */
static void write_cell(FILE *f, const column_t *c, size_t row, char sep)
{
    char buf[64];

    if (column_missing(c, row))
        return;
    if (c->type == COL_STRING){
        write_text(f, c->strings[row], sep);
        return;
    }
    column_format(c, row, buf, sizeof(buf), true);
    fputs(buf, f);
}

/**
 * @brief Écrit le dataframe en CSV, avec une ligne d'en-tête.
 * @param df Le dataframe.
 * @param path Le fichier à créer (écrasé).
 * @param sep Le séparateur.
 * @return true en cas de succès, false sinon (df_error).
 * @note Les flottants sont écrits avec 17 chiffres significatifs : la relecture redonne
 * exactement les mêmes valeurs.
 */
bool df_write_csv(const dataframe_t *df, const char *path, char sep)
{
    FILE *f = df && path ? fopen(path, "wb") : NULL;

    if (!f){
        set_error("df_write_csv: the dataframe and a writable path are required");
        return false;
    }
    for (size_t c = 0; c < df->ncols; c++){
        write_text(f, df->cols[c].name, sep);
        fputc(c + 1 < df->ncols ? sep : '\n', f);
    }
    for (size_t r = 0; r < df->nrows; r++)
        for (size_t c = 0; c < df->ncols; c++){
            write_cell(f, &df->cols[c], r, sep);
            fputc(c + 1 < df->ncols ? sep : '\n', f);
        }
    if (fclose(f) != 0){
        set_error("df_write_csv: error while writing '%s'", path);
        return false;
    }
    return true;
}
