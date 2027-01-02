/**
 * @file
 * @brief Changement de type d'une colonne et application d'une fonction.
 */
#include "main.h"

/**
 * @brief Écrit une cellule numérique sous forme de texte dans dst.
 * @param dst Colonne de texte.
 * @param i Ligne.
 * @param src Colonne numérique source.
 * @return true en cas de succès, false sinon (df_error).
 */
static bool to_text(column_t *dst, size_t i, const column_t *src)
{
    char buf[64];

    column_format(src, i, buf, sizeof(buf), true);
    dst->strings[i] = df_strdup(buf);
    if (!dst->strings[i])
        set_error("df_astype: out of memory");
    return dst->strings[i] != NULL;
}

/**
 * @brief Lit une cellule de texte comme un nombre ou un booléen et l'écrit dans dst.
 * @param dst Colonne numérique ou booléenne.
 * @param i Ligne.
 * @param src Colonne de texte source.
 * @return true en cas de succès, false si le texte n'est pas un nombre (df_error).
 */
static bool from_text(column_t *dst, size_t i, const column_t *src)
{
    const char *s = src->strings[i];

    if (cell_is_bool(s))
        return column_set_number(dst, i, text_casecmp(s, "true") == 0);
    if (!cell_is_float(s)){
        set_error("df_astype: '%s' in column '%s' is not a number", s, src->name);
        return false;
    }
    return column_set_number(dst, i, strtod(s, NULL));
}

/**
 * @brief Convertit toute la colonne src dans dst.
 * @param dst Colonne de destination du type voulu.
 * @param src Colonne source.
 * @param n Nombre de lignes.
 * @return true en cas de succès, false sinon (df_error).
 */
static bool convert_column(column_t *dst, const column_t *src, size_t n)
{
    bool ok = true;

    for (size_t i = 0; ok && i < n; i++){
        if (column_missing(src, i))
            ok = column_set_null(dst, i, n);
        else if (dst->type == COL_STRING)
            ok = to_text(dst, i, src);
        else if (src->type == COL_STRING)
            ok = from_text(dst, i, src);
        else if (column_is_float(src) || column_is_float(dst))
            ok = column_set_number(dst, i, column_number(src, i));
        else
            ok = column_set_int(dst, i, column_int(src, i));
    }
    return ok;
}

/**
 * @brief Remplace la colonne idx d'une copie de df par sa conversion.
 * @param df Le dataframe.
 * @param idx Indice de la colonne.
 * @param type Type cible.
 * @param f Fonction à appliquer (NULL : simple conversion).
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
static dataframe_t *rebuild(const dataframe_t *df, size_t idx, col_type_t type, double (*f)(double))
{
    dataframe_t *out = df_copy(df);
    column_t fresh = {0};
    column_t *old;
    bool ok = out != NULL;

    old = ok ? &out->cols[idx] : NULL;
    ok = ok && column_init(&fresh, old->name, type, df->nrows);
    ok = ok && convert_column(&fresh, old, df->nrows);
    for (size_t r = 0; ok && f && r < df->nrows; r++)
        if (!column_is_null(&fresh, r))
            column_set_number(&fresh, r, f(column_number(&fresh, r)));
    if (!ok){
        if (out && old && fresh.name)
            column_free(&fresh);
        df_free(out);
        return NULL;
    }
    if (old->strings)
        for (size_t r = 0; r < df->nrows; r++)
            free(old->strings[r]);
    column_free(old);
    *old = fresh;
    return out;
}

/**
 * @brief Change le type d'une colonne.
 * @param df Le dataframe.
 * @param column La colonne à convertir.
 * @param type Le type cible : un dtype de torch (DT_INT32, DT_FLOAT32...) ou COL_STRING.
 * @return Le nouveau dataframe, ou NULL (df_error).
 * @note Un texte qui n'est pas un nombre (ou true / false) fait échouer la conversion vers
 * un type numérique. Une valeur manquante le reste. Un flottant converti en entier est tronqué.
 */
dataframe_t *df_astype(const dataframe_t *df, const char *column, col_type_t type)
{
    column_t *c = df_find(df, column);

    return c ? rebuild(df, (size_t)(c - df->cols), type, NULL) : NULL;
}

/**
 * @brief Applique f à chaque valeur d'une colonne et rend la colonne en flottants.
 * @param df Le dataframe.
 * @param column La colonne (numérique ou booléenne).
 * @param f La fonction.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_apply(const dataframe_t *df, const char *column, double (*f)(double))
{
    column_t *c = df_find(df, column);

    if (c && (!f || c->type == COL_STRING)){
        set_error("df_apply: column '%s' must be numeric and f must not be NULL", column);
        return NULL;
    }
    return c ? rebuild(df, (size_t)(c - df->cols), DT_FLOAT64, f) : NULL;
}
