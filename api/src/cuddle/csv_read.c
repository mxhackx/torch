/**
 * @file
 * @brief Lecture d'un fichier CSV en dataframe typé.
 */
#include "main.h"

/**
 * @brief Lit un fichier entier en mémoire.
 * @param path Le chemin.
 * @return Le contenu terminé par un zéro (à libérer), ou NULL (df_error).
 */
static char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *buf = NULL;
    long size;

    if (!f){
        set_error("df_read_csv: cannot open '%s'", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    rewind(f);
    buf = size >= 0 ? malloc((size_t)size + 1) : NULL;
    if (buf && fread(buf, 1, (size_t)size, f) == (size_t)size)
        buf[size] = '\0';
    else{
        free(buf);
        buf = NULL;
        set_error("df_read_csv: cannot read '%s'", path);
    }
    fclose(f);
    return buf;
}

/**
 * @brief Découpe le texte en lignes non vides, en place (retours chariot retirés).
 * @param text Le contenu du fichier, modifié.
 * @param nlines Reçoit le nombre de lignes.
 * @return Le tableau des lignes (à libérer), ou NULL (df_error).
 */
static char **split_lines(char *text, size_t *nlines)
{
    size_t cap = 1;
    char **lines;
    char *next;

    for (char *p = text; *p; p++)
        cap += *p == '\n';
    lines = malloc(cap * sizeof(char *));
    *nlines = 0;
    for (char *line = text; lines && *line; line = next){
        next = strchr(line, '\n');
        if (next)
            *next++ = '\0';
        else
            next = line + strlen(line);
        if (*line && line[strlen(line) - 1] == '\r')
            line[strlen(line) - 1] = '\0';
        if (*line)
            lines[(*nlines)++] = line;
    }
    if (!lines)
        set_error("df_read_csv: out of memory");
    return lines;
}

/**
 * @brief Remplit une colonne depuis ses cellules texte.
 * @param c La colonne initialisée (type déjà choisi).
 * @param cells Les cellules de cette colonne.
 * @param n Nombre de lignes.
 * @return true en cas de succès, false sinon (df_error).
 */
static bool fill_column(column_t *c, char *const *cells, size_t n)
{
    for (size_t r = 0; r < n; r++){
        if (cell_is_null(cells[r])){
            if (!column_set_null(c, r, n))
                return false;
        } else if (c->type == DT_BOOL)
            column_set_int(c, r, text_casecmp(cells[r], "true") == 0);
        else if (c->type == DT_INT64)
            column_set_int(c, r, strtoll(cells[r], NULL, 10));
        else if (c->type != COL_STRING)
            column_set_number(c, r, strtod(cells[r], NULL));
        else if (!(c->strings[r] = df_strdup(cells[r]))){
            set_error("df_read_csv: out of memory");
            return false;
        }
    }
    return true;
}

/**
 * @brief Construit le dataframe depuis les cellules rangées par ligne.
 * @param names Noms des colonnes.
 * @param cells Cellules, nrows * ncols pointeurs rangés ligne par ligne.
 * @param nrows Nombre de lignes.
 * @param ncols Nombre de colonnes.
 * @return Le dataframe, ou NULL (df_error).
 */
static dataframe_t *build(char *const *names, char *const *cells, size_t nrows, size_t ncols)
{
    dataframe_t *df = df_alloc(ncols, nrows);
    char **one = malloc((nrows + 1) * sizeof(char *));
    col_type_t type;

    for (size_t c = 0; df && one && c < ncols; c++){
        for (size_t r = 0; r < nrows; r++)
            one[r] = cells[r * ncols + c];
        type = csv_infer_type(one, nrows);
        if (!column_init(&df->cols[c], names[c], type, nrows)
            || !fill_column(&df->cols[c], one, nrows)){
            df_free(df);
            df = NULL;
        }
    }
    if (!one)
        set_error("df_read_csv: out of memory");
    free(one);
    return one ? df : (df_free(df), NULL);
}

/**
 * @brief Lit un CSV avec une ligne d'en-tête.
 * @param path Le chemin du fichier.
 * @param sep Le séparateur (',' en général).
 * @return Le dataframe, ou NULL (df_error).
 * @note Le type de chaque colonne est le plus étroit qui convient à toutes ses cellules :
 * bool, int, float, sinon string. Une cellule vide, NA, NaN ou null est manquante. Un champ
 * peut être entre guillemets mais ne peut pas contenir de retour à la ligne.
 */
dataframe_t *df_read_csv(const char *path, char sep)
{
    char *text = path ? read_file(path) : NULL;
    size_t nlines = 0;
    char **lines = text ? split_lines(text, &nlines) : NULL;
    size_t ncols = 1;
    char **fields = NULL;
    char **cells = NULL;
    dataframe_t *df = NULL;

    if (!path)
        set_error("df_read_csv: the path must not be NULL");
    if (lines && nlines == 0)
        set_error("df_read_csv: '%s' is empty", path);
    for (char *p = nlines ? lines[0] : ""; *p; p++)
        ncols += *p == sep;
    cells = nlines ? malloc(nlines * ncols * sizeof(char *)) : NULL;
    fields = nlines ? malloc(ncols * sizeof(char *)) : NULL;
    for (size_t l = 0; cells && fields && l < nlines; l++)
        if (csv_split_line(lines[l], sep, l ? cells + (l - 1) * ncols : fields, ncols) != ncols){
            set_error("df_read_csv: line %zu has a different number of fields than the header (%zu)",
                     l + 1, ncols);
            cells = (free(cells), NULL);
        }
    if (cells && fields)
        df = build(fields, cells, nlines - 1, ncols);
    free(cells);
    free(fields);
    free(lines);
    free(text);
    return df;
}
