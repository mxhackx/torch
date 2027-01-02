/**
 * @file
 * @brief Affichage : résumé des colonnes et tableau des premières lignes.
 */
#include "main.h"

/** @brief Largeur maximale d'une colonne à l'affichage. */
#define PRINT_WIDTH 24

/**
 * @brief Écrit une cellule sous forme de texte.
 * @param c La colonne.
 * @param row La ligne.
 * @param buf Tampon de sortie.
 * @param size Taille du tampon.
 */
static void cell_text(const column_t *c, size_t row, char *buf, size_t size)
{
    column_format(c, row, buf, size, false);
}

/**
 * @brief Largeur d'une colonne : le plus long texte parmi l'en-tête et les n premières lignes.
 * @param c La colonne.
 * @param n Nombre de lignes affichées.
 * @return La largeur, au plus PRINT_WIDTH.
 */
static int column_width(const column_t *c, size_t n)
{
    char buf[64];
    size_t w = strlen(c->name);

    for (size_t r = 0; r < n; r++){
        cell_text(c, r, buf, sizeof(buf));
        w = strlen(buf) > w ? strlen(buf) : w;
    }
    return w > PRINT_WIDTH ? PRINT_WIDTH : (int)w;
}

/**
 * @brief Affiche les n premières lignes sous forme de tableau.
 * @param df Le dataframe.
 * @param n Nombre de lignes à afficher (au plus nrows).
 */
void df_print(const dataframe_t *df, size_t n)
{
    char buf[64];
    int w[256];

    if (!df || df->ncols > 256)
        return;
    n = n < df->nrows ? n : df->nrows;
    for (size_t c = 0; c < df->ncols; c++){
        w[c] = column_width(&df->cols[c], n);
        printf("%*.*s%s", w[c], w[c], df->cols[c].name, c + 1 < df->ncols ? "  " : "\n");
    }
    for (size_t r = 0; r < n; r++)
        for (size_t c = 0; c < df->ncols; c++){
            cell_text(&df->cols[c], r, buf, sizeof(buf));
            printf("%*.*s%s", w[c], w[c], buf, c + 1 < df->ncols ? "  " : "\n");
        }
    printf("[%zu rows x %zu columns]\n", df->nrows, df->ncols);
}

/**
 * @brief Affiche le type de chaque colonne et son nombre de valeurs manquantes.
 * @param df Le dataframe.
 */
void df_info(const dataframe_t *df)
{
    size_t missing;

    if (!df)
        return;
    printf("%zu rows, %zu columns:\n", df->nrows, df->ncols);
    for (size_t c = 0; c < df->ncols; c++){
        missing = 0;
        for (size_t r = 0; r < df->nrows; r++)
            missing += column_missing(&df->cols[c], r);
        printf("- %s: %s, %zu missing\n", df->cols[c].name, column_type_name(df->cols[c].type), missing);
    }
}
