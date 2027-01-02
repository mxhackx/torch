/**
 * @file
 * @brief Petites fonctions de texte portables en C11 : copie et comparaison sans casse.
 */
#include "main.h"

/**
 * @brief Copie une chaîne dans un nouveau bloc (équivalent de strdup, absent de C11).
 *
 * @param s Chaîne terminée par un zéro, non NULL.
 * @return Une copie à libérer avec free, ou NULL si l'allocation échoue.
 */
char *df_strdup(const char *s)
{
    size_t len = strlen(s) + 1;
    char *copy = malloc(len);

    if (!copy){
        set_error("df_strdup: cannot allocate %zu bytes", len);
        return NULL;
    }
    memcpy(copy, s, len);
    return copy;
}

/**
 * @brief Met une lettre ASCII en minuscule, sans dépendre de la locale.
 *
 * @param c Caractère.
 * @return c en minuscule s'il s'agit d'une lettre majuscule ASCII, c sinon.
 */
static int lower_ascii(int c)
{
    return (c >= 'A' && c <= 'Z') ? c + ('a' - 'A') : c;
}

/**
 * @brief Compare deux chaînes sans tenir compte de la casse ASCII (équivalent de strcasecmp).
 *
 * @param a Première chaîne terminée par un zéro.
 * @param b Seconde chaîne terminée par un zéro.
 * @return 0 si elles sont égales à la casse près, négatif si a précède b, positif sinon.
 */
int text_casecmp(const char *a, const char *b)
{
    while (*a && lower_ascii((unsigned char)*a) == lower_ascii((unsigned char)*b)){
        a++;
        b++;
    }
    return lower_ascii((unsigned char)*a) - lower_ascii((unsigned char)*b);
}
