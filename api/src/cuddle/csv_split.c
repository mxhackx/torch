/**
 * @file
 * @brief Découpage d'une ligne de CSV en champs, avec guillemets.
 */
#include "main.h"

/**
 * @brief Découpe une ligne en champs, en place : les champs sont des sous-chaînes de line.
 * @param line La ligne, modifiée (sans retour chariot final).
 * @param sep Le séparateur.
 * @param fields Tableau de sortie.
 * @param max Taille du tableau.
 * @return Le nombre de champs, ou max + 1 s'il y en a trop.
 * @note Un champ entre guillemets peut contenir le séparateur, un guillemet doublé ("")
 * vaut un guillemet.
 */
size_t csv_split_line(char *line, char sep, char **fields, size_t max)
{
    size_t n = 0;
    char *in = line;
    char *out;

    while (1){
        if (n == max)
            return max + 1;
        fields[n++] = out = in;
        for (bool quoted = false; *in && (quoted || *in != sep); in++){
            if (*in == '"' && quoted && in[1] == '"')
                *out++ = *in++;
            else if (*in == '"')
                quoted = !quoted;
            else
                *out++ = *in;
        }
        if (!*in){
            *out = '\0';
            return n;
        }
        *out = '\0';
        in++;
    }
}
