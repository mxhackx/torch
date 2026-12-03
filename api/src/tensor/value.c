/**
 * @file
 * @brief Lecture et écriture d'un élément selon son dtype.
 */
#include "main.h"

/**
 * @brief Lit un élément sous forme d'entier et de flottant.
 *
 * @param p Adresse de l'élément.
 * @param dtype Type de l'élément.
 * @param i Reçoit la valeur entière (0 pour un flottant).
 * @param f Reçoit la valeur flottante (la valeur convertie pour un entier).
 */
void tensor_load_value(const void *p, dtype_t dtype, int64_t *i, double *f)
{
    *i = 0;
    if (dtype == DT_FLOAT32)
        *f = *(const float *)p;
    else if (dtype == DT_FLOAT64)
        *f = *(const double *)p;
    else {
        if (dtype == DT_INT32)
            *i = *(const int32_t *)p;
        else if (dtype == DT_INT64)
            *i = *(const int64_t *)p;
        else
            *i = *(const uint8_t *)p;
        *f = (double)*i;
    }
}

/**
 * @brief Écrit un résultat au format d'un dtype.
 *
 * @param p Adresse de l'élément.
 * @param dtype Type de l'élément.
 * @param i Résultat entier, utilisé pour les types entiers et bool.
 * @param f Résultat flottant, utilisé pour les types flottants.
 * @note Un entier trop grand est tronqué ; un bool vaut 1 si i n'est pas nul.
 */
void tensor_store_value(void *p, dtype_t dtype, int64_t i, double f)
{
    if (dtype == DT_FLOAT32)
        *(float *)p = (float)f;
    else if (dtype == DT_FLOAT64)
        *(double *)p = f;
    else if (dtype == DT_INT32)
        *(int32_t *)p = (int32_t)i;
    else if (dtype == DT_INT64)
        *(int64_t *)p = i;
    else
        *(uint8_t *)p = dtype == DT_BOOL ? i != 0 : (uint8_t)i;
}
