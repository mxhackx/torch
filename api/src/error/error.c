/**
 * @file
 * @brief Dernier message d'erreur, propre à chaque thread.
 */
#include "main.h"

/** @brief Taille du tampon d'erreur. */
#define ERR_BUF_SIZE 256

/** @brief Message du thread courant. */
static _Thread_local char g_err[ERR_BUF_SIZE];

/**
 * @brief Enregistre le message d'erreur du thread courant.
 *
 * @param fmt Format à la printf.
 * @param ... Valeurs du format.
 * @note Le message est tronqué à 255 caractères.
 */
void set_error(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}

/**
 * @brief Retourne le dernier message d'erreur du thread courant.
 *
 * @return Le message, ou une chaîne vide.
 * @note Un succès n'efface pas le message.
 */
const char *last_error(void)
{
    return g_err;
}

/**
 * @brief Efface le message d'erreur du thread courant.
 */
void clear_error(void)
{
    g_err[0] = '\0';
}
