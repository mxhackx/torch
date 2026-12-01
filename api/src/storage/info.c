/**
 * @file
 * @brief Taille, compteur de références et état d'un storage.
 */
#include "main.h"
#include "include/struct.h"

/**
 * @brief Retourne la taille en octets.
 *
 * @param storage Storage concerné.
 * @return La taille, ou 0 si NULL.
 */
size_t storage_nbytes(const storage_t *storage)
{
    if (!storage){
        set_error("storage_nbytes: storage is NULL");
        return (0);
    }
    return storage->nbytes;
}

/**
 * @brief Retourne le nombre de références.
 *
 * @param storage Storage concerné.
 * @return Le compteur, ou 0 si NULL.
 */
size_t storage_refcount(const storage_t *storage)
{
    if (!storage){
        set_error("storage_refcount: storage is NULL");
        return (0);
    }
    return storage->refcount;
}

/**
 * @brief Indique si des octets sont alloués.
 *
 * @param storage Storage concerné.
 * @return true si le storage contient des données.
 */
bool storage_is_allocated(const storage_t *storage)
{
    return !(storage == NULL || storage->nbytes == 0 || storage->data == NULL);
}

/**
 * @brief Indique si le storage est vide.
 *
 * @param storage Storage concerné.
 * @return true si la taille est 0 ou si le storage est NULL.
 */
bool storage_is_empty(const storage_t *storage)
{
    if (!storage)
        return true;
    return storage->nbytes == 0;
}
