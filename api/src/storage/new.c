/**
 * @file
 * @brief Création d'un storage.
 */
#include "main.h"
#include "include/struct.h"

/**
 * @brief Crée un storage avec un compteur de références à 1.
 *
 * @param nbytes Taille en octets, 0 accepté.
 * @return Le storage, ou NULL en cas d'échec.
 * @note Les octets ne sont pas initialisés.
 */
storage_t *storage_new(size_t nbytes)
{
    storage_t *storage = malloc(sizeof(storage_t));

    if (!storage){
        set_error("storage_new: out of memory");
        return NULL;
    }
    storage->nbytes = nbytes;
    storage->data = NULL;
    if (nbytes > 0){
        storage->data = malloc(nbytes);
        if (!storage->data){
            free(storage);
            set_error("storage_new: cannot allocate %zu bytes", nbytes);
            return NULL;
        }
    }
    storage->refcount = 1;
    return storage;
}
