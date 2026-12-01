/**
 * @file
 * @brief Références, libération et redimensionnement d'un storage.
 */
#include "main.h"
#include "include/struct.h"

/**
 * @brief Ajoute une référence.
 *
 * @param storage Storage concerné.
 * @note NULL est ignoré. Le compteur s'arrête à SIZE_MAX.
 */
void storage_retain(storage_t *storage)
{
    if (!storage || storage->refcount == SIZE_MAX)
        return;
    storage->refcount++;
}

/**
 * @brief Libère le storage sans regarder le compteur.
 *
 * @param storage Storage concerné.
 * @note Préférer storage_release.
 */
void storage_free(storage_t *storage)
{
    if (!storage)
        return;
    free(storage->data);
    free(storage);
}

/**
 * @brief Rend une référence et libère à 0.
 *
 * @param storage Storage concerné.
 * @note NULL est ignoré.
 */
void storage_release(storage_t *storage)
{
    if (!storage)
        return;
    if (storage->refcount == 0){
        set_error("storage_release: storage already released");
        return;
    }
    storage->refcount--;
    if (storage->refcount == 0)
        storage_free(storage);
}

/**
 * @brief Redimensionne un storage non partagé.
 *
 * @param storage Storage concerné.
 * @param new_nbytes Nouvelle taille en octets.
 * @return 0 en cas de succès, -1 sinon.
 * @note Les octets ajoutés ne sont pas initialisés.
 */
int storage_resize(storage_t *storage, size_t new_nbytes)
{
    void *data = NULL;

    if (!storage){
        set_error("storage_resize: storage is NULL");
        return (-1);
    }
    if (storage->refcount != 1){
        set_error("storage_resize: storage is shared (refcount %zu)",
            storage->refcount);
        return (-1);
    }
    if (new_nbytes == storage->nbytes)
        return (0);
    if ((storage->nbytes > 0 && storage->data == NULL)
        || (storage->nbytes == 0 && storage->data != NULL)){
        set_error("storage_resize: data and size are inconsistent");
        return (-1);
    }
    if (new_nbytes == 0){
        free(storage->data);
        storage->data = NULL;
        storage->nbytes = 0;
        return (0);
    }
    data = realloc(storage->data, new_nbytes);
    if (data == NULL){
        set_error("storage_resize: cannot allocate %zu bytes", new_nbytes);
        return (-1);
    }
    storage->nbytes = new_nbytes;
    storage->data = data;
    return (0);
}
