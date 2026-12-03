/**
 * @file
 * @brief Accès aux octets d'un storage, remplissage et échange.
 */
#include "main.h"
#include "include/struct.h"

/**
 * @brief Donne accès aux octets en écriture.
 *
 * @param storage Storage concerné.
 * @return Les octets, ou NULL (storage absent ou vide).
 */
void *storage_data(storage_t *storage)
{
    if (!storage){
        set_error("storage_data: storage is NULL");
        return NULL;
    }
    return storage->data;
}

/**
 * @brief Donne accès aux octets en lecture seule.
 *
 * @param storage Storage concerné.
 * @return Les octets, ou NULL (storage absent ou vide).
 */
const void *storage_const_data(storage_t *storage)
{
    if (!storage){
        set_error("storage_const_data: storage is NULL");
        return NULL;
    }
    return storage->data;
}

/**
 * @brief Met tous les octets à 0.
 *
 * @param storage Storage concerné.
 * @return 0 en cas de succès, -1 sinon.
 */
int storage_zero(storage_t *storage)
{
    if (!storage){
        set_error("storage_zero: storage is NULL");
        return (-1);
    }
    if (storage->nbytes == 0)
        return (0);
    if (!storage->data){
        set_error("storage_zero: storage has no data");
        return (-1);
    }
    memset(storage->data, 0, storage->nbytes);
    return (0);
}

/**
 * @brief Remplit le storage avec un octet.
 *
 * @param storage Storage concerné.
 * @param val Octet à répéter.
 * @return 0 en cas de succès, -1 sinon.
 */
int storage_fill(storage_t *storage, unsigned char val)
{
    if (!storage){
        set_error("storage_fill: storage is NULL");
        return (-1);
    }
    if (storage->nbytes == 0)
        return (0);
    if (!storage->data){
        set_error("storage_fill: storage has no data");
        return (-1);
    }
    memset(storage->data, val, storage->nbytes);
    return (0);
}

/**
 * @brief Échange les données et les tailles de deux storages.
 *
 * @param a Premier storage.
 * @param b Second storage.
 * @return 0 en cas de succès, -1 sinon.
 * @note Les compteurs de références ne sont pas échangés.
 */
int storage_swap(storage_t *a, storage_t *b)
{
    void *c;
    size_t s;

    if (!a || !b){
        set_error("storage_swap: storage is NULL");
        return (-1);
    }
    if (a == b)
        return (0);
    s = a->nbytes;
    a->nbytes = b->nbytes;
    b->nbytes = s;
    c = a->data;
    a->data = b->data;
    b->data = c;
    return (0);
}
