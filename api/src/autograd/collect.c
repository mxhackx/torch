/**
 * @file
 * @brief Parcours du graphe : nœuds atteignables, triés par id décroissant.
 */
#include "main.h"

/** @brief Tas max de nœuds, ordonné par id : le plus récent en tête. */
typedef struct {
    autograd_node_t **items; /**< Nœuds du tas. */
    size_t size; /**< Nombre de nœuds présents. */
    size_t capacity; /**< Places allouées. */
} heap_t;

/**
 * @brief Double la capacité d'un tableau de nœuds quand il est plein.
 * @param vec Tableau (le tas ou la liste résultat).
 * @return true s'il reste de la place, false sinon (set_error).
 */
static bool grow(heap_t *vec)
{
    autograd_node_t **bigger;

    if (vec->size < vec->capacity)
        return true;
    bigger = realloc(vec->items, (vec->capacity * 2) * sizeof(*bigger));
    if (!bigger){
        set_error("autograd_collect: allocation of %zu nodes failed", vec->capacity * 2);
        return false;
    }
    vec->items = bigger;
    vec->capacity *= 2;
    return true;
}

/**
 * @brief Ajoute un nœud au tas.
 * @param heap Tas.
 * @param node Nœud à ajouter.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool heap_push(heap_t *heap, autograd_node_t *node)
{
    size_t i;

    if (!grow(heap))
        return false;
    i = heap->size++;
    while (i > 0 && heap->items[(i - 1) / 2]->id < node->id){
        heap->items[i] = heap->items[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    heap->items[i] = node;
    return true;
}

/**
 * @brief Retire et retourne le nœud d'id le plus grand.
 * @param heap Tas non vide.
 * @return Le nœud.
 */
static autograd_node_t *heap_pop(heap_t *heap)
{
    autograd_node_t *top = heap->items[0];
    autograd_node_t *last = heap->items[--heap->size];
    size_t i = 0;
    size_t child;

    while ((child = 2 * i + 1) < heap->size){
        if (child + 1 < heap->size && heap->items[child + 1]->id > heap->items[child]->id)
            child++;
        if (heap->items[child]->id <= last->id)
            break;
        heap->items[i] = heap->items[child];
        i = child;
    }
    if (heap->size > 0)
        heap->items[i] = last;
    return top;
}

/**
 * @brief Ajoute au tas les parents d'un nœud qui demandent un gradient.
 * @param heap Tas.
 * @param node Nœud dont on ajoute les parents.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool push_parents(heap_t *heap, const autograd_node_t *node)
{
    for (uint8_t i = 0; i < node->nparents; i++){
        if (node->parents[i]->requires_grad && !heap_push(heap, node->parents[i]))
            return false;
    }
    return true;
}

/**
 * @brief Vide le tas dans la liste résultat, en ignorant les doublons.
 * @param heap Tas contenant la racine.
 * @param res Liste résultat, vide au départ.
 * @return true en cas de succès, false sinon (set_error).
 * @note Un nœud atteint par plusieurs chemins est entré plusieurs fois dans le
 * tas : ses copies sortent à la suite, car elles ont le même id.
 */
static bool drain(heap_t *heap, heap_t *res)
{
    autograd_node_t *node;

    while (heap->size > 0){
        node = heap_pop(heap);
        if (res->size > 0 && res->items[res->size - 1] == node)
            continue;
        if (!grow(res))
            return false;
        res->items[res->size++] = node;
        if (!push_parents(heap, node))
            return false;
    }
    return true;
}

/**
 * @brief Liste les nœuds atteignables depuis une racine qui demandent un gradient.
 * @param root Racine, NULL refusé.
 * @param count Reçoit le nombre de nœuds.
 * @return Un tableau trié par id décroissant (à libérer avec free), ou NULL (set_error).
 * @note Les parents ont toujours un id plus petit que leurs enfants : parcourir
 * les ids décroissants visite chaque nœud après tous ceux qui en dépendent.
 */
autograd_node_t **autograd_collect(autograd_node_t *root, size_t *count)
{
    heap_t heap = {malloc(16 * sizeof(autograd_node_t *)), 0, 16};
    heap_t res = {malloc(16 * sizeof(autograd_node_t *)), 0, 16};
    bool ok = false;

    *count = 0;
    if (!root)
        set_error("autograd_collect: root is NULL");
    else if (!heap.items || !res.items)
        set_error("autograd_collect: allocation failed");
    else
        ok = heap_push(&heap, root) && drain(&heap, &res);
    free(heap.items);
    if (!ok){
        free(res.items);
        return NULL;
    }
    *count = res.size;
    return res.items;
}
