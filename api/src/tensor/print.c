/**
 * @file
 * @brief Affichage d'un tenseur sur la sortie standard.
 */
#include "main.h"

/**
 * @brief Affiche un élément selon son dtype.
 *
 * @param p Adresse de l'élément.
 * @param dtype Type de l'élément.
 */
static void print_value(const void *p, dtype_t dtype)
{
    int64_t i;
    double f;

    tensor_load_value(p, dtype, &i, &f);
    if (dtype == DT_BOOL)
        printf("%s", i ? "true" : "false");
    else if (dtype_is_float(dtype))
        printf("%g", f);
    else
        printf("%" PRId64, i);
}

/**
 * @brief Affiche une dimension entre crochets, puis les suivantes.
 *
 * @param tensor Tenseur valide.
 * @param dim Dimension à afficher ; ndim désigne un élément.
 * @param indices Indices courants, modifiés pendant le parcours.
 */
static void print_dim(const tensor_t *tensor, uint8_t dim, uint64_t *indices)
{
    const char *data = storage_const_data(tensor->storage);

    if (dim == tensor->ndim){
        print_value(data + tensor_byte_offset(tensor, indices), tensor->dtype);
        return;
    }
    printf("[");
    for (uint64_t i = 0; i < tensor->shape[dim]; i++){
        if (i)
            printf(", ");
        indices[dim] = i;
        print_dim(tensor, dim + 1, indices);
    }
    printf("]");
}

/**
 * @brief Affiche les valeurs et le dtype d'un tenseur, sur une ligne.
 *
 * @param tensor Tenseur.
 * @note Exemple : tensor([[1, 2], [3, 4]], dtype=int32). Tous les éléments sont
 * affichés, sans abréviation. Un tenseur vide donne tensor([], ...).
 * @note Un tenseur invalide n'affiche rien et écrit un message d'erreur.
 */
void tensor_print(const tensor_t *tensor)
{
    uint64_t indices[MAX_NDIM] = {0};

    if (!tensor_is_valid(tensor)){
        set_error("tensor_print: tensor is not valid");
        return;
    }
    printf("tensor(");
    if (tensor_numel(tensor) == 0)
        printf("[]");
    else
        print_dim(tensor, 0, indices);
    printf(", dtype=%s)\n", dtype_name(tensor->dtype));
}
