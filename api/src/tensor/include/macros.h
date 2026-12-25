/**
 * @file
 * @brief Macros-fonctions et fonctions inline : dtypes, tenseur utilisable,
 * opérations élément par élément.
 *
 * Les six fonctions inline (binary, unary, cmp ; entier et flottant) calculent
 * une opération à partir de sa constante ; PICK_OP_FUNC choisit la bonne selon
 * le type de l'opérande et APPLY_OP selon le genre d'opération.
 */
#ifndef TENSOR_MACROS_H
    #define TENSOR_MACROS_H

    /** @brief Famille de chaque dtype (définie dans dtype_kind.c). */
    extern const dtype_kind_t dt_kinds[DT_COUNT];
    /** @brief Taille de chaque dtype (définie dans dtype.c). */
    extern const size_t dt_sizes[DT_COUNT];
    /** @brief Nom de chaque dtype (défini dans dtype.c). */
    extern char *const dt_names[DT_COUNT];
    /** @brief Table de promotion (définie dans dtype.c). */
    extern const dtype_t dt_promo[DT_COUNT][DT_COUNT];

    /**
     * @brief Indique si une valeur est un dtype.
     *
     * @param caller Nom de la fonction appelante pour le message d'erreur, ou NULL.
     * @param d Valeur d'un dtype.
     * @return Non nul si valide.
     */
    static inline int dtype_is_valid(const char *caller, int d)
    {
        if (d < 0 || d >= DT_COUNT){
            if (!caller){
                set_error("dtype_is_valid: %d dtype is invalid", d);
                return (0);
            }
            set_error("%s: %d dtype is invalid", caller, d);
            return (0);
        }
        return (1);
    }

    /**
     * @brief Indique si un dtype est flottant.
     *
     * @param d Valeur d'un dtype.
     * @return Non nul si flottant.
     */
    static inline int dtype_is_float(int d)
    {
        return dtype_is_valid("dtype_is_float", d) && dt_kinds[d] == KIND_FLOAT;
    }

    /**
     * @brief Indique si un dtype est entier.
     *
     * @param d Valeur d'un dtype.
     * @return Non nul si entier.
     */
    static inline int dtype_is_int(int d)
    {
        return dtype_is_valid("dtype_is_int", d) && dt_kinds[d] == KIND_INT;
    }

    /**
     * @brief Indique si un dtype est booléen.
     *
     * @param d Valeur d'un dtype.
     * @return Non nul si booléen.
     */
    static inline int dtype_is_bool(int d)
    {
        return dtype_is_valid("dtype_is_bool", d) && dt_kinds[d] == KIND_BOOL;
    }

    /**
     * @brief Donne la famille d'un dtype.
     *
     * @param d Valeur d'un dtype.
     * @return KIND_BOOL, KIND_INT ou KIND_FLOAT, ou -1 si le dtype est invalide.
     */
    static inline int dtype_kind(int d)
    {
        if (!dtype_is_valid("dtype_kind", d))
            return (-1);
        return dt_kinds[d];
    }

    /**
     * @brief Retourne la taille d'un élément.
     *
     * @param d Valeur d'un dtype.
     * @return La taille en octets, ou 0 si le dtype est invalide.
     */
    static inline size_t dtype_size(int d)
    {
        if (!dtype_is_valid("dtype_size", d))
            return 0;
        return dt_sizes[d];
    }

    /**
     * @brief Retourne le nom d'un dtype.
     *
     * @param d Valeur d'un dtype.
     * @return Le nom, ou NULL si le dtype est invalide.
     */
    static inline const char *dtype_name(int d)
    {
        if (!dtype_is_valid("dtype_name", d))
            return NULL;
        return dt_names[d];
    }

    /**
     * @brief Donne le type du résultat entre deux dtypes.
     *
     * @param a Premier dtype.
     * @param b Second dtype.
     * @return Le dtype promu, ou -1 si un dtype est invalide.
     */
    static inline int dtype_promote(int a, int b)
    {
        if (!dtype_is_valid("dtype_promote", a) || !dtype_is_valid("dtype_promote", b))
            return -1;
        return dt_promo[a][b];
    }

    /**
     * @brief Indique si une conversion suit la promotion.
     *
     * @param from Dtype d'origine.
     * @param to Dtype visé.
     * @return Non nul si la conversion est permise.
     */
    static inline int dtype_can_cast(int from, int to)
    {
        if (!dtype_is_valid("dtype_can_cast", from) || !dtype_is_valid("dtype_can_cast", to))
            return (0);
        return dtype_promote(from, to) == to;
    }

    /**
     * @brief Contrôle qu'un tenseur est utilisable : non NULL et valid à true.
     *
     * @param caller Nom de la fonction appelante, pour le message d'erreur
     * (NULL accepté : le message commence alors par tensor_usable).
     * @param tensor Tenseur à contrôler.
     * @return true si tensor est utilisable, false sinon (un message est écrit).
     * @note Ne relit ni shape, ni strides, ni storage : le champ valid est posé
     * à la création, seule la bibliothèque écrit ces champs.
     */
    static inline bool tensor_usable(const char *caller, const tensor_t *tensor)
    {
        if (!caller)
            caller = "tensor_usable";
        if (!tensor){
            set_error("%s: tensor is NULL", caller);
            return false;
        }
        if (!tensor->valid){
            set_error("%s: tensor is not valid", caller);
            return false;
        }
        return true;
    }

    /**
     * @brief Choisit la variante flottante ou entière d'un calcul selon le type de x.
     *
     * @param k Famille : binary, unary ou cmp.
     * @param op Constante de tensor_op_t.
     * @param x Premier opérande (son type décide : float et double donnent la variante flottante).
     * @param y Second opérande (ignoré par les opérations unaires).
     */
    #define PICK_OP_FUNC(k, op, x, y) \
        _Generic((x), float: k##_f, double: k##_f, default: k##_i)(op, x, y)

    /**
     * @brief Calcule une opération et convertit le résultat en T.
     *
     * @param T Type du résultat.
     * @param kind Genre de l'opération (op_kind_t).
     * @param op Constante de tensor_op_t.
     * @param x Premier opérande.
     * @param y Second opérande (ignoré par les opérations unaires).
     */
    #define APPLY_OP(T, kind, op, x, y) \
        ((T)((kind) == OPK_BINARY ? PICK_OP_FUNC(binary, op, x, y) : \
            (kind) == OPK_CMP ? PICK_OP_FUNC(cmp, op, x, y) : \
            PICK_OP_FUNC(unary, op, x, x)))

    /**
     * @brief Lit *p avec son dtype d, puis convertit la valeur en type T.
     *
     * @param T Type voulu.
     * @param p Adresse de l'élément, ou NULL (le résultat vaut alors 0).
     * @param d Dtype de l'élément.
     */
    #define READ_AS(T, p, d) \
        ((p) == NULL ? 0 : \
         (d) == DT_INT32 ? (T)*(const int32_t *)(p) : \
         (d) == DT_INT64 ? (T)*(const int64_t *)(p) : \
         (d) == DT_FLOAT32 ? (T)*(const float *)(p) : \
         (d) == DT_FLOAT64 ? (T)*(const double *)(p) : \
         (T)*(const uint8_t *)(p))

    /**
     * @brief Lit un élément en int64_t, ou 0 si son dtype est flottant.
     *
     * @param p Adresse de l'élément.
     * @param d Dtype de l'élément.
     * @note Évite la conversion d'un NaN ou d'un inf en entier, qui est indéfinie.
     */
    #define READ_INT(p, d) (dtype_is_float(d) ? 0 : READ_AS(int64_t, p, d))

    /** @brief Vrai pour les réductions qui gardent un élément de la ligne. */
    #define IS_PICK(op) ((op) == REDUCE_MAX || (op) == REDUCE_MIN \
        || (op) == REDUCE_ARGMAX || (op) == REDUCE_ARGMIN)

    #define IS_CMP(op) ((op) == REDUCE_EQUAL || (op) == REDUCE_NE \
        || (op) == REDUCE_GREATER || (op) == REDUCE_LESS)
    
    /** @brief Vrai pour les réductions qui testent les éléments (any, all). */
    #define IS_TRUTH(op) ((op) == REDUCE_ANY || (op) == REDUCE_ALL)

    /**
     * @brief Donne le genre d'une opération (comparaison, unaire ou binaire).
     *
     * @param op Constante de tensor_op_t.
     * @return OPK_CMP, OPK_UNARY ou OPK_BINARY.
     */
    static inline op_kind_t op_kind(tensor_op_t op)
    {
        return op < OP_UNARY_FIRST ? OPK_CMP : op < OP_BINARY_FIRST ? OPK_UNARY : OPK_BINARY;
    }

    /**
     * @brief Calcule x op y sur des entiers.
     *
     * @param op Opération binaire.
     * @param x Premier opérande.
     * @param y Second opérande.
     * @return Le résultat, ou 0 si op n'est pas une opération binaire.
     */
    static inline int64_t binary_i(tensor_op_t op, int64_t x, int64_t y)
    {
        switch (op){
            #define BINARY_OP(enu, name, expr_i, expr_f) case enu: { return expr_i; }
            #include "binary_op_list.def"
            #undef BINARY_OP
        default:
            return 0;
        }
    }

    /**
     * @brief Calcule x op y sur des flottants.
     *
     * @param op Opération binaire.
     * @param x Premier opérande.
     * @param y Second opérande.
     * @return Le résultat, ou 0 si op n'est pas une opération binaire.
     */
    static inline double binary_f(tensor_op_t op, double x, double y)
    {
        switch (op){
            #define BINARY_OP(enu, name, expr_i, expr_f) case enu: { return expr_f; }
            #include "binary_op_list.def"
            #undef BINARY_OP
        default:
            return 0;
        }
    }

    /**
     * @brief Calcule op(x) sur des entiers.
     *
     * @param op Opération unaire.
     * @param x Opérande.
     * @param y Ignoré (garde la même signature que binary_i).
     * @return Le résultat, ou 0 si op n'est pas une opération unaire.
     */
    static inline int64_t unary_i(tensor_op_t op, int64_t x, int64_t y)
    {
        (void)y;
        switch (op){
            #define UNARY_OP(enu, name, expr_i, expr_f) case enu: { return expr_i; }
            #include "unary_op_list.def"
            #undef UNARY_OP
        default:
            return 0;
        }
    }

    /**
     * @brief Calcule op(x) sur des flottants.
     *
     * @param op Opération unaire.
     * @param x Opérande.
     * @param y Ignoré (garde la même signature que binary_f).
     * @return Le résultat, ou 0 si op n'est pas une opération unaire.
     */
    static inline double unary_f(tensor_op_t op, double x, double y)
    {
        (void)y;
        switch (op){
            #define UNARY_OP(enu, name, expr_i, expr_f) case enu: { return expr_f; }
            #include "unary_op_list.def"
            #undef UNARY_OP
        default:
            return 0;
        }
    }

    /**
     * @brief Compare deux entiers.
     *
     * @param op Comparaison (CMP_EQ, CMP_NE, CMP_GT, CMP_LT, CMP_GE, CMP_LE).
     * @param x Premier opérande.
     * @param y Second opérande.
     * @return 1 si la comparaison est vraie, 0 sinon.
     */
    static inline int64_t cmp_i(tensor_op_t op, int64_t x, int64_t y)
    {
        int c = x < y ? -1 : x == y ? 0 : 1;

        switch (op){
            #define COMPARE_OP(enu, name, expr) case enu: { int x = c, y = 0; return expr; }
            #include "compare_list.def"
            #undef COMPARE_OP
        default:
            return 0;
        }
    }

    /**
     * @brief Compare deux flottants.
     *
     * @param op Comparaison (CMP_EQ, CMP_NE, CMP_GT, CMP_LT, CMP_GE, CMP_LE).
     * @param x Premier opérande.
     * @param y Second opérande.
     * @return 1 si la comparaison est vraie, 0 sinon.
     * @note Si un opérande est NaN, seule CMP_NE est vraie.
     */
    static inline double cmp_f(tensor_op_t op, double x, double y)
    {
        int c;

        if (x != x || y != y)
            return op == CMP_NE;
        c = x < y ? -1 : x == y ? 0 : 1;
        switch (op){
            #define COMPARE_OP(enu, name, expr) case enu: { int x = c, y = 0; return expr; }
            #include "compare_list.def"
            #undef COMPARE_OP
        default:
            return 0;
        }
    }

#endif
