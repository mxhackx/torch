/**
 * @file
 * @brief Prototypes du module models : 20 modèles à la scikit-learn.
 */
#ifndef MODELS_PROTO_H
    #define MODELS_PROTO_H
    #include "struct.h"

/*
 * Principe. Un modèle se construit avec ses hyperparamètres, apprend avec model_fit
 * et prédit avec model_predict, comme dans scikit-learn. X est un tenseur
 * (échantillons, caractéristiques) ; y un tenseur (échantillons) : valeurs pour un
 * régresseur, étiquettes entières 0..k-1 pour un classifieur.
 *   model_t *m = model_ridge(1.0, true);
 *   model_fit(m, X, y);
 *   tensor_t *pred = model_predict(m, X_test);
 *   double r2 = model_score(m, X_test, y_test);
 *   model_free(m);
 * Les constructeurs sont générés depuis model_op_list.def, un par modèle : les
 * hyperparamètres de sa ligne, avec leur nom et leur type. Les fonctions ci-dessous
 * sont communes ; une fonction qu'un modèle ne gère pas (predict_proba d'une SVM,
 * transform d'un régresseur) échoue avec set_error.
 */

/* À IMPLÉMENTER : constructeurs, un par ligne de model_op_list.def */
    #define MODEL_UNPAREN(...) __VA_ARGS__
    #define MODEL_OP(family, name, id, args) API model_t *model_##name(MODEL_UNPAREN args);
    #include "model_op_list.def"
    #undef MODEL_OP
    #undef MODEL_UNPAREN

/* À IMPLÉMENTER : interface commune */
/* Apprend à partir de X et de y (y est NULL pour CLUSTER et TRANSFORM) */
API bool model_fit(model_t *model, const tensor_t *x, const tensor_t *y);
/* Prédit : valeurs, étiquettes ou numéros de groupe, un par ligne de X */
API tensor_t *model_predict(const model_t *model, const tensor_t *x);
/* Probabilités de chaque classe (échantillons, classes), pour les classifieurs qui en ont */
API tensor_t *model_predict_proba(const model_t *model, const tensor_t *x);
/* Projette X (TRANSFORM) */
API tensor_t *model_transform(const model_t *model, const tensor_t *x);
/* Revient de l'espace projeté vers l'espace d'origine (TRANSFORM) */
API tensor_t *model_inverse_transform(const model_t *model, const tensor_t *x);
/* Apprend puis prédit sur les mêmes données (CLUSTER) */
API tensor_t *model_fit_predict(model_t *model, const tensor_t *x);
/* R² pour un régresseur, exactitude pour un classifieur ; NaN si erreur */
API double model_score(const model_t *model, const tensor_t *x, const tensor_t *y);
/* Attribut appris par son nom ("coef", "intercept", "centers", "components"...) ; NULL si inconnu */
API const tensor_t *model_attr(const model_t *model, const char *name);
/* Famille du modèle */
API model_family_t model_family(const model_t *model);
/* Libère le modèle et ses attributs */
API void model_free(model_t *model);

/* Internes, sans API */

/* À IMPLÉMENTER : briques partagées */
/* Crée un modèle : copie nhyper hyperparamètres ; les attributs sont NULL */
model_t *model_new(const char *caller, model_kind_t kind, const double *hyper, size_t nhyper);
/* Vérifie que le modèle est appris et que X a n_features colonnes */
bool model_check_input(const char *caller, const model_t *model, const tensor_t *x);
/* Pose un attribut appris (le modèle en prend possession) */
bool model_set_attr(model_t *model, size_t index, tensor_t *value);

#endif
