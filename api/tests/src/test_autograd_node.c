/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** autograd nodes, leaves and reference counting unit tests
*/
#include "main.h"
#include "../../src/autograd/include/proto.h"
#include <criterion/criterion.h>
#include <string.h>

static tensor_t *scalar_f32(float v)
{
    tensor_t *t = tensor_new(0, NULL, DT_FLOAT32);

    cr_assert_not_null(t, "%s", last_error());
    tensor_store_value(tensor_data(t), DT_FLOAT32, 0, v);
    return t;
}

static autograd_node_t *leaf_f32(float v, bool requires_grad)
{
    autograd_node_t *n = autograd_leaf(scalar_f32(v), requires_grad);

    cr_assert_not_null(n, "%s", last_error());
    return n;
}

static float value_of(const autograd_node_t *n)
{
    float v = 0;

    cr_assert(tensor_get(autograd_value(n), NULL, 0, &v), "%s", last_error());
    return v;
}

Test(autograd_leaf, keeps_value_and_flag)
{
    autograd_node_t *n = leaf_f32(2.5f, true);

    cr_assert_eq(n->op, AG_LEAF);
    cr_assert_eq(n->nparents, 0);
    cr_assert_eq(n->refcount, 1);
    cr_assert(n->requires_grad);
    cr_assert_null(autograd_grad(n));
    cr_assert_eq(value_of(n), 2.5f);
    autograd_release(n);
}

Test(autograd_leaf, data_leaf_does_not_require_grad)
{
    autograd_node_t *n = leaf_f32(1.0f, false);

    cr_assert_not(n->requires_grad);
    autograd_release(n);
}

Test(autograd_leaf, null_value_is_refused)
{
    cr_assert_null(autograd_leaf(NULL, false));
    cr_assert_str_eq(last_error(), "autograd_leaf: value is NULL");
}

Test(autograd_leaf, int_tensor_cannot_require_grad)
{
    tensor_t *t = tensor_new(0, NULL, DT_INT32);

    cr_assert_null(autograd_leaf(t, true));
    cr_assert_not_null(strstr(last_error(), "int32"), "%s", last_error());
}

Test(autograd_leaf, bool_tensor_cannot_require_grad)
{
    tensor_t *t = tensor_new(0, NULL, DT_BOOL);

    cr_assert_null(autograd_leaf(t, true));
}

Test(autograd_leaf, int_tensor_is_fine_as_data)
{
    tensor_t *t = tensor_new(0, NULL, DT_INT32);
    autograd_node_t *n = autograd_leaf(t, false);

    cr_assert_not_null(n, "%s", last_error());
    autograd_release(n);
}

Test(autograd_constant, float32_keeps_its_value)
{
    autograd_node_t *n = autograd_constant(2.0, DT_FLOAT32);

    cr_assert_not_null(n, "%s", last_error());
    cr_assert_eq(tensor_ndim(autograd_value(n)), 0);
    cr_assert_eq(tensor_numel(autograd_value(n)), 1);
    cr_assert_not(n->requires_grad);
    cr_assert_eq(value_of(n), 2.0f);
    autograd_release(n);
}

Test(autograd_constant, float64_and_int_dtypes)
{
    autograd_node_t *d = autograd_constant(0.1, DT_FLOAT64);
    autograd_node_t *i = autograd_constant(7.9, DT_INT64);
    double dv = 0;
    int64_t iv = 0;

    cr_assert(tensor_get(autograd_value(d), NULL, 0, &dv));
    cr_assert(tensor_get(autograd_value(i), NULL, 0, &iv));
    cr_assert_eq(dv, 0.1);
    cr_assert_eq(iv, 7);
    autograd_release(d);
    autograd_release(i);
}

Test(autograd_accessors, null_node_gives_null)
{
    cr_assert_null(autograd_value(NULL));
    cr_assert_null(autograd_grad(NULL));
}

Test(autograd_node_new, parents_are_retained_and_requires_grad_follows)
{
    autograd_node_t *a = leaf_f32(1.0f, true);
    autograd_node_t *b = leaf_f32(2.0f, false);
    autograd_node_t *p[2] = {a, b};
    autograd_node_t *z = autograd_node_new(AG_ADD, scalar_f32(3.0f), 2, p);

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(z->op, AG_ADD);
    cr_assert_eq(z->nparents, 2);
    cr_assert_eq(z->refcount, 1);
    cr_assert_eq(a->refcount, 2);
    cr_assert_eq(b->refcount, 2);
    cr_assert(z->requires_grad);
    cr_assert_eq(z->parents[0], a);
    cr_assert_eq(z->parents[1], b);
    autograd_release(a);
    autograd_release(b);
    cr_assert_eq(value_of(z->parents[0]), 1.0f, "the parent outlives its owner");
    autograd_release(z);
}

Test(autograd_node_new, without_grad_parents_requires_nothing)
{
    autograd_node_t *a = leaf_f32(1.0f, false);
    autograd_node_t *p[1] = {a};
    autograd_node_t *z = autograd_node_new(AG_NEG, scalar_f32(-1.0f), 1, p);

    cr_assert_not(z->requires_grad);
    autograd_release(a);
    autograd_release(z);
}

Test(autograd_node_new, ids_increase_with_creation_order)
{
    autograd_node_t *a = leaf_f32(1.0f, false);
    autograd_node_t *b = leaf_f32(2.0f, false);
    autograd_node_t *p[2] = {a, b};
    autograd_node_t *z = autograd_node_new(AG_MUL, scalar_f32(2.0f), 2, p);

    cr_assert_gt(a->id, 0);
    cr_assert_gt(b->id, a->id);
    cr_assert_gt(z->id, b->id);
    autograd_release(a);
    autograd_release(b);
    autograd_release(z);
}

Test(autograd_node_new, fresh_node_is_zeroed)
{
    autograd_node_t *a = leaf_f32(1.0f, true);
    autograd_node_t *p[1] = {a};
    autograd_node_t *z = autograd_node_new(AG_SUM, scalar_f32(1.0f), 1, p);

    cr_assert_null(z->grad);
    cr_assert_eq(z->naxes, 0);
    cr_assert_not(z->keepdim);
    autograd_release(a);
    autograd_release(z);
}

Test(autograd_node_new, invalid_op_is_refused_and_value_is_released)
{
    cr_assert_null(autograd_node_new(AG_COUNT, scalar_f32(1.0f), 0, NULL));
    cr_assert_not_null(strstr(last_error(), "op is invalid"), "%s", last_error());
    cr_assert_null(autograd_node_new((autograd_op_t)-1, scalar_f32(1.0f), 0, NULL));
}

Test(autograd_node_new, too_many_parents_is_refused)
{
    cr_assert_null(autograd_node_new(AG_ADD, scalar_f32(1.0f), AUTOGRAD_MAX_PARENTS + 1, NULL));
    cr_assert_not_null(strstr(last_error(), "129 parents"), "%s", last_error());
}

Test(autograd_node_new, null_parents_array_or_entry_is_refused)
{
    autograd_node_t *a = leaf_f32(1.0f, false);
    autograd_node_t *holes[2] = {a, NULL};

    cr_assert_null(autograd_node_new(AG_ADD, scalar_f32(1.0f), 2, NULL));
    cr_assert_null(autograd_node_new(AG_ADD, scalar_f32(1.0f), 2, holes));
    cr_assert_not_null(strstr(last_error(), "parent 1 is NULL"), "%s", last_error());
    cr_assert_eq(a->refcount, 1, "a failed creation retains nothing");
    autograd_release(a);
}

Test(autograd_node_new, accepts_the_maximum_number_of_parents)
{
    autograd_node_t *p[AUTOGRAD_MAX_PARENTS];
    autograd_node_t *z;

    for (int i = 0; i < AUTOGRAD_MAX_PARENTS; i++)
        p[i] = leaf_f32((float)i, false);
    z = autograd_node_new(AG_ADD, scalar_f32(0.0f), AUTOGRAD_MAX_PARENTS, p);
    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(z->nparents, AUTOGRAD_MAX_PARENTS);
    cr_assert_eq(value_of(z->parents[AUTOGRAD_MAX_PARENTS - 1]), 127.0f);
    for (int i = 0; i < AUTOGRAD_MAX_PARENTS; i++)
        autograd_release(p[i]);
    autograd_release(z);
}

Test(autograd_retain, adds_a_reference)
{
    autograd_node_t *n = leaf_f32(1.0f, false);

    cr_assert_eq(autograd_retain(n), n);
    cr_assert_eq(n->refcount, 2);
    autograd_release(n);
    cr_assert_eq(n->refcount, 1);
    autograd_release(n);
}

Test(autograd_retain, null_is_an_error)
{
    cr_assert_null(autograd_retain(NULL));
    cr_assert_str_eq(last_error(), "autograd_retain: node is NULL");
}

Test(autograd_release, null_is_ignored)
{
    autograd_release(NULL);
}

Test(autograd_release, shared_parent_is_freed_once)
{
    autograd_node_t *a = leaf_f32(1.0f, true);
    autograd_node_t *p[2] = {a, a};
    autograd_node_t *z = autograd_node_new(AG_MUL, scalar_f32(1.0f), 2, p);

    cr_assert_eq(a->refcount, 3);
    autograd_release(a);
    cr_assert_eq(a->refcount, 2);
    autograd_release(z);
}

Test(autograd_release, diamond_graph_frees_everything_once)
{
    autograd_node_t *x = leaf_f32(1.0f, true);
    autograd_node_t *px[1] = {x};
    autograd_node_t *l = autograd_node_new(AG_EXP, scalar_f32(1.0f), 1, px);
    autograd_node_t *r = autograd_node_new(AG_LOG, scalar_f32(1.0f), 1, px);
    autograd_node_t *pj[2] = {l, r};
    autograd_node_t *j = autograd_node_new(AG_ADD, scalar_f32(2.0f), 2, pj);

    autograd_release(x);
    autograd_release(l);
    autograd_release(r);
    cr_assert_eq(x->refcount, 2);
    autograd_release(j);
}

Test(autograd_release, grad_is_released_with_the_node)
{
    autograd_node_t *n = leaf_f32(1.0f, true);

    n->grad = scalar_f32(0.0f);
    autograd_release(n);
}

Test(autograd_release, a_very_long_chain_does_not_overflow_the_stack)
{
    autograd_node_t *top = leaf_f32(0.0f, true);
    autograd_node_t *next;
    autograd_node_t *p[1];

    for (int i = 0; i < 300000; i++){
        p[0] = top;
        next = autograd_node_new(AG_NEG, scalar_f32(0.0f), 1, p);
        cr_assert_not_null(next, "%s", last_error());
        autograd_release(top);
        top = next;
    }
    autograd_release(top);
}
