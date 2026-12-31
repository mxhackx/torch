/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** autograd operations unit tests
*/
#include "main.h"
#include "../../src/autograd/include/proto.h"
#include <criterion/criterion.h>
#include <string.h>

typedef autograd_node_t *(*node_binary_t)(autograd_node_t *, autograd_node_t *);
typedef autograd_node_t *(*node_unary_t)(autograd_node_t *);

static tensor_t *tensor_f32(uint8_t ndim, const uint64_t *shape, const float *data, size_t n)
{
    tensor_t *t = tensor_from_data(data, n * sizeof(float), ndim, shape, DT_FLOAT32);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static autograd_node_t *vec(const float *data, uint64_t n, bool requires_grad)
{
    autograd_node_t *node = autograd_leaf(tensor_f32(1, &n, data, n), requires_grad);

    cr_assert_not_null(node, "%s", last_error());
    return node;
}

static autograd_node_t *mat(const float *data, uint64_t r, uint64_t c, bool requires_grad)
{
    uint64_t shape[2] = {r, c};
    autograd_node_t *node = autograd_leaf(tensor_f32(2, shape, data, r * c), requires_grad);

    cr_assert_not_null(node, "%s", last_error());
    return node;
}

static float at(const autograd_node_t *n, int64_t i)
{
    float v = 0;

    cr_assert(tensor_get(autograd_value(n), &i, 1, &v), "%s", last_error());
    return v;
}

static const float A[4] = {1.0f, 4.0f, 9.0f, 16.0f};
static const float B[4] = {2.0f, 2.0f, 2.0f, 2.0f};

Test(autograd_binary, every_operation_matches_tensor_and_links_its_parents)
{
    struct {
        node_binary_t fn;
        autograd_op_t op;
        tensor_t *(*ref)(const tensor_t *, const tensor_t *);
    } table[] = {
        {autograd_add, AG_ADD, tensor_add_broadcast}, {autograd_sub, AG_SUB, tensor_sub_broadcast},
        {autograd_mul, AG_MUL, tensor_mul_broadcast}, {autograd_div, AG_DIV, tensor_div_broadcast},
        {autograd_mod, AG_MOD, tensor_mod_broadcast}, {autograd_pow, AG_POW, tensor_pow_broadcast},
        {autograd_maximum, AG_MAXIMUM, tensor_maximum_broadcast},
        {autograd_minimum, AG_MINIMUM, tensor_minimum_broadcast},
    };

    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++){
        autograd_node_t *a = vec(A, 4, true);
        autograd_node_t *b = vec(B, 4, false);
        autograd_node_t *z = table[i].fn(a, b);
        tensor_t *expected = table[i].ref(autograd_value(a), autograd_value(b));

        cr_assert_not_null(z, "op %zu: %s", i, last_error());
        cr_assert_eq(z->op, table[i].op, "op %zu", i);
        cr_assert_eq(z->nparents, 2);
        cr_assert_eq(z->parents[0], a);
        cr_assert_eq(z->parents[1], b);
        cr_assert_eq(a->refcount, 2);
        cr_assert(z->requires_grad);
        cr_assert(tensor_allclose(autograd_value(z), expected, 1e-6, 1e-6), "op %zu", i);
        tensor_release(expected);
        autograd_release(a);
        autograd_release(b);
        autograd_release(z);
    }
}

Test(autograd_unary, every_operation_matches_tensor_and_links_its_parent)
{
    struct {
        node_unary_t fn;
        autograd_op_t op;
        tensor_t *(*ref)(const tensor_t *);
    } table[] = {
        {autograd_neg, AG_NEG, tensor_neg}, {autograd_abs, AG_ABS, tensor_abs},
        {autograd_log, AG_LOG, tensor_log}, {autograd_exp, AG_EXP, tensor_exp},
        {autograd_sqrt, AG_SQRT, tensor_sqrt}, {autograd_square, AG_SQUARE, tensor_square},
        {autograd_sign, AG_SIGN, tensor_sign}, {autograd_squeeze, AG_SQUEEZE, tensor_squeeze},
        {autograd_contiguous, AG_CONTIGUOUS, tensor_contiguous},
    };

    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++){
        autograd_node_t *a = vec(A, 4, true);
        autograd_node_t *z = table[i].fn(a);
        tensor_t *expected = table[i].ref(autograd_value(a));

        cr_assert_not_null(z, "op %zu: %s", i, last_error());
        cr_assert_eq(z->op, table[i].op, "op %zu", i);
        cr_assert_eq(z->nparents, 1);
        cr_assert_eq(z->parents[0], a);
        cr_assert_eq(a->refcount, 2);
        cr_assert(tensor_allclose(autograd_value(z), expected, 1e-6, 1e-6), "op %zu", i);
        tensor_release(expected);
        autograd_release(a);
        autograd_release(z);
    }
}

Test(autograd_binary, result_has_its_own_tensor)
{
    autograd_node_t *a = vec(A, 4, true);
    autograd_node_t *b = vec(B, 4, true);
    autograd_node_t *z = autograd_add(a, b);

    cr_assert_neq(autograd_value(z), autograd_value(a));
    cr_assert_eq(at(z, 0), 3.0f);
    cr_assert_eq(at(z, 3), 18.0f);
    cr_assert_eq(at(a, 0), 1.0f, "the operand is not modified");
    autograd_release(a);
    autograd_release(b);
    autograd_release(z);
}

Test(autograd_binary, requires_grad_follows_the_parents)
{
    autograd_node_t *a = vec(A, 4, true);
    autograd_node_t *b = vec(B, 4, false);
    autograd_node_t *c = vec(B, 4, false);
    autograd_node_t *with = autograd_mul(a, b);
    autograd_node_t *without = autograd_mul(b, c);

    cr_assert(with->requires_grad);
    cr_assert_not(without->requires_grad);
    cr_assert_eq(without->op, AG_LEAF, "no parent needs a gradient: nothing is recorded");
    cr_assert_eq(without->nparents, 0);
    cr_assert_eq(b->refcount, 2, "only the recorded node retains b");
    autograd_release(a);
    autograd_release(b);
    autograd_release(c);
    autograd_release(with);
    autograd_release(without);
}

Test(autograd_binary, broadcasting_follows_tensor)
{
    float col[3] = {1.0f, 2.0f, 3.0f};
    float row[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    autograd_node_t *a = mat(col, 3, 1, true);
    autograd_node_t *b = mat(row, 1, 4, true);
    autograd_node_t *z = autograd_add(a, b);
    const uint64_t *shape;

    cr_assert_not_null(z, "%s", last_error());
    shape = tensor_shape(autograd_value(z));
    cr_assert_eq(tensor_ndim(autograd_value(z)), 2);
    cr_assert_eq(shape[0], 3);
    cr_assert_eq(shape[1], 4);
    autograd_release(a);
    autograd_release(b);
    autograd_release(z);
}

Test(autograd_binary, constant_operand_is_a_rank_0_leaf)
{
    autograd_node_t *x = vec(A, 4, true);
    autograd_node_t *two = autograd_constant(2.0, DT_FLOAT32);
    autograd_node_t *z = autograd_mul(x, two);

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(at(z, 2), 18.0f);
    cr_assert_not(two->requires_grad);
    autograd_release(x);
    autograd_release(two);
    autograd_release(z);
}

Test(autograd_binary, incompatible_shapes_fail_without_retaining)
{
    float v3[3] = {1.0f, 2.0f, 3.0f};
    autograd_node_t *a = vec(A, 4, true);
    autograd_node_t *b = vec(v3, 3, true);

    cr_assert_null(autograd_add(a, b));
    cr_assert_neq(strlen(last_error()), 0);
    cr_assert_eq(a->refcount, 1);
    cr_assert_eq(b->refcount, 1);
    autograd_release(a);
    autograd_release(b);
}

Test(autograd_binary, null_operands_are_named_in_the_error)
{
    autograd_node_t *a = vec(A, 4, true);

    cr_assert_null(autograd_add(NULL, a));
    cr_assert_str_eq(last_error(), "autograd_add: first operand is NULL");
    cr_assert_null(autograd_mul(a, NULL));
    cr_assert_str_eq(last_error(), "autograd_mul: second operand is NULL");
    cr_assert_eq(a->refcount, 1);
    autograd_release(a);
}

Test(autograd_unary, null_operand_is_named_in_the_error)
{
    cr_assert_null(autograd_exp(NULL));
    cr_assert_str_eq(last_error(), "autograd_exp: operand is NULL");
    cr_assert_null(autograd_sum(NULL, 0, false));
    cr_assert_str_eq(last_error(), "autograd_sum: operand is NULL");
    cr_assert_null(autograd_transpose(NULL, 0, 1));
    cr_assert_null(autograd_cast(NULL, DT_FLOAT64));
}

Test(autograd_unary, sign_keeps_its_values)
{
    float v[3] = {-2.0f, 0.0f, 3.0f};
    autograd_node_t *a = vec(v, 3, true);
    autograd_node_t *z = autograd_sign(a);

    cr_assert_eq(at(z, 0), -1.0f);
    cr_assert_eq(at(z, 1), 0.0f);
    cr_assert_eq(at(z, 2), 1.0f);
    autograd_release(a);
    autograd_release(z);
}

Test(autograd_binary, maximum_and_minimum_broadcast_a_constant)
{
    float v[3] = {-1.0f, 0.5f, 2.0f};
    autograd_node_t *x = vec(v, 3, true);
    autograd_node_t *zero = autograd_constant(0.0, DT_FLOAT32);
    autograd_node_t *relu = autograd_maximum(x, zero);
    autograd_node_t *cap = autograd_minimum(x, zero);

    cr_assert_not_null(relu, "%s", last_error());
    cr_assert_not_null(cap, "%s", last_error());
    cr_assert_eq(at(relu, 0), 0.0f);
    cr_assert_eq(at(relu, 2), 2.0f);
    cr_assert_eq(at(cap, 0), -1.0f);
    cr_assert_eq(at(cap, 2), 0.0f);
    cr_assert(relu->requires_grad);
    autograd_release(x);
    autograd_release(zero);
    autograd_release(relu);
    autograd_release(cap);
}

Test(autograd_matmul, matches_tensor_matmul_and_dot)
{
    float m1[6] = {1, 2, 3, 4, 5, 6};
    float m2[6] = {1, 0, 0, 1, 1, 1};
    autograd_node_t *a = mat(m1, 2, 3, true);
    autograd_node_t *b = mat(m2, 3, 2, true);
    autograd_node_t *z = autograd_matmul(a, b);
    tensor_t *expected = tensor_matmul(autograd_value(a), autograd_value(b));
    autograd_node_t *va = vec(A, 4, true);
    autograd_node_t *vb = vec(B, 4, true);
    autograd_node_t *d = autograd_dot(va, vb);
    float dot_value = 0;

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(z->op, AG_MATMUL);
    cr_assert(tensor_allclose(autograd_value(z), expected, 1e-6, 1e-6));
    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(d->op, AG_DOT);
    cr_assert_eq(tensor_ndim(autograd_value(d)), 0);
    cr_assert(tensor_get(autograd_value(d), NULL, 0, &dot_value), "%s", last_error());
    cr_assert_eq(dot_value, 60.0f);
    tensor_release(expected);
    autograd_release(a);
    autograd_release(b);
    autograd_release(z);
    autograd_release(va);
    autograd_release(vb);
    autograd_release(d);
}

Test(autograd_reduce, sum_stores_axis_and_keepdim)
{
    float m[6] = {1, 2, 3, 4, 5, 6};
    autograd_node_t *a = mat(m, 2, 3, true);
    autograd_node_t *z = autograd_sum(a, 1, true);
    const uint64_t *shape;

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(z->op, AG_SUM);
    cr_assert_eq(z->naxes, 1);
    cr_assert_eq(z->axes[0], 1);
    cr_assert(z->keepdim);
    shape = tensor_shape(autograd_value(z));
    cr_assert_eq(tensor_ndim(autograd_value(z)), 2);
    cr_assert_eq(shape[0], 2);
    cr_assert_eq(shape[1], 1);
    autograd_release(a);
    autograd_release(z);
}

Test(autograd_reduce, negative_axis_is_normalised)
{
    float m[6] = {1, 2, 3, 4, 5, 6};
    autograd_node_t *a = mat(m, 2, 3, true);
    autograd_node_t *z = autograd_mean(a, -1, false);

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(z->op, AG_MEAN);
    cr_assert_eq(z->axes[0], 1);
    cr_assert_not(z->keepdim);
    cr_assert_eq(at(z, 0), 2.0f);
    cr_assert_eq(at(z, 1), 5.0f);
    autograd_release(a);
    autograd_release(z);
}

Test(autograd_reduce, max_and_min)
{
    float m[6] = {1, 5, 3, 4, 2, 6};
    autograd_node_t *a = mat(m, 2, 3, true);
    autograd_node_t *hi = autograd_max(a, 1, false);
    autograd_node_t *lo = autograd_min(a, 1, false);

    cr_assert_eq(hi->op, AG_MAX);
    cr_assert_eq(lo->op, AG_MIN);
    cr_assert_eq(at(hi, 0), 5.0f);
    cr_assert_eq(at(hi, 1), 6.0f);
    cr_assert_eq(at(lo, 0), 1.0f);
    cr_assert_eq(at(lo, 1), 2.0f);
    autograd_release(a);
    autograd_release(hi);
    autograd_release(lo);
}

Test(autograd_reduce, out_of_range_axis_is_refused)
{
    float m[6] = {1, 2, 3, 4, 5, 6};
    autograd_node_t *a = mat(m, 2, 3, true);

    cr_assert_null(autograd_sum(a, 2, false));
    cr_assert_str_eq(last_error(), "autograd_sum: axis 2 out of range for 2 dims");
    cr_assert_null(autograd_sum(a, -3, false));
    cr_assert_eq(a->refcount, 1);
    autograd_release(a);
}

Test(autograd_reduce, mean_of_an_int_tensor_fails_cleanly)
{
    int32_t data[3] = {1, 2, 3};
    uint64_t n = 3;
    autograd_node_t *a = autograd_leaf(tensor_from_data(data, sizeof(data), 1, &n, DT_INT32), false);

    cr_assert_null(autograd_mean(a, 0, false));
    cr_assert_neq(strlen(last_error()), 0);
    autograd_release(a);
}

Test(autograd_shape, transpose_stores_both_axes)
{
    float m[6] = {1, 2, 3, 4, 5, 6};
    autograd_node_t *a = mat(m, 2, 3, true);
    autograd_node_t *z = autograd_transpose(a, 0, 1);
    const uint64_t *shape;

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(z->op, AG_TRANSPOSE);
    cr_assert_eq(z->naxes, 2);
    cr_assert_eq(z->axes[0], 0);
    cr_assert_eq(z->axes[1], 1);
    shape = tensor_shape(autograd_value(z));
    cr_assert_eq(shape[0], 3);
    cr_assert_eq(shape[1], 2);
    autograd_release(a);
    autograd_release(z);
}

Test(autograd_shape, unsqueeze_and_squeeze)
{
    autograd_node_t *a = vec(A, 4, true);
    autograd_node_t *u = autograd_unsqueeze(a, 0);
    autograd_node_t *s = autograd_squeeze(u);

    cr_assert_not_null(u, "%s", last_error());
    cr_assert_eq(u->op, AG_UNSQUEEZE);
    cr_assert_eq(u->naxes, 1);
    cr_assert_eq(u->axes[0], 0);
    cr_assert_eq(tensor_ndim(autograd_value(u)), 2);
    cr_assert_eq(tensor_ndim(autograd_value(s)), 1);
    autograd_release(a);
    autograd_release(u);
    autograd_release(s);
}

Test(autograd_shape, expand_and_cast)
{
    float one[1] = {7.0f};
    uint64_t shape[2] = {3, 1};
    uint64_t target[2] = {3, 4};
    autograd_node_t *a = autograd_leaf(tensor_f32(2, (uint64_t[]){1, 1}, one, 1), true);
    autograd_node_t *e = autograd_expand(a, 2, target);
    autograd_node_t *c = autograd_cast(a, DT_FLOAT64);
    double d = 0;
    int64_t zero = 0;

    (void)shape;
    cr_assert_not_null(e, "%s", last_error());
    cr_assert_eq(e->op, AG_EXPAND);
    cr_assert_eq(tensor_shape(autograd_value(e))[1], 4);
    cr_assert_not_null(c, "%s", last_error());
    cr_assert_eq(c->op, AG_CAST);
    cr_assert_eq(tensor_dtype(autograd_value(c)), DT_FLOAT64);
    cr_assert(tensor_get(autograd_value(c), (int64_t[]){zero, zero}, 2, &d));
    cr_assert_eq(d, 7.0);
    autograd_release(a);
    autograd_release(e);
    autograd_release(c);
}

Test(autograd_mode, no_grad_computes_the_value_but_records_nothing)
{
    autograd_node_t *a = vec(A, 4, true);
    autograd_node_t *b = vec(B, 4, true);
    bool before = autograd_set_grad_enabled(false);
    autograd_node_t *z = autograd_mul(a, b);
    autograd_node_t *s = autograd_sum(a, 0, false);

    autograd_set_grad_enabled(before);
    cr_assert_eq(z->op, AG_LEAF);
    cr_assert_eq(z->nparents, 0);
    cr_assert_not(z->requires_grad);
    cr_assert_eq(at(z, 1), 8.0f);
    cr_assert_eq(s->naxes, 0, "a leaf stores no axis");
    cr_assert_eq(a->refcount, 1, "nothing is retained");
    cr_assert_eq(b->refcount, 1);
    autograd_release(a);
    autograd_release(b);
    autograd_release(z);
    autograd_release(s);
}

Test(autograd_mode, recording_resumes_after_the_section)
{
    autograd_node_t *a = vec(A, 4, true);
    bool before = autograd_set_grad_enabled(false);
    autograd_node_t *off;
    autograd_node_t *on;

    off = autograd_exp(a);
    autograd_set_grad_enabled(before);
    on = autograd_exp(a);
    cr_assert_eq(off->op, AG_LEAF);
    cr_assert_eq(on->op, AG_EXP);
    autograd_release(a);
    autograd_release(off);
    autograd_release(on);
}

Test(autograd_graph, expression_is_recorded_and_freed_in_any_order)
{
    autograd_node_t *x = vec(A, 4, true);
    autograd_node_t *w = vec(B, 4, true);
    autograd_node_t *c = autograd_constant(1.0, DT_FLOAT32);
    autograd_node_t *prod = autograd_mul(x, w);
    autograd_node_t *sum = autograd_add(prod, c);
    autograd_node_t *z = autograd_exp(sum);

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_gt(z->id, sum->id);
    cr_assert_gt(sum->id, prod->id);
    cr_assert_gt(prod->id, w->id);
    autograd_release(prod);
    autograd_release(c);
    autograd_release(x);
    autograd_release(sum);
    autograd_release(z);
    autograd_release(w);
}

Test(autograd_graph, integer_operands_work_without_a_gradient)
{
    int32_t d1[3] = {1, 2, 3};
    int32_t d2[3] = {10, 20, 30};
    uint64_t n = 3;
    autograd_node_t *a = autograd_leaf(tensor_from_data(d1, sizeof(d1), 1, &n, DT_INT32), false);
    autograd_node_t *b = autograd_leaf(tensor_from_data(d2, sizeof(d2), 1, &n, DT_INT32), false);
    autograd_node_t *z = autograd_add(a, b);
    int32_t v = 0;
    int64_t i = 2;

    cr_assert_not_null(z, "%s", last_error());
    cr_assert_not(z->requires_grad);
    cr_assert(tensor_get(autograd_value(z), &i, 1, &v));
    cr_assert_eq(v, 33);
    autograd_release(a);
    autograd_release(b);
    autograd_release(z);
}
