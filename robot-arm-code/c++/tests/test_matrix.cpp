// Tests for linalg/matrix.hpp: construction, element access, arithmetic and helpers.
// Uses int (and small float values) so all results are exact and can be compared with ==.

#include <cmath>
#include <cstddef>
#include <iostream>
#include "linalg/matrix.hpp"
#include "linalg/matrix_io.hpp"
#include "test_support/check.hpp"
using namespace linalg;

// Element-wise comparison via the two-index operator[]
template<typename T, std::size_t R, std::size_t C>
bool equal(const Matrix<T, R, C>& a, const Matrix<T, R, C>& b)
{
    for (std::size_t i = 0; i < R; i++)
        for (std::size_t j = 0; j < C; j++)
            if (a[i, j] != b[i, j]) return false;
    return true;
}

void test_default_is_zero(test::Checker& c)
{
    Matrix<int, 3, 4> z;
    bool all_zero = true;
    for (std::size_t i = 0; i < 3; i++)
        for (std::size_t j = 0; j < 4; j++)
            all_zero = all_zero && z[i, j] == 0;
    c.check(all_zero, "default-constructed matrix is zero");
}

void test_construction_and_access(test::Checker& c)
{
    // Non-square on purpose: a swapped row/column index cannot go unnoticed
    Matrix<int, 2, 3> a{{{{1, 2, 3}, {4, 5, 6}}}};
    c.check(a[0, 0] == 1 && a[0, 1] == 2 && a[0, 2] == 3 && a[1, 0] == 4 && a[1, 1] == 5 && a[1, 2] == 6,
            "construction from rows and two-index access");
}

void test_flat_index_is_row_major(test::Checker& c)
{
    Matrix<int, 2, 3> a{{{{1, 2, 3}, {4, 5, 6}}}};
    for (std::size_t k = 0; k < 6; k++)
        c.check(a[k] == static_cast<int>(k) + 1, [&] { return test::format("flat index %zu is %d", k, a[k]); });
}

void test_write_access(test::Checker& c)
{
    Matrix<int, 2, 3> a;
    a[1, 2] = 42;
    c.check(a[1, 2] == 42, "write through the two-index operator");
    c.check(a[5] == 42, "the same element through the flat index");
    c.check(a[0, 0] == 0, "nothing else changed");
}

void test_addition_subtraction(test::Checker& c)
{
    Matrix<int, 2, 3> a{{{{1, 2, 3}, {4, 5, 6}}}};
    Matrix<int, 2, 3> b{{{{0, 5, 6}, {8, 9, 1}}}};
    c.check(equal(a + b, Matrix<int, 2, 3>{{{{1, 7, 9}, {12, 14, 7}}}}), "a + b");
    c.check(equal(a - b, Matrix<int, 2, 3>{{{{1, -3, -3}, {-4, -4, 5}}}}), "a - b");
}

void test_products(test::Checker& c)
{
    Matrix<int, 2, 3> a{{{{1, 2, 3}, {4, 5, 6}}}};
    Matrix<int, 3, 2> b{{{{7, 8}, {9, 10}, {11, 12}}}};
    c.check(equal(a * b, Matrix<int, 2, 2>{{{{58, 64}, {139, 154}}}}), "non-square product");

    // A*B != B*A: catches implementations that mix up which factor is which
    Matrix<int, 2, 2> p{{{{1, 2}, {3, 4}}}};
    Matrix<int, 2, 2> q{{{{0, 1}, {1, 0}}}};
    c.check(equal(p * q, Matrix<int, 2, 2>{{{{2, 1}, {4, 3}}}}), "p * q");
    c.check(equal(q * p, Matrix<int, 2, 2>{{{{3, 4}, {1, 2}}}}), "q * p");

    Matrix<int, 3, 3> id{{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}};
    Matrix<int, 3, 3> m{{{{2, -1, 4}, {0, 3, 5}, {7, 1, -2}}}};
    c.check(equal(id * m, m) && equal(m * id, m), "product with the identity");

    Vector<int, 3> v{{{{1}, {0}, {-1}}}};
    Vector<int, 2> r = a * v;
    c.check(r[0] == -2 && r[1] == -2, "matrix-vector product");

    // Small values that are exact in float, so == is safe here
    Matrix<float, 2, 2> f{{{{0.5f, 2.0f}, {-1.0f, 0.25f}}}};
    Matrix<float, 2, 2> g{{{{4.0f, 0.0f}, {1.0f, 8.0f}}}};
    c.check(equal(f * g, Matrix<float, 2, 2>{{{{4.0f, 16.0f}, {-3.75f, 2.0f}}}}), "float product");
}

void test_vector_indexing(test::Checker& c)
{
    Vector<int, 4> v{{{10, 20, 30, 40}}};
    bool same = true;
    for (std::size_t k = 0; k < 4; k++) same = same && v[k] == v[k, 0];
    c.check(same && v[3] == 40, "vector: flat index equals (k, 0)");
}

void test_transpose(test::Checker& c)
{
    Matrix<int, 2, 3> a{{{{1, 2, 3}, {4, 5, 6}}}};
    c.check(equal(transpose(a), Matrix<int, 3, 2>{{{{1, 4}, {2, 5}, {3, 6}}}}), "transpose");
    c.check(equal(transpose(transpose(a)), a), "transpose twice gives the original");
}

void test_swap_rows(test::Checker& c)
{
    const Matrix<int, 2, 3> orig{{{{1, 2, 3}, {4, 5, 6}}}};
    Matrix<int, 2, 3> a = orig;
    swap_rows(a, 0, 0);
    c.check(equal(a, orig), "swapping a row with itself changes nothing");
    swap_rows(a, 0, 1);
    c.check(equal(a, Matrix<int, 2, 3>{{{{4, 5, 6}, {1, 2, 3}}}}), "swap rows 0 and 1");
    swap_rows(a, 0, 1);
    c.check(equal(a, orig), "swapping twice restores the original");
}

void test_argmax_column(test::Checker& c)
{
    auto abs_proj = [](int a) { return std::abs(a); };
    Vector<int, 3> v{{{{1}, {0}, {-2}}}};
    c.check(argmax_column(v, 0) == 0, "argmax of a vector");
    c.check(argmax_column(v, 0, 1) == 1, "argmax from first_row = 1");
    c.check(argmax_column(v, 0, 0, abs_proj) == 2, "argmax of |entries|");
    c.check(argmax_column(v, 0, 2) == 2, "first_row = last row");

    Matrix<int, 3, 2> M{{{{9, 9}, {0, 1}, {5, -8}}}};
    c.check(argmax_column(M, 1) == 0, "argmax in column 1");
    c.check(argmax_column(M, 1, 1, abs_proj) == 2, "argmax of |entries| in column 1 from row 1");

    Vector<int, 3> t{{{{3}, {3}, {1}}}};
    c.check(argmax_column(t, 0) == 0, "ties: the smallest index is returned");

    // regression: an entry above first_row is larger than every candidate
    Vector<float, 6> r{{{{0.66f}, {-0.18f}, {-9.8e-5f}, {-0.179f}, {0.152f}, {0.188f}}}};
    c.check(argmax_column(r, 0, 2, [](float a) { return std::abs(a); }) == 5,
            "rows above first_row are ignored");
}

void test_printing(test::Checker& c)
{
    Matrix<float, 2, 2> a{{{{0.5f, 2.0f}, {-1.0f, 0.25f}}}};
    std::cout << "Matrix a:\n" << a;
    c.check(true, "printing compiles and runs");
}

int main()
{
    test::Checker c("matrix");
    test_default_is_zero(c);
    test_construction_and_access(c);
    test_flat_index_is_row_major(c);
    test_write_access(c);
    test_addition_subtraction(c);
    test_products(c);
    test_vector_indexing(c);
    test_transpose(c);
    test_swap_rows(c);
    test_argmax_column(c);
    test_printing(c);
    return c.summary();
}