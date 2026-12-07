#pragma once
#include "linalg/matrix.hpp"

namespace linalg {
// Dot product
template<typename T, std::size_t length>
constexpr T dot(const Vector<T, length>& u, const Vector<T, length>& v)
{
    T res = 0;
    for (std::size_t i = 0; i < length; i++)
        res += u[i] * v[i];
    return res;
}

template<typename T>
constexpr linalg::Vector<T, 3> cross(const linalg::Vector<T, 3>& a, const linalg::Vector<T, 3>& b)
{
    const T a0 = a[0], a1 = a[1], a2 = a[2];
    const T b0 = b[0], b1 = b[1], b2 = b[2];
    linalg::Vector<T, 3> c;
    c[0] = a1 * b2 - a2 * b1;
    c[1] = a2 * b0 - a0 * b2;
    c[2] = a0 * b1 - a1 * b0;
    return c;
}

// G = A A^T, the Gram matrix of the rows of A.
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_rows> gram_rows(const Matrix<T, n_rows, n_cols>& A)
{
    Matrix<T, n_rows, n_rows> G;
    for (std::size_t i = 0; i < n_rows; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            T s = T(0);
            for (std::size_t k = 0; k < n_cols; ++k)
                s += A[i, k] * A[j, k];
            G[i, j] = s;
            G[j, i] = s;                     
        }
    return G;
}

}