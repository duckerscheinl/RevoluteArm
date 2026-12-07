#pragma once
// Numerical helpers shared by the tests: tolerances, error measures, a reference determinant.

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <array>
#include <vector>
#include "linalg/matrix.hpp"
#include "linalg/norms.hpp"

namespace test {

// Rounding errors of the decompositions grow roughly with n times the machine epsilon;
// the factor leaves margin for the constant in front.
template<std::floating_point T>
constexpr T tolerance(std::size_t n, T factor = T(100))
{
    return factor * T(n) * std::numeric_limits<T>::epsilon();
}

// ||A - B||_1 / ||B||_1, the relative difference of A from the reference B
template<typename T, std::size_t R, std::size_t C>
T relative_difference(const linalg::Matrix<T, R, C>& A, const linalg::Matrix<T, R, C>& B)
{
    return linalg::norm_1(A - B) / linalg::norm_1(B);
}

// Backward error of a computed solution x of A x = b:
//   ||A x - b||_1 / (||A||_1 ||x||_1 + ||b||_1)
// It is small for a stable solver, independently of how ill-conditioned A is.
// For b = 0 (then x = 0) the scale vanishes; the residual itself must then be zero.
template<typename T, std::size_t N>
T backward_error(const linalg::Matrix<T, N, N>& A, const linalg::Vector<T, N>& x,
                 const linalg::Vector<T, N>& b)
{
    const T residual = linalg::norm_1(A * x - b);
    const T scale = linalg::norm_1(A) * linalg::norm_1(x) + linalg::norm_1(b);
    return scale > T(0) ? residual / scale : residual;
}

// Difference of two angles, wrapped to [-pi, pi]
inline double angle_diff(double a, double b)
{
    return std::remainder(a - b, 2.0 * std::numbers::pi);
}

// Copy of a matrix in double precision (e.g. for geometry checks of float results)
template<typename T, std::size_t R, std::size_t C>
linalg::Matrix<double, R, C> to_double(const linalg::Matrix<T, R, C>& M)
{
    linalg::Matrix<double, R, C> res;
    for (std::size_t i = 0; i < R * C; ++i) res[i] = static_cast<double>(M[i]);
    return res;
}

namespace detail {
inline double laplace(const std::vector<double>& M, std::size_t n)
{
    if (n == 1) return M[0];
    double det = 0.0;
    std::vector<double> minor((n - 1) * (n - 1));
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t k = 0;
        for (std::size_t i = 1; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (j != c) minor[k++] = M[i * n + j];
        det += ((c % 2 == 0) ? 1.0 : -1.0) * M[c] * laplace(minor, n - 1);
    }
    return det;
}
}  // namespace detail

// Reference determinant by Laplace expansion along the first row, in double precision.
// Independent of any decomposition; the cost is N!, so it is limited to small N.
template<typename T, std::size_t N>
    requires (N <= 8)
double det_reference(const linalg::Matrix<T, N, N>& A)
{
    std::vector<double> M(N * N);
    for (std::size_t i = 0; i < N * N; ++i) M[i] = static_cast<double>(A[i]);
    return detail::laplace(M, N);
}

// std::array angles (analytic side) -> linalg::Vector (numeric side, e.g. forward_numeric)
template<typename T, std::size_t N>
constexpr linalg::Vector<T, N> to_vector(const std::array<T, N>& a)
{
    linalg::Vector<T, N> v;                       // uninitialized: every element is written below
    for (std::size_t i = 0; i < N; ++i) v[i] = a[i];
    return v;
}

}  // namespace test