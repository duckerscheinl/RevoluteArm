// Tests for
//   bool lu_inplace(Matrix<T,N,N>& A, std::array<std::size_t,N>& swap_seq)
//   bool lu_solve_inplace(Matrix<T,N,N>& A, Vector<T,N>& b)
//
// Convention: after a successful lu_inplace, A holds L strictly below the diagonal (unit
// diagonal implied) and U on and above it. In step k, row k was swapped with row
// swap_seq[k] >= k. Replaying these swaps on the original matrix gives P A, and P A = L U.
// Both functions return false if they meet a zero pivot, i.e. if A is singular.
// After a successful lu_solve_inplace, b holds the solution x of A x = b.
//
// Checks:
//   - decomposition: relative residual ||L U - P A||_1 / ||P A||_1, |L[i,k]| <= 1, swap range
//   - solve: backward error ||A x - b||_1 / (||A||_1 ||x||_1 + ||b||_1)
//   - whenever false is returned, the matrix must really be singular; this is checked with
//     a reference determinant (Laplace expansion) that does not use the LU code at all.
// Every random sample has its own generator (seed, index), so failures can be rerun alone.

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include "linalg/matrix.hpp"
#include "linalg/norms.hpp"
#include "linalg/decomposition/lu.hpp"     // adjust to where lu_inplace / lu_solve_inplace live
#include "test_support/check.hpp"
#include "test_support/numeric.hpp"
#include "test_support/random.hpp"
using namespace linalg;

constexpr std::uint64_t seed = 42;

// A reported zero pivot must mean a singular matrix
template<typename T, std::size_t N>
void check_singular(test::Checker& c, const Matrix<T, N, N>& A, const std::string& id, const char* who)
{
    const double det = test::det_reference(A);
    c.check(std::abs(det) <= 1e-12,
            [&] { return test::format("%s: %s reported singular, but det = %g", id.c_str(), who, det); });
}

// Runs lu_inplace on a copy of A and checks the outcome. Returns the value lu_inplace returned.
template<typename T, std::size_t N>
bool check_decomposition(test::Checker& c, const Matrix<T, N, N>& A_orig, T tol, const std::string& id)
{
    Matrix<T, N, N> LU = A_orig;
    std::array<std::size_t, N> swap_seq;
    if (!lu_inplace(LU, swap_seq)) {
        check_singular(c, A_orig, id, "lu_inplace");
        return false;
    }

    bool swaps_ok = true;
    for (std::size_t k = 0; k < N; ++k) swaps_ok = swaps_ok && swap_seq[k] >= k && swap_seq[k] < N;
    if (!c.check(swaps_ok, [&] { return id + ": swap_seq entry outside k..N-1"; })) return true;

    Matrix<T, N, N> PA = A_orig;
    for (std::size_t k = 0; k < N; ++k) swap_rows(PA, k, swap_seq[k]);    // replay the swaps

    Matrix<T, N, N> L{}, U{};
    T max_multiplier = T(0);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            if (i > j) { L[i, j] = LU[i, j]; max_multiplier = std::max(max_multiplier, std::abs(LU[i, j])); }
            else       { U[i, j] = LU[i, j]; }
        }
        L[i, i] = T(1);
    }
    c.check(max_multiplier <= T(1),
            [&] { return test::format("%s: multiplier %g > 1, pivot search failed", id.c_str(), double(max_multiplier)); });

    const T err = test::relative_difference(L * U, PA);
    c.track("max relative residual", double(err));
    c.check(err <= tol, [&] { return test::format("%s: relative residual %g > %g", id.c_str(), double(err), double(tol)); });
    return true;
}

// Runs lu_solve_inplace on copies of A and b and checks A x = b. Returns the value it returned.
template<typename T, std::size_t N>
bool check_solve(test::Checker& c, const Matrix<T, N, N>& A_orig, const Vector<T, N>& b, T tol, const std::string& id)
{
    Matrix<T, N, N> A = A_orig;       // overwritten with LU
    Vector<T, N> x = b;               // overwritten with the solution
    if (!lu_solve_inplace(A, x)) {
        check_singular(c, A_orig, id, "lu_solve_inplace");
        return false;
    }
    const T err = test::backward_error(A_orig, x, b);
    c.track("max backward error", double(err));
    c.check(err <= tol, [&] { return test::format("%s: backward error %g > %g", id.c_str(), double(err), double(tol)); });
    return true;
}

// Random matrices; integer = true uses entries in {-2, ..., 2}: many exact cancellations, so
// zero pivots actually occur, and the determinant is an integer ("invertible" is unambiguous).
template<typename T, std::size_t N>
int test_random(int trials, bool integer)
{
    test::Checker c(test::format("LU %s %zux%zu %s", integer ? "integer" : "random", N, N,
                                 sizeof(T) == 4 ? "float" : "double"));
    const T tol = integer ? T(1e-12) : test::tolerance<T>(N);
    std::size_t singular = 0;
    for (int i = 0; i < trials; ++i) {
        test::Rng rng(seed + (integer ? 1 : 0), std::uint64_t(i));
        c.sample();
        const auto A = integer ? rng.integer_matrix<T, N, N>(-2, 2) : rng.matrix<T, N, N>();
        const auto b = integer ? rng.integer_matrix<T, N, 1>(-2, 2) : rng.vector<T, N>();
        const std::string id = test::format("sample %d", i);
        const bool dec = check_decomposition(c, A, tol, id);
        const bool sol = check_solve(c, A, b, tol, id);
        c.check(dec == sol, [&] { return id + ": decomposition and solve disagree on singularity"; });
        if (!dec) ++singular;
    }
    const int result = c.summary();
    std::printf("    %zu of %d matrices reported singular (confirmed by the reference determinant)\n",
                singular, trials);
    return result;
}

// Cases with known structure
int test_special()
{
    test::Checker c("LU special cases");
    using M2 = Matrix<double, 2, 2>;
    using M3 = Matrix<double, 3, 3>;
    const double tol = 1e-14;

    c.check(check_decomposition(c, M2{{{{0.0, 1.0}, {1.0, 0.0}}}}, tol, "zero at (0,0)"),
            "zero at (0,0): fails without pivoting, must succeed with it");
    c.check(check_decomposition(c, M2{{{{1e-20, 1.0}, {1.0, 1.0}}}}, tol, "tiny pivot"),
            "tiny pivot: must succeed accurately");

    // A zero appears on the diagonal only during elimination: must pivot in step 1
    const M3 late_zero{{{{1.0, 1.0, 0.0}, {1.0, 1.0, 1.0}, {0.0, 1.0, 1.0}}}};
    c.check(check_decomposition(c, late_zero, tol, "late zero"), "late zero: must pivot in step 1");

    // Permutation and anti-diagonal matrices: zero pivot candidates in most steps
    c.check(check_decomposition(c, Matrix<double, 4, 4>{{{{0, 0, 1, 0}, {1, 0, 0, 0}, {0, 0, 0, 1}, {0, 1, 0, 0}}}},
                                tol, "permutation"), "permutation matrix");
    c.check(check_decomposition(c, M3{{{{0, 0, 2}, {0, 3, 0}, {4, 0, 0}}}}, tol, "anti-diagonal"),
            "anti-diagonal matrix");

    c.check(check_decomposition(c, M3{{{{2.0, 1.0, -1.0}, {0.0, 3.0, 4.0}, {0.0, 0.0, 5.0}}}}, tol, "upper"),
            "already upper triangular");
    c.check(check_decomposition(c, Matrix<double, 1, 1>{{{{3.0}}}}, tol, "1x1"), "1x1");

    // Singular: two equal rows, and a zero column. Elimination produces an exact zero pivot
    c.check(!check_decomposition(c, M3{{{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {1.0, 2.0, 3.0}}}}, tol, "equal rows"),
            "equal rows must be reported singular");
    c.check(!check_decomposition(c, M3{{{{1.0, 0.0, 3.0}, {4.0, 0.0, 6.0}, {7.0, 0.0, 9.0}}}}, tol, "zero column"),
            "zero column must be reported singular");

    // Solve with a known solution: x = (1, 2, 3) for the late_zero matrix
    M3 A = late_zero;
    Vector<double, 3> x{{3.0, 6.0, 5.0}};                     // = late_zero * (1, 2, 3)
    const bool ok = lu_solve_inplace(A, x);
    c.check(ok && std::abs(x[0] - 1.0) < tol && std::abs(x[1] - 2.0) < tol && std::abs(x[2] - 3.0) < tol,
            [&] { return test::format("known solution (1, 2, 3): got (%g, %g, %g)", x[0], x[1], x[2]); });
    return c.summary();
}

int main()
{
    int failed = 0;
    failed += test_special();
    failed += test_random<double, 1>(100, false);
    failed += test_random<double, 2>(100, false);
    failed += test_random<double, 3>(100, false);
    failed += test_random<double, 6>(1000, false);
    failed += test_random<float, 6>(1000, false);
    failed += test_random<double, 8>(100, false);
    failed += test_random<double, 3>(10000, true);
    failed += test_random<double, 4>(10000, true);
    return failed == 0 ? 0 : 1;
}