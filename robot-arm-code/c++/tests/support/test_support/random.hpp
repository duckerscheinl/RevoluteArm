#pragma once
// Random input generation for the tests.
//
// Every sample gets its own generator, seeded from (seed, sample index):
//   for (int i = 0; i < n; ++i) { test::Rng rng(seed, i); ... }
// so a failing sample can be reproduced on its own from the index printed in the failure message.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include "linalg/matrix.hpp"

namespace test {

class Rng {
    std::mt19937_64 gen_;

    static std::mt19937_64 make(std::uint64_t seed, std::uint64_t index)
    {
        std::seed_seq seq{std::uint32_t(seed), std::uint32_t(seed >> 32),
                          std::uint32_t(index), std::uint32_t(index >> 32)};
        return std::mt19937_64(seq);
    }

public:
    explicit Rng(std::uint64_t seed, std::uint64_t index = 0) : gen_(make(seed, index)) {}

    // uniform in [a, b)
    template<std::floating_point T = double>
    T uniform(T a = T(0), T b = T(1)) { return std::uniform_real_distribution<T>(a, b)(gen_); }

    // uniform integer in [lo, hi]
    int integer(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(gen_); }

    // uniform index in [0, n)
    std::size_t index(std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(gen_); }

    // true with probability p
    bool chance(double p) { return uniform<double>() < p; }

    // uniform angle in [-pi, pi)
    template<std::floating_point T = double>
    T angle() { return T(uniform<double>(-std::numbers::pi, std::numbers::pi)); }

    // n independent angles
    template<std::floating_point T, std::size_t n>
    std::array<T, n> angles()
    {
        std::array<T, n> a;
        for (auto& x : a) x = angle<T>();
        return a;
    }

    // 0 with probability p_zero, otherwise uniform in [0, max): offsets that are often absent
    template<std::floating_point T>
    T sometimes_zero(T max, double p_zero = 0.5) { return chance(p_zero) ? T(0) : max * uniform<T>(); }

    // matrix / vector with entries uniform in [a, b)
    template<typename T, std::size_t R, std::size_t C>
    linalg::Matrix<T, R, C> matrix(T a = T(-1), T b = T(1))
    {
        linalg::Matrix<T, R, C> M;
        for (auto& el : M) el = uniform<T>(a, b);
        return M;
    }
    template<typename T, std::size_t n>
    linalg::Vector<T, n> vector(T a = T(-1), T b = T(1)) { return matrix<T, n, 1>(a, b); }

    // matrix with integer entries in [lo, hi], stored as T: many exact cancellations
    template<typename T, std::size_t R, std::size_t C>
    linalg::Matrix<T, R, C> integer_matrix(int lo, int hi)
    {
        linalg::Matrix<T, R, C> M;
        for (auto& el : M) el = T(integer(lo, hi));
        return M;
    }

    // symmetric positive definite: B^T B + n 1 with B uniform in [-1, 1).
    // B^T B is positive semidefinite, the shift makes every eigenvalue at least n,
    // so the matrix is also well conditioned.
    template<typename T, std::size_t n>
    linalg::Matrix<T, n, n> spd()
    {
        const auto B = matrix<T, n, n>();
        auto A = linalg::transpose(B) * B;
        for (std::size_t i = 0; i < n; ++i) A[i, i] += T(n);
        return A;
    }
};

}  // namespace test
