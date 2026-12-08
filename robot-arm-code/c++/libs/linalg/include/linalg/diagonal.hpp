#pragma once
#include <cstddef>
#include "matrix.hpp"

namespace linalg {

    template<typename T, std::size_t N>
    class DiagonalView {
        const Vector<T,N>& D_;
        public:
        constexpr explicit DiagonalView(const Vector<T,N>& d): D_(d) {}
        DiagonalView(const Vector<T,N>&&) = delete;
        constexpr T operator[](std::size_t i) const {return D_[i];}
    };

    template<typename T, std::size_t N>
    constexpr Matrix<T,N,N>& operator+=(Matrix<T,N,N>& M, const DiagonalView<T,N>& D){
        for (std::size_t i = 0; i < N; i++)
            M[i,i] += D[i];
        return M;
    }

    // Code duplication (not using +=) is a deliberate design choice here:
    // Explanations one can find in the documentation (robot-arm-doc/design/add-like_bench.md).
    template<typename T, std::size_t N>
    constexpr Matrix<T,N,N> operator+(const Matrix<T,N,N>& M, const DiagonalView<T,N>& D){
        Matrix<T,N,N> res;
        for (std::size_t i = 0; i < N; i++)
            res[i,i] = M[i,i]+D[i];
        return res;
    }

    template<typename T, std::size_t N>
    constexpr Matrix<T,N,N> operator+(const DiagonalView<T,N>& D, const Matrix<T,N,N>& M){
        return M + D;
    }

    template<typename T, std::size_t n_rows, std::size_t n_cols>
    constexpr Matrix<T,n_rows,n_cols>& operator*=(Matrix<T,n_rows,n_cols>& M, const DiagonalView<T,n_cols>& D){
        for(std::size_t i = 0; i < n_rows; i++){
            for(std::size_t j = 0; j < n_cols; j++)
                M[i,j] *= D[j];
        }
        return M;
    }

    template<typename T, std::size_t n_rows, std::size_t n_cols>
    constexpr Matrix<T,n_rows,n_cols> operator*(const Matrix<T,n_rows,n_cols>& M, const DiagonalView<T,n_cols>& D){
        Matrix<T,n_rows,n_cols> res;
        for(std::size_t i = 0; i < n_rows; i++){
            for(std::size_t j = 0; j < n_cols; j++)
                res[i,j] = M[i,j]*D[j];
        }
        return res;
    }

    // Should be used instead of M = D*M;
    // Avoids copy at assignment.
    template<typename T, std::size_t n_rows, std::size_t n_cols>
    constexpr Matrix<T,n_rows,n_cols>& scale_rows(Matrix<T,n_rows,n_cols>& M, const DiagonalView<T,n_rows>& D){
        for(std::size_t i = 0; i < n_rows; i++){
            const T weight = D[i];
            for(std::size_t j = 0; j < n_cols; j++)
                M[i,j] *= weight;
        }
        return M;
    }

    template<typename T, std::size_t n_rows, std::size_t n_cols>
    constexpr Matrix<T,n_rows,n_cols> operator*(const DiagonalView<T,n_rows>& D, const Matrix<T,n_rows,n_cols>& M){
        Matrix<T,n_rows,n_cols> res;
        for (std::size_t i = 0; i < n_rows; i++){
            const T weight = D[i];
            for (std::size_t j = 0; j < n_cols; j++)
                res[i,j] = weight * M[i,j];
        }
        return res;
    }

} // namespace linalg