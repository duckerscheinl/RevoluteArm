#pragma once
#include "matrix.hpp"

namespace linalg {

/*Assumes that the triangular is called with appropriate indices. So a lower triangular 
has to be called with indices below/on the diagonal and an upper triangular with with indices above/on
the diagonal. A lower that is interpreted transposed has to be indexed like an upper triangular, etc.
diag = true: diagonal is read from M; diag = false: diagonal is implicitly 1 (not read)*/
template<typename T, std::size_t N, bool diag, bool transposed>
class TriangularView {
    const Matrix<T,N,N>& M_;
    public:
    constexpr explicit TriangularView(const Matrix<T,N,N>& M) : M_(M) {}
    TriangularView(const Matrix<T,N,N>&&) = delete;
    constexpr T operator[](std::size_t i, std::size_t j) const {
        if (!diag && i==j) return T(1); 
        return transposed ? M_[j,i] : M_[i,j];
    }
};

/* Indexed with indices below/on diagonal so only works as intended for a lower triangular or a transposed 
upper triangular.*/
template<typename T, std::size_t N, bool diag, bool transposed> 
constexpr Vector<T, N>& forward_substitution_inplace(const TriangularView<T,N,diag,transposed>& L, Vector<T,N>& b){
    for(std::size_t i = 0; i < N; i++){
        for(std::size_t j = 0; j < i; j++)
            b[i] -= L[i,j]*b[j];
        b[i] = b[i]/L[i,i];
    }
    return b;
}

/* Indexed with indices above/on diagonal so only works as intended for a upper triangular or a transposed 
lower triangular.*/
template<typename T, std::size_t N, bool diag, bool transposed> 
constexpr Vector<T, N>& backward_substitution_inplace(const TriangularView<T,N,diag,transposed>& U, Vector<T,N>& b){
    for(int i = N-1; i >= 0; i--){
        for(int j = N-1; j > i; j--)
            b[i] -= U[i,j]*b[j];
        b[i] = b[i]/U[i,i];
    }
    return b;
}

}