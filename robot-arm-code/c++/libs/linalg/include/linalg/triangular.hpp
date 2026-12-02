#pragma once
#include "matrix.hpp"

namespace linalg {

/*Assumes that the triangular is called with appropriate indices. So a lower triangular 
has to be called with indices below/on the diagonal and an upper triangular with with indices above/on
the diagonal. A lower that is interpreted transposed has to be indexed like an upper triangular, etc.
diag = true: diagonal is read from M; diag = false: diagonal is implicitly 1 (not read)*/
template<typename T, std::size_t N, bool diag, bool transposed>
struct TriangularView {
    const Matrix<T,N,N>& M;
    constexpr T operator[](std::size_t i, std::size_t j) const {
        if (!diag && i==j) return T(1); 
        return transposed ? M[j,i] : M[i,j];
    }
};

/* Indexed with indices below/on diagonal so only works as intended for a lower triangular or a transposed 
upper triangular.*/
template<typename T, std::size_t N, bool diag, bool transposed> 
constexpr Vector<T, N> forward_substitution(const TriangularView<T,N,diag,transposed>& L, const Vector<T,N>& b){
    Vector<T,N> x{b};
    for(std::size_t i = 0; i < N; i++){
        for(std::size_t j = 0; j < i; j++)
            x[i] -= L[i,j]*x[j];
        x[i] = x[i]/L[i,i];
    }
    return x;
}

/* Indexed with indices above/on diagonal so only works as intended for a upper triangular or a transposed 
lower triangular.*/
template<typename T, std::size_t N, bool diag, bool transposed> 
constexpr Vector<T, N> backward_substitution(const TriangularView<T,N,diag,transposed>& U, const Vector<T,N>& b){
    Vector<T,N> x{b};
    for(int i = N-1; i >= 0; i--){
        for(int j = N-1; j > i; j--)
            x[i] -= U[i,j]*x[j];
        x[i] = x[i]/U[i,i];
    }
    return x;
}

}