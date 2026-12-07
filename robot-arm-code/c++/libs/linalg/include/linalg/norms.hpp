#pragma once
#include "linalg/matrix.hpp"

namespace linalg {

template<typename T, std::size_t length>
constexpr T norm2(const Vector<T, length>& vec){
    T norm = 0;
    for (const auto& el : vec){
        norm += el*el;
    }
    return std::sqrt(norm);
}

template<typename T, std::size_t length>
constexpr T norm2_sq(const Vector<T, length>& vec){
    T norm = 0;
    for (const auto& el : vec){
        norm += el*el;
    }
    return norm;
}

//Technically not a matrix norm
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T norm_el(const Matrix<T,n_rows,n_cols>& M){
    T norm = 0;
    for (std::size_t i = 0; i < n_rows*n_cols; i++){
        norm += std::abs(M[i]);
    }
    return norm;
}

//Improved for cache and vectorization.
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T norm_1(const Matrix<T,n_rows,n_cols>& M){
    std::array<T, n_cols> c_norms{};
    for (std::size_t i = 0; i < n_rows; i++){
        for(std::size_t j = 0; j < n_cols; j++)
            c_norms[j] += std::abs(M[i,j]);
    }
    T norm = 0;
    for (std::size_t j = 0; j < n_cols; j++){
        if (c_norms[j] > norm) norm = c_norms[j];
    }
    return norm;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T norm_inf(const Matrix<T,n_rows,n_cols>& M){
    T norm = 0;
    for (std::size_t i = 0; i < n_rows; i++){
        T row_sum = 0;
        for(std::size_t j = 0; j < n_cols; j++)
            row_sum += std::abs(M[i,j]);
        if (row_sum > norm) norm = row_sum;
    }
    return norm;
}

}