#pragma once
#include "linalg/matrix.hpp"

template<typename T>
struct Rigid {
    linalg::Vector<T,3> pos;
    linalg::Matrix<T,3,3> ori;
};

template<typename T>
constexpr Rigid<T> operator*(const Rigid<T>& A, const Rigid<T>& B){
    Rigid<T> res;
    res.pos = A.pos+A.ori*B.pos;
    res.ori = A.ori*B.ori;
    return res;
}