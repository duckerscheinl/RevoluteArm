#pragma once
#include <concepts>
#include <array>
#include "linalg/matrix.hpp"
#include "kinematics/general.hpp"
#include "geometry/rigid.hpp"
#include "kinematics/numeric/objective.hpp"

namespace kinematics {

// return transposed jacobian. better access pattern and one less operation later.
// obviously for small matrices the access pattern is unimportant since it doesnt 
// affect cache hit rate.
template<std::floating_point T, std::size_t n_joints>
linalg::Matrix<T,n_joints,12> jacobian_t(const NumericForwardResult<T,n_joints>& fw_res){
    linalg::Matrix<T,n_joints,12> Jt;
    const linalg::Matrix<T,3,3>& ori = fw_res.tool_pose.ori;
    const linalg::Vector<T,3>& r = fw_res.tool_pose.pos;
    for(std::size_t i = 0; i < n_joints; i++){
        const linalg::Vector<T,3>& z_i = fw_res.z[i];
        for(std::size_t k = 0; k < 3; k++){
            const linalg::Vector<T,3> x_k = linalg::get_col(ori, k);
            const linalg::Vector<T,3> J_i = linalg::cross(z_i,x_k);
            const std::size_t offset = axis_offset(k);
            for(std::size_t j = 0; j < 3; j++)
                Jt[i,offset+j] = J_i[j];
        }
        const linalg::Vector<T,3>& p_i = fw_res.p[i];
        const linalg::Vector<T,3> J_i = linalg::cross(z_i,(r-p_i));
        for(std::size_t j = 0; j < 3; j++)
            Jt[i,position_offset+j] = J_i[j];
    }
    return Jt;
}

}