#pragma once
#include <cstddef>
#include "kinematics/numeric/jacobian.hpp"
#include "linalg/matrix.hpp"
#include "linalg/norms.hpp"
#include "linalg/diagonal.hpp"
#include "linalg/decomposition/cholesky.hpp"
#include "kinematics/general.hpp"
#include "kinematics/arm_geometry.hpp"
#include "kinematics/numeric/objective.hpp"

namespace kinematics {

//   Converged:         ||W e|| <= tol            target reached
//   StalledOrNan:        ||dphi|| <= step_tol      best compromise found, target not reached exactly. Or NaN.
//   MaxIterations:     neither within max_iter
//   Failed:            dls_step returned false (NaN, or lambda = 0 at a singularity)
enum class IKStatus { Converged, StalledOrNaN, MaxIterations, Failed };

template<std::floating_point T>
struct DLSOptions {
    T lambda   = T(1e-2);
    T tol      = T(1e-6);
    T step_tol = T(1e-10);
    std::size_t max_iter = 50;
};

template<std::floating_point T, std::size_t n_joints>
[[nodiscard]] bool dls_step(linalg::Vector<T,n_joints>& dphi,
                            const linalg::Vector<T,12>& dx,
                            const NumericForwardResult<T,n_joints>& fw_res,
                            const linalg::DiagonalView<T,12>& W,
                            const linalg::DiagonalView<T,n_joints>& L_sq)
{
    linalg::Matrix<T,n_joints,12> Jt = jacobian_t(fw_res);
    Jt *= W;
    linalg::Matrix<T,n_joints,n_joints> A = linalg::gram_rows(Jt);
    A += L_sq;
    dphi = Jt*dx;
    return linalg::cb_solve_inplace(A,dphi);
}

// phi is used to provide the starting point and to retrieve the result.
template<std::floating_point T, Twist tool_twist, Twist... twists>
[[nodiscard]] IKStatus dls_inplace( linalg::Vector<T, sizeof...(twists)>& phi,
                                    const Rigid<T>& target,
                                    const PoseWeights<T>& weights,
                                    const RevoluteArm<T, twists...>& arm, 
                                    const ToolLink<T,tool_twist>& tool,
                                    DLSOptions<T> options)
{
    constexpr const std::size_t n_joints = sizeof...(twists);
    const T& lambda = options.lambda;
    const T& tol = options.tol;
    const T& step_tol = options.step_tol;
    const std::size_t& max_iter = options.max_iter;

    linalg::Vector<T,12> w = weight_vector(weights);
    linalg::DiagonalView<T,12> W{w};
    linalg::Vector<T,n_joints> l_sq = linalg::ones<T,n_joints>();
    l_sq *= lambda*lambda;
    linalg::DiagonalView<T,n_joints> L_sq{l_sq};

    NumericForwardResult<T,n_joints> fw_res = forward_numeric(phi, arm, tool);
    Rigid<T>& current = fw_res.tool_pose;
    linalg::Vector<T,12> dx = pose_error(target,current,w);
    linalg::Vector<T,n_joints> dphi;
    std::size_t iter = 0;
    while(!(linalg::norm2_sq(dx) <= tol*tol) && iter++ < max_iter){
        bool success = dls_step(dphi, dx, fw_res, W, L_sq);
        if(!success) return IKStatus::Failed;
        if (!(linalg::norm2_sq(dphi) >= step_tol*step_tol)) return IKStatus::StalledOrNaN;
        phi += dphi;
        forward_numeric_inplace(fw_res, phi, arm ,tool);
        pose_error_inplace(dx,target,current,w);
    }
    if (iter == max_iter+1) return IKStatus::MaxIterations;
    return IKStatus::Converged;
}

}