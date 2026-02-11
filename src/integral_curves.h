#ifndef INTEGRAL_CURVES_H
#define INTEGRAL_CURVES_H

#include "vpf_simulation.h"
#include "vpf_obstacles.h"
#include <vector>
#include <memory>

// Dot product of two Vec3
inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Compute the VPF field at a given point:
//   F(x) = attractive(x, target) + sum_obstacles(repulsive + tangential)
Vec3 compute_vpf_field(
    const Vec3& point,
    const Vec3& target,
    const std::vector<std::shared_ptr<VPFObstacle>>& obstacles,
    double k_attract,
    double k_repel,
    double k_tangential
);

// Cost function c(q) = n - sum_{i=1}^{n} (<E^n_i(q), F^n_{E^m_i(q)}>)^2
//
// Measures how much the arm segments deviate from being parallel to the
// VPF field F. Returns 0 when all segments are parallel, n when all are
// perpendicular.
//
// Parameters:
//   controller - provides forward kinematics (get_positions, get_starting_point,
//                get_n_segments) and field parameters (k_attract, k_repel, k_tangential)
//   angles     - current joint configuration q
//   target     - goal position
//   obstacles  - list of obstacles for repulsive/tangential fields
double curve_cost_function(
    const VPFController& controller,
    const VPFJointAngles& angles,
    const Vec3& target,
    const std::vector<std::shared_ptr<VPFObstacle>>& obstacles
);

// Numerical gradient of the cost function with respect to the flattened
// joint angles vector [theta_0, ..., theta_{n-1}, phi_0, ..., phi_{n-1}].
// Uses central differences.
Vector curve_cost_gradient(
    const VPFController& controller,
    const VPFJointAngles& angles,
    const Vec3& target,
    const std::vector<std::shared_ptr<VPFObstacle>>& obstacles,
    double epsilon = 1e-6
);

#endif // INTEGRAL_CURVES_H
