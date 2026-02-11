#include "integral_curves.h"
#include <cmath>
#include <limits>

Vec3 compute_vpf_field(
    const Vec3& point,
    const Vec3& target,
    const std::vector<std::shared_ptr<VPFObstacle>>& obstacles,
    double k_attract,
    double k_repel,
    double k_tangential
) {
    // Attractive field: direction toward target
    Vec3 direction = target - point;
    double distance = direction.norm();
    Vec3 field = direction * (k_attract / (distance + 1e-6));

    // Repulsive and tangential fields from each obstacle
    for (const auto& obstacle : obstacles) {
        field = field + obstacle->repulsive_force(point, k_repel);
        field = field + obstacle->tangential_field(point, target, k_tangential);
    }

    return field;
}

double curve_cost_function(
    const VPFController& controller,
    const VPFJointAngles& angles,
    const Vec3& target,
    const std::vector<std::shared_ptr<VPFObstacle>>& obstacles
) {
    int n = controller.get_n_segments();
    Vec3 start = controller.get_starting_point();
    double k_attract = controller.get_k_attract();
    double k_repel = controller.get_k_repel();
    double k_tangential = controller.get_k_tangential();

    // E_0 = starting_point, E_i = positions[i-1]
    std::vector<Vec3> positions = controller.get_positions(angles);

    double sum = 0.0;

    for (int i = 0; i < n; ++i) {
        // Segment i+1 (1-indexed): from E_i to E_{i+1}
        Vec3 E_prev = (i == 0) ? start : positions[i - 1];
        Vec3 E_curr = positions[i];

        // Midpoint E^m_i
        Vec3 midpoint = (E_prev + E_curr) * 0.5;

        // Segment direction E^n_i (normalized)
        Vec3 seg_dir = E_curr - E_prev;
        double seg_len = seg_dir.norm();
        if (seg_len < 1e-12) continue;
        Vec3 seg_dir_n = seg_dir * (1.0 / seg_len);

        // Field at midpoint, normalized
        Vec3 F = compute_vpf_field(midpoint, target, obstacles,
                                   k_attract, k_repel, k_tangential);
        double F_norm = F.norm();
        if (F_norm < 1e-12) continue;
        Vec3 F_n = F * (1.0 / F_norm);

        // <E^n_i, F^n>^2
        double d = dot(seg_dir_n, F_n);
        sum += d * d;
    }

    return (double)n - sum;
}

Vector curve_cost_gradient(
    const VPFController& controller,
    const VPFJointAngles& angles,
    const Vec3& target,
    const std::vector<std::shared_ptr<VPFObstacle>>& obstacles,
    double epsilon
) {
    int n = controller.get_n_segments();
    int dim = 2 * n;
    Vector angles_flat = angles.flatten();
    Vector grad(dim);

    for (int j = 0; j < dim; ++j) {
        // q + epsilon * e_j
        Vector q_plus = angles_flat;
        q_plus[j] += epsilon;
        VPFJointAngles angles_plus = VPFJointAngles::from_flat(q_plus, n);

        // q - epsilon * e_j
        Vector q_minus = angles_flat;
        q_minus[j] -= epsilon;
        VPFJointAngles angles_minus = VPFJointAngles::from_flat(q_minus, n);

        double c_plus = curve_cost_function(controller, angles_plus, target, obstacles);
        double c_minus = curve_cost_function(controller, angles_minus, target, obstacles);

        grad[j] = (c_plus - c_minus) / (2.0 * epsilon);
    }

    return grad;
}

Vector VPFController::compute_integral_curves_velocity_impl(
    const VPFJointAngles& angles
) const {
    // Compute -k_curve * gradient(cost)
    Vector grad = curve_cost_gradient(*this, angles, target.position, obstacles);
    Vector curve_joint_velocity = grad * (-k_curve);

    // Project onto null space of end-effector Jacobian: N = I - J_pinv * J
    Vector angles_flat = angles.flatten();
    Matrix J_end = compute_jacobian_for_link(angles_flat, n_segments - 1);
    Matrix J_pinv = pseudoinverse_damped(J_end);
    Matrix null_space_projector = Matrix::identity(2 * n_segments) - J_pinv * J_end;

    return null_space_projector * curve_joint_velocity;
}
