#include "vpf_simulation.h"
#include "logger.h"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <iostream>
#include <tuple>

// ============================================================================
// VPFJointAngles implementation
// ============================================================================

VPFJointAngles::VPFJointAngles(const Vector& theta_angles, const Vector& phi_angles)
    : theta(theta_angles), phi(phi_angles) {
    if (theta.size() != phi.size()) {
        throw std::runtime_error("Theta and phi must have the same size");
    }
}

Vector VPFJointAngles::flatten() const {
    int n = theta.size();
    Vector result(2 * n);
    for (int i = 0; i < n; ++i) {
        result[i] = theta[i];
        result[n + i] = phi[i];
    }
    return result;
}

VPFJointAngles VPFJointAngles::from_flat(const Vector& angles_flat, int n_segments) {
    if (angles_flat.size() != 2 * n_segments) {
        throw std::runtime_error("Flattened angles vector has incorrect size");
    }

    Vector theta(n_segments);
    Vector phi(n_segments);

    for (int i = 0; i < n_segments; ++i) {
        theta[i] = angles_flat[i];
        phi[i] = angles_flat[n_segments + i];
    }

    return VPFJointAngles(theta, phi);
}

// ============================================================================
// Helper functions
// ============================================================================

Matrix create_transform_matrix(double cos_theta, double sin_theta,
                               double cos_phi, double sin_phi,
                               double segment_length) {
    // R_z * R_y * T
    // Combined transformation matrix
    Matrix transform(4, 4);

    // First row
    transform(0, 0) = cos_theta * cos_phi;
    transform(0, 1) = -sin_theta;
    transform(0, 2) = cos_theta * sin_phi;
    transform(0, 3) = cos_theta * sin_phi * segment_length;

    // Second row
    transform(1, 0) = sin_theta * cos_phi;
    transform(1, 1) = cos_theta;
    transform(1, 2) = sin_theta * sin_phi;
    transform(1, 3) = sin_theta * sin_phi * segment_length;

    // Third row
    transform(2, 0) = -sin_phi;
    transform(2, 1) = 0;
    transform(2, 2) = cos_phi;
    transform(2, 3) = cos_phi * segment_length;

    // Fourth row
    transform(3, 0) = 0;
    transform(3, 1) = 0;
    transform(3, 2) = 0;
    transform(3, 3) = 1;

    return transform;
}

Vec3 apply_transform(const Matrix& transform, const Vec3& point) {
    double x = transform(0, 0) * point.x + transform(0, 1) * point.y +
               transform(0, 2) * point.z + transform(0, 3);
    double y = transform(1, 0) * point.x + transform(1, 1) * point.y +
               transform(1, 2) * point.z + transform(1, 3);
    double z = transform(2, 0) * point.x + transform(2, 1) * point.y +
               transform(2, 2) * point.z + transform(2, 3);
    return Vec3(x, y, z);
}

// ============================================================================
// VPFController implementation
// ============================================================================

VPFController::VPFController(
    int n_segments,
    double segment_length,
    const Vec3& starting_point,
    const VPFTarget& target,
    const std::vector<std::shared_ptr<VPFObstacle>>& obstacles,
    bool stiff
)
    : n_segments(n_segments),
      segment_length(segment_length),
      starting_point(starting_point),
      target(target),
      obstacles(obstacles),
      stiff(stiff),
      k_attract(1.0),
      k_repel(1.0),
      k_tangential(0.0),
      k_damping(0.5),
      k_single_avoid(1.0),
      lambda(0.01),
      mu(0.0),
      delta_t(0.01),
      nu(0.5),
      kappa(0.0)
      
{}

// Forward kinematics implementation
std::vector<Vec3> VPFController::forward_kinematics_impl(
    const Vector& angles_flat, const int last_segment, const double last_segment_length) const {
    std::vector<Vec3> positions;
    positions.reserve(n_segments);

    // Current transformation matrix (4x4 homogeneous)
    Matrix current_transform(4, 4);
    // Initialize as identity with translation
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            current_transform(i, j) = (i == j) ? 1.0 : 0.0;
        }
    }
    current_transform(0, 3) = starting_point.x;
    current_transform(1, 3) = starting_point.y;
    current_transform(2, 3) = starting_point.z;

    for (int i = 0; i < n_segments; ++i) {
        double theta_i = angles_flat[i];
        double phi_i = angles_flat[n_segments + i];

        double cos_theta = std::cos(theta_i);
        double sin_theta = std::sin(theta_i);
        double cos_phi = std::cos(phi_i);
        double sin_phi = std::sin(phi_i);

        // Create R_z rotation matrix
        Matrix R_z(4, 4);
        R_z(0, 0) = cos_theta; R_z(0, 1) = -sin_theta; R_z(0, 2) = 0; R_z(0, 3) = 0;
        R_z(1, 0) = sin_theta; R_z(1, 1) = cos_theta;  R_z(1, 2) = 0; R_z(1, 3) = 0;
        R_z(2, 0) = 0;         R_z(2, 1) = 0;          R_z(2, 2) = 1; R_z(2, 3) = 0;
        R_z(3, 0) = 0;         R_z(3, 1) = 0;          R_z(3, 2) = 0; R_z(3, 3) = 1;

        // Create R_y rotation matrix
        Matrix R_y(4, 4);
        R_y(0, 0) = cos_phi;  R_y(0, 1) = 0; R_y(0, 2) = sin_phi; R_y(0, 3) = 0;
        R_y(1, 0) = 0;        R_y(1, 1) = 1; R_y(1, 2) = 0;       R_y(1, 3) = 0;
        R_y(2, 0) = -sin_phi; R_y(2, 1) = 0; R_y(2, 2) = cos_phi; R_y(2, 3) = 0;
        R_y(3, 0) = 0;        R_y(3, 1) = 0; R_y(3, 2) = 0;       R_y(3, 3) = 1;

        // Create translation matrix
        Matrix T(4, 4);
        T(0, 0) = 1; T(0, 1) = 0; T(0, 2) = 0; T(0, 3) = 0;
        T(1, 0) = 0; T(1, 1) = 1; T(1, 2) = 0; T(1, 3) = 0;
        T(2, 0) = 0; T(2, 1) = 0; T(2, 2) = 1; T(2, 3) = 
                (i == last_segment && last_segment_length > 0) ? last_segment_length : segment_length;
        T(3, 0) = 0; T(3, 1) = 0; T(3, 2) = 0; T(3, 3) = 1;

        // Compute DH matrix: R_z * R_y * T
        Matrix temp = R_z * R_y;
        Matrix dh_matrix = temp * T;

        // Update current transform
        current_transform = current_transform * dh_matrix;

        // Extract position from transformation matrix
        Vec3 pos(current_transform(0, 3),
                 current_transform(1, 3),
                 current_transform(2, 3));
        positions.push_back(pos);

        // If last_segment is specified and reached, break
        if (last_segment != -1 && i == last_segment) {
            break;
        }
    }

    return positions;
}

Vector VPFController::velocity_pseudoinverse(
    const Vec3& desired_velocity,
    const Vector& angles_flat,
    int link_index,
    double last_segment_length,
    bool simple_pseudoinverse
) const {
    Matrix J = compute_jacobian_for_link(angles_flat, link_index, last_segment_length);
    Vector cart_vel_vector(3);
    cart_vel_vector[0] = desired_velocity.x;
    cart_vel_vector[1] = desired_velocity.y;
    cart_vel_vector[2] = desired_velocity.z;
    if (simple_pseudoinverse) {
        // Simple damped pseudoinverse without constraints
        return pseudoinverse_damped(J, lambda) * cart_vel_vector;
    }

    Vector joint_position_diff = compute_limit_diff_impl(VPFJointAngles::from_flat(angles_flat, n_segments));
    Vector integral_curve_grad = compute_integral_curves_gradient_impl(VPFJointAngles::from_flat(angles_flat, n_segments));
    Logger::log_vector("integral_curve_grad: ", integral_curve_grad);
    Vector q_rep = compute_closest_link_repulsive_velocity_impl(angles_flat, true).first;
    Logger::log_vector("q_rep: ", q_rep);
    Vector joint_velocity = pseudoinverse_with_constraints(
        cart_vel_vector, J, lambda, mu,
        joint_position_diff, delta_t, nu, integral_curve_grad, kappa, q_rep 
    );
    return joint_velocity;
}

// Compute Jacobian for a specific link
// Returns a 3 x (2 * n_segments) matrix
Matrix VPFController::compute_jacobian_for_link(const Vector& angles_flat, const int link_index, const double last_segment_length) const {
    const double epsilon = 1e-6;
    int num_angles = 2 * n_segments;

    Matrix J(3, num_angles);

    // Get nominal end-effector position
    std::vector<Vec3> positions_nominal = forward_kinematics_impl(angles_flat, link_index, last_segment_length);
    Vec3 link_nominal = positions_nominal[link_index];

    // Compute partial derivatives numerically
    for (int j = 0; j < num_angles; ++j) {
        Vector angles_perturbed = angles_flat;
        angles_perturbed[j] += epsilon;

        std::vector<Vec3> positions_perturbed = forward_kinematics_impl(angles_perturbed, link_index, last_segment_length);
        Vec3 link_perturbed = positions_perturbed[link_index];

        // Compute derivative
        J(0, j) = (link_perturbed.x - link_nominal.x) / epsilon;
        J(1, j) = (link_perturbed.y - link_nominal.y) / epsilon;
        J(2, j) = (link_perturbed.z - link_nominal.z) / epsilon;
    }

    return J;
}

// Compute attractive velocity
std::pair<Vector, Vec3> VPFController::compute_end_effector_velocity_impl(
    const Vector& angles_flat,
    const Vec3& current_ee_velocity
) const {
    // Get end-effector position
    std::vector<Vec3> positions = forward_kinematics_impl(angles_flat);
    Vec3 end_effector_pos = positions.back();

    // Direction to target
    Vec3 direction = target.position - end_effector_pos;
    double distance = direction.norm();

    // Attractive force proportional to distance
    Vec3 attractive_force = direction * (k_attract / (distance + 1e-6));
    Vec3 repulsive_force = compute_repulsive_velocity_impl(end_effector_pos);
    // Combined desired velocity = attractive force + repulsive force
    Vec3 velocity_cartesian = attractive_force + repulsive_force;

    // Velocity damping
    Vec3 damping_force = current_ee_velocity * (-k_damping);
    velocity_cartesian = velocity_cartesian + damping_force;
    
    // Compute joint velocities
    Vector joint_velocity = velocity_pseudoinverse(
        velocity_cartesian, angles_flat, n_segments - 1
    );

    return {joint_velocity, velocity_cartesian};
}

std::pair<Vector, Vec3> VPFController::compute_closest_link_repulsive_velocity_impl(
    const Vector& angles_flat, bool simple_pseudoinverse
) const {
    // Get positions of all joints
    std::vector<Vec3> positions = forward_kinematics_impl(angles_flat);
    int closest_segment = -1;
    double closest_t = 0.0;
    double min_distance = std::numeric_limits<double>::max();
    Vec3 closest_point_on_segment;
    Vec3 repulsive_velocity_cartesian(0, 0, 0);

    for (const auto& obstacle : obstacles) {
        // For each segment (line between consecutive joints)
        for (int i = 1; i < n_segments; ++i) {
            Vec3 seg_start = (i == 0) ? starting_point : positions[i - 1];
            Vec3 seg_end = positions[i];

            // Compute distance from obstacle to segment
            auto [closest_pt_on_segment, closest_pt_on_obstacle] = obstacle->closest_points_to_segment(seg_start, seg_end);
            
            auto distance = (closest_pt_on_segment - closest_pt_on_obstacle).norm();
            auto t = ((closest_pt_on_segment - seg_start).norm()) / ((seg_end - seg_start).norm() + 1e-12);

            // If this is the closest so far
            if (distance < min_distance) {
                min_distance = distance;
                closest_segment = i;
                closest_t = t;
                closest_point_on_segment = closest_pt_on_segment;

                // Compute repulsive force using obstacle's method
                repulsive_velocity_cartesian = obstacle->repulsive_force(closest_pt_on_segment, k_repel);
            }
        }
    }

    if (closest_segment != -1) {
        // Compute joint velocities
        Vector joint_velocity = velocity_pseudoinverse(
            repulsive_velocity_cartesian, angles_flat, closest_segment, closest_t * segment_length, simple_pseudoinverse
        );

        return {joint_velocity, repulsive_velocity_cartesian};
    } else {
        // No repulsive effect
        Vector zero_velocity(2 * n_segments);
        return {zero_velocity, Vec3(0, 0, 0)};
    }
}

Vec3 VPFController::compute_repulsive_velocity_impl(
    const Vec3& point
) const {
    Vec3 total_velocity_cartesian(0, 0, 0);

    for (const auto& obstacle : obstacles) {
        // Compute repulsive force
        Vec3 repulsive_force = obstacle->repulsive_force(point, k_repel);

        // Compute tangential field
        Vec3 tangential_force = obstacle->tangential_field(point, target.position, k_tangential);

        // Add both forces
        total_velocity_cartesian = total_velocity_cartesian + repulsive_force + tangential_force;
    }

    return total_velocity_cartesian;
}

Vector VPFController::compute_limit_diff_impl(
    const VPFJointAngles& angles
) const {
    Vector limit_joint_velocity(2 * n_segments);

    // Log limits configuration
    std::ostringstream limits_info;
    limits_info << "thetaLimits.size()=" << angles.thetaLimits.size()
                << ", theta.size()=" << angles.theta.size()
                << ", phiLimits.size()=" << angles.phiLimits.size()
                << ", phi.size()=" << angles.phi.size();
    Logger::log(limits_info.str());
    // print theta and phi angles
    Logger::log_vector("Theta angles", angles.theta);
    Logger::log_vector("Phi angles", angles.phi);

    if ( angles.thetaLimits.size() == angles.theta.size() ){
        for (int i = 0; i < n_segments; ++i) {
            double theta_i = angles.theta[i];
            double middle = (angles.thetaLimits[i].first + angles.thetaLimits[i].second) / 2.0;
            double range = (angles.thetaLimits[i].second - angles.thetaLimits[i].first) / 2.0;
            double distance_from_middle = theta_i - middle;
            double limit_velocity = distance_from_middle * std::abs(distance_from_middle) / (range * range + 1e-6);
            limit_joint_velocity[i] = limit_velocity;
        }
    }
    if ( angles.phiLimits.size() == angles.phi.size() ){
        for (int i = 0; i < n_segments; ++i) {
            double phi_i = angles.phi[i];
            double middle = (angles.phiLimits[i].first + angles.phiLimits[i].second) / 2.0;
            double range = (angles.phiLimits[i].second - angles.phiLimits[i].first) / 2.0;
            double distance_from_middle = phi_i - middle;
            double limit_velocity = distance_from_middle * std::abs(distance_from_middle) / (range * range + 1e-6);
            limit_joint_velocity[n_segments + i] = limit_velocity;
        }
    }

    return limit_joint_velocity;
}

// Public methods

Vec3 VPFController::compute_ee_velocity_from_joint_velocities(
    const VPFJointAngles& angles,
    const Vector& joint_velocities
) const {
    Vector angles_flat = angles.flatten();

    // Compute Jacobian for end-effector
    Matrix J_end = compute_jacobian_for_link(angles_flat, n_segments - 1);

    // ee_velocity = J * joint_velocities
    Vector ee_vel_vector = J_end * joint_velocities;

    return Vec3(ee_vel_vector[0], ee_vel_vector[1], ee_vel_vector[2]);
}


std::pair<Vector, Vec3> VPFController::compute_total_velocity(
    const VPFJointAngles& angles,
    const Vec3& current_ee_velocity
) const {
    Vector angles_flat = angles.flatten();

    // Compute attractive velocity
    auto [attract_joint_vel, attract_cart_vel] = compute_end_effector_velocity_impl(angles_flat, current_ee_velocity);

    // Compute repulsive velocity
    auto [repel_joint_vel, repel_cart_vel] = compute_closest_link_repulsive_velocity_impl(angles_flat);
    repel_joint_vel = repel_joint_vel * k_single_avoid;
 
    // Log all velocity components
    Logger::log_vector("attract_joint_vel", attract_joint_vel);
    Logger::log_vector("repel_joint_vel", repel_joint_vel);

    // Combine joint velocities
    Vector total_joint_vel(2 * n_segments);
    for (int i = 0; i < 2 * n_segments; ++i) {
        total_joint_vel[i] = attract_joint_vel[i] + repel_joint_vel[i];
    }

    Logger::log_vector("total_joint_vel", total_joint_vel);

    // Combine cartesian velocities
    Vec3 total_cart_vel = attract_cart_vel + repel_cart_vel;

    return {total_joint_vel, total_cart_vel};
}

double VPFController::get_min_obstacle_distance(const VPFJointAngles& angles) const {
    std::vector<Vec3> positions = forward_kinematics_impl(angles.flatten());
    double min_distance = std::numeric_limits<double>::max();

    for (const auto& obstacle : obstacles) {
        for (int i = 0; i <= n_segments; ++i) {
            Vec3 seg_start = (i == 0) ? starting_point : positions[i - 1];
            Vec3 seg_end = positions[i];

            auto [closest_pt_on_segment, closest_pt_on_obstacle] =
                obstacle->closest_points_to_segment(seg_start, seg_end);
            double distance = (closest_pt_on_segment - closest_pt_on_obstacle).norm();
            if (distance < min_distance) {
                min_distance = distance;
            }
        }
    }
    return min_distance;
}