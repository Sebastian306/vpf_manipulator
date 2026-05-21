#ifndef VPF_SIMULATION_H
#define VPF_SIMULATION_H

#include "math_functions.h"
#include "vpf_obstacles.h"
#include <vector>
#include <utility>
#include <memory>

// Structure representing a target position
struct VPFTarget {
    Vec3 position;

    VPFTarget(const Vec3& pos) : position(pos) {}
    VPFTarget(double x, double y, double z) : position(x, y, z) {}

    void set_position(const Vec3& pos) { position = pos; }
    void set_position(double x, double y, double z) { position = Vec3(x, y, z); }
};

// Structure representing joint angles
struct VPFJointAngles {
    Vector theta;  // Rotation angles
    Vector phi;    // Bending angles
    
    std::vector<std::pair<double, double>> thetaLimits; // (min, max) for each theta
    std::vector<std::pair<double, double>> phiLimits;   // (min, max) for each phi

    VPFJointAngles(int n_segments) : theta(n_segments), phi(n_segments) {}
    VPFJointAngles(const Vector& theta_angles, const Vector& phi_angles);

    // Flatten angles into a single vector [theta..., phi...]
    Vector flatten() const;

    // Create from flattened vector
    static VPFJointAngles from_flat(const Vector& angles_flat, int n_segments);
};

// Main VPF Controller class
class VPFController {
private:
    int n_segments;
    double segment_length;
    Vec3 starting_point;
    VPFTarget target;
    std::vector<std::shared_ptr<VPFObstacle>> obstacles;
    bool stiff;

    // Control parameters
    double k_attract;
    double k_repel;
    double k_tangential;
    double k_damping;
    double k_single_avoid;
    double lambda;
    double mu;
    double delta_t;
    double nu;
    double kappa;

    // Private implementation methods
    std::vector<Vec3> forward_kinematics_impl(
        const Vector& angles_flat, 
        const int last_segment = -1,
        const double last_segment_length = 0
    ) const;
    Matrix compute_jacobian_for_link(
        const Vector& angles_flat, 
        const int link_index,
        const double last_segment_length = 0
    ) const;
    std::pair<Vector, Vec3> compute_end_effector_velocity_impl(
        const Vector& angles_flat,
        const Vec3& current_ee_velocity
    ) const;
    std::pair<Vector, Vec3> compute_closest_link_repulsive_velocity_impl(
        const Vector& angles_flat,
        bool simple_pseudoinverse = false
    ) const;
    Vec3 compute_repulsive_velocity_impl(
        const Vec3& point
    ) const;
    Vector compute_limit_diff_impl(
        const VPFJointAngles& angles
    ) const;
    Vector compute_integral_curves_gradient_impl(
        const VPFJointAngles& angles
    ) const;
    Vector velocity_pseudoinverse(
        const Vec3& desired_velocity,
        const Vector& angles_flat,
        int link_index,
        double last_segment_length = 0,
        bool simple_pseudoinverse = false
    ) const;

public:
    VPFController(
        int n_segments,
        double segment_length,
        const Vec3& starting_point,
        const VPFTarget& target,
        const std::vector<std::shared_ptr<VPFObstacle>>& obstacles = {},
        bool stiff = true
    );

    // Setters for control parameters
    void set_k_attract(double k) { k_attract = k; }
    void set_k_repel(double k) { k_repel = k; }
    void set_k_tangential(double k) { k_tangential = k; }
    void set_k_damping(double k) { k_damping = k; }
    void set_k_single_avoid(double k) { k_single_avoid = k; }
    void set_lambda(double l) { lambda = l; }
    void set_mu(double m) { mu = m; }
    void set_delta_t(double dt) { delta_t = dt; }
    void set_nu(double n) { nu = n; }
    void set_kappa(double k) { kappa = k; }

    // Getters for control parameters
    double get_k_attract() const { return k_attract; }
    double get_k_repel() const { return k_repel; }
    double get_k_tangential() const { return k_tangential; }
    double get_k_damping() const { return k_damping; }
    double get_k_single_avoid() const { return k_single_avoid; }
    double get_lambda() const { return lambda; }
    double get_mu() const { return mu; }
    double get_delta_t() const { return delta_t; }
    double get_nu() const { return nu; }
    double get_kappa() const { return kappa; }

    // Main control function
    // Returns: (joint_velocities, cartesian_velocity)
    std::pair<Vector, Vec3> compute_total_velocity(
        const VPFJointAngles& angles,
        const Vec3& current_ee_velocity
    ) const;

    // Get positions of all segments (for visualization)
    std::vector<Vec3> get_positions(const VPFJointAngles& angles) const {
        return forward_kinematics_impl(angles.flatten());
    }

    // Compute end-effector velocity from joint velocities
    Vec3 compute_ee_velocity_from_joint_velocities(
        const VPFJointAngles& angles,
        const Vector& joint_velocities
    ) const;

    // Update target position
    void set_target_position(const Vec3& position) { target.set_position(position); }
    void set_target_position(double x, double y, double z) { target.set_position(x, y, z); }

    // Get target position
    Vec3 get_target_position() const { return target.position; }

    // Get number of segments
    int get_n_segments() const { return n_segments; }

    // Get segment length
    double get_segment_length() const { return segment_length; }

    // Get starting point
    Vec3 get_starting_point() const { return starting_point; }

    // Get minimum distance from any arm segment to any obstacle
    double get_min_obstacle_distance(const VPFJointAngles& angles) const;
};

// Helper function to create transformation matrix
Matrix create_transform_matrix(double cos_theta, double sin_theta,
                               double cos_phi, double sin_phi,
                               double segment_length);

// Helper function to apply transformation
Vec3 apply_transform(const Matrix& transform, const Vec3& point);

#endif // VPF_SIMULATION_H
