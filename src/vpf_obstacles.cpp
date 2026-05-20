#include "vpf_obstacles.h"
#include <cmath>
#include <algorithm>

Vec3 closest_point_on_segment(const Vec3& p, const Vec3& seg_start, const Vec3& seg_end) {
    Vec3 seg_vec = seg_end - seg_start;
    Vec3 to_p = p - seg_start;

    double seg_length_sq = seg_vec.x * seg_vec.x + seg_vec.y * seg_vec.y + seg_vec.z * seg_vec.z;

    if (seg_length_sq < 1e-12) {
        return seg_start; // Degenerate segment
    }

    double t = (to_p.x * seg_vec.x + to_p.y * seg_vec.y + to_p.z * seg_vec.z) / seg_length_sq;
    t = std::max(0.0, std::min(1.0, t));

    return Vec3(
        seg_start.x + t * seg_vec.x,
        seg_start.y + t * seg_vec.y,
        seg_start.z + t * seg_vec.z
    );
}

double clamp(double value, double min_val, double max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

Vec3 compute_repulsive_force_helper(const Vec3& point, const Vec3& closest_pt_on_obstacle, double k_repel) {
    Vec3 repulsive_direction = point - closest_pt_on_obstacle;
    double distance = repulsive_direction.norm();

    if (distance > 1e-6) {
        repulsive_direction = repulsive_direction * (1.0 / distance);
        // Repulsive force inversely proportional to distance squared
        return repulsive_direction * (k_repel / (distance * distance + 1e-6));
    }

    return Vec3(0, 0, 0);
}

std::vector<Vec3> generate_box_corners(const Vec3& box_min, const Vec3& box_max) {
    std::vector<Vec3> corners;
    corners.reserve(8);
    for (int dx = 0; dx <= 1; ++dx) {
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dz = 0; dz <= 1; ++dz) {
                corners.emplace_back(
                    dx ? box_max.x : box_min.x,
                    dy ? box_max.y : box_min.y,
                    dz ? box_max.z : box_min.z
                );
            }
        }
    }
    return corners;
}

std::tuple<Vec3, Vec3> VPFSphereObstacle::closest_points_to_segment(const Vec3& seg_start, const Vec3& seg_end) const {
    Vec3 closest_pt_on_segment = closest_point_on_segment(position, seg_start, seg_end);
    Vec3 dir = closest_pt_on_segment - position;
    double dist = dir.norm() - radius;

    Vec3 closest_pt_on_sphere;
    if (dist > 1e-6) {
        dir = dir * (1.0 / dir.norm());
        closest_pt_on_sphere = position + dir * radius;
    } else {
        return {closest_pt_on_segment, closest_pt_on_segment};
    }

    return {closest_pt_on_segment, closest_pt_on_sphere};
}

Vec3 VPFSphereObstacle::closest_point(const Vec3& point) const {
    Vec3 dir = point - position;
    double dist = dir.norm();
    if (dist < 1e-6) {
        return Vec3(position.x + radius, position.y, position.z);
    } else {
        dir = dir * (1.0 / dist);
        return position + dir * radius;
    }
}

Vec3 VPFSphereObstacle::repulsive_force(const Vec3& point, double k_repel) const {
    Vec3 closest_pt_on_obstacle = closest_point(point);
    return compute_repulsive_force_helper(point, closest_pt_on_obstacle, k_repel);
}

Vec3 VPFSphereObstacle::tangential_field(const Vec3& point, const Vec3& goal, double k_tang) const {
    // Transform to coordinate system centered at sphere center
    Vec3 relative_pos = point - position;
    double R = relative_pos.norm();

    if (R < 1e-6) {
        return Vec3(0, 0, 0); // Inside the sphere
    }

    // Direction to goal (in global coordinate system)
    Vec3 to_goal = goal - position;
    double to_goal_norm = to_goal.norm();

    if (to_goal_norm < 1e-6) {
        return Vec3(0, 0, 0); // Goal inside the sphere
    }

    // Normalize direction to goal
    to_goal = to_goal * (1.0 / to_goal_norm);

    // Create coordinate system with Z axis pointing OPPOSITE to goal
    // (because the south pole w_S is in the direction of the goal and should have Z = -R)
    Vec3 z_axis = to_goal * (-1.0);

    // Choose any vector perpendicular to z_axis as x_axis
    Vec3 x_axis;
    if (std::abs(z_axis.x) < 0.9) {
        x_axis = Vec3(1, 0, 0).cross(z_axis);
    } else {
        x_axis = Vec3(0, 1, 0).cross(z_axis);
    }
    double x_axis_norm = x_axis.norm();
    if (x_axis_norm < 1e-6) {
        return Vec3(0, 0, 0);
    }
    x_axis = x_axis * (1.0 / x_axis_norm);

    // y_axis = z_axis × x_axis
    Vec3 y_axis = z_axis.cross(x_axis);

    // Transform relative_pos to local coordinate system (dot product = projection)
    double X = relative_pos.x * x_axis.x + relative_pos.y * x_axis.y + relative_pos.z * x_axis.z;
    double Y = relative_pos.x * y_axis.x + relative_pos.y * y_axis.y + relative_pos.z * y_axis.z;
    double Z = relative_pos.x * z_axis.x + relative_pos.y * z_axis.y + relative_pos.z * z_axis.z;

    // Apply tangential field formulas
    // w_X = (2 R X (R-Z) (R^2-X^2-Y^2-2 R Z+Z^2))/(Sqrt[(R^2 (X^2+Y^2))/(R-Z)^2] (R^2+X^2+Y^2-2 R Z+Z^2)^2)
    // w_Y = (2 R Y (R-Z) (R^2-X^2-Y^2-2 R Z+Z^2))/(Sqrt[(R^2 (X^2+Y^2))/(R-Z)^2] (R^2+X^2+Y^2-2 R Z+Z^2)^2)
    // w_Z = (4 Sqrt[(R^2 (X^2+Y^2))/(R-Z)^2] (R-Z)^4)/(R (R^2+X^2+Y^2-2 R Z+Z^2)^2)

    double X2 = X * X;
    double Y2 = Y * Y;
    double Z2 = Z * Z;
    double R2 = R * R;
    double rho2 = X2 + Y2; // X^2 + Y^2

    // Check if we are at the north pole (Z /approx R)
    if (std::abs(Z - R) < 1e-6) {
        return Vec3(0, 0, 0); // North pole - field undefined
    }

    double R_minus_Z = R - Z;
    double numerator_term = R2 - X2 - Y2 - 2*R*Z + Z2; // R^2 - X^2 - Y^2 - 2RZ + Z^2
    double denominator_term = R2 + X2 + Y2 - 2*R*Z + Z2; // R^2 + X^2 + Y^2 - 2RZ + Z^2
    double denominator_term2 = denominator_term * denominator_term;

    // Check division by zero
    if (denominator_term2 < 1e-12) {
        return Vec3(0, 0, 0);
    }

    // sqrt_term = Sqrt[(R^2 (X^2+Y^2))/(R-Z)^2]
    double sqrt_term = (R * std::sqrt(rho2)) / std::abs(R_minus_Z);

    if (sqrt_term < 1e-12) {
        return Vec3(0, 0, 0); // On Z axis (X=Y=0)
    }

    double w_X = -(2 * R * X * R_minus_Z * numerator_term) / (sqrt_term * denominator_term2);
    double w_Y = -(2 * R * Y * R_minus_Z * numerator_term) / (sqrt_term * denominator_term2);
    double w_Z = -(4 * sqrt_term * R_minus_Z * R_minus_Z * R_minus_Z * R_minus_Z) / (R * denominator_term2);

    // Transform result back to global coordinate system
    Vec3 result(
        x_axis.x * w_X + y_axis.x * w_Y + z_axis.x * w_Z,
        x_axis.y * w_X + y_axis.y * w_Y + z_axis.y * w_Z,
        x_axis.z * w_X + y_axis.z * w_Y + z_axis.z * w_Z
    );

    return result * (k_tang / (R + 1e-10));
}

Vec3 VPFBoxObstacle::closest_point(const Vec3& point) const {
    return Vec3(
        clamp(point.x, min_corner.x, max_corner.x),
        clamp(point.y, min_corner.y, max_corner.y),
        clamp(point.z, min_corner.z, max_corner.z)
    );
}

Vec3 VPFBoxObstacle::repulsive_force(const Vec3& point, double k_repel) const {
    Vec3 closest_pt_on_obstacle = closest_point(point);
    return compute_repulsive_force_helper(point, closest_pt_on_obstacle, k_repel);
}

Vec3 VPFBoxObstacle::tangential_field(const Vec3& point, const Vec3& goal, double k_tang) const {
    // Pole tangencjalne dla boxa nie jest zdefiniowane
    return Vec3(0, 0, 0);
}

std::tuple<Vec3, Vec3> VPFBoxObstacle::closest_points_to_segment(const Vec3& seg_start, const Vec3& seg_end) const {
    // One of the closest points is alvays edge point on segment or edge point on box
    Vec3 closest_pt_on_segment, closest_pt_on_box;
    double min_distance = std::numeric_limits<double>::max();

    // Check all box corners
    auto box_corners = generate_box_corners(min_corner, max_corner);
    for (const auto& corner : box_corners) {
        Vec3 pt_on_segment = closest_point_on_segment(corner, seg_start, seg_end);
        double distance = (pt_on_segment - corner).norm();
        if (distance < min_distance) {
            min_distance = distance;
            closest_pt_on_segment = pt_on_segment;
            closest_pt_on_box = corner;
        }
    }

    // Check segment endpoints
    for (const auto& seg_pt : {seg_start, seg_end}) {
        Vec3 pt_on_box = closest_point(seg_pt);
        double distance = (pt_on_box - seg_pt).norm();
        if (distance < min_distance) {
            min_distance = distance;
            closest_pt_on_segment = seg_pt;
            closest_pt_on_box = pt_on_box;
        }
    }

    return {closest_pt_on_segment, closest_pt_on_box};
}
