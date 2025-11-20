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

Vec3 closest_point_on_box(const Vec3& p, const Vec3& box_min, const Vec3& box_max) {
    return Vec3(
        clamp(p.x, box_min.x, box_max.x),
        clamp(p.y, box_min.y, box_max.y),
        clamp(p.z, box_min.z, box_max.z)
    );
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
        Vec3 pt_on_box = closest_point_on_box(seg_pt, min_corner, max_corner);
        double distance = (pt_on_box - seg_pt).norm();
        if (distance < min_distance) {
            min_distance = distance;
            closest_pt_on_segment = seg_pt;
            closest_pt_on_box = pt_on_box;
        }
    }

    return {closest_pt_on_segment, closest_pt_on_box};
}
