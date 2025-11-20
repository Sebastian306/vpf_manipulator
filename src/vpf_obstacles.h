#ifndef VPF_OBSTACLES_H
#define VPF_OBSTACLES_H

#include "math_functions.h"
#include <tuple>

// Abstract base class for obstacles
class VPFObstacle {
public:
    virtual ~VPFObstacle() = default;

    // Returns: {closest_point_on_segment, closest_point_on_obstacle}
    virtual std::tuple<Vec3, Vec3> closest_points_to_segment(const Vec3& seg_start, const Vec3& seg_end) const = 0;
};

// Sphere obstacle implementation
class VPFSphereObstacle : public VPFObstacle {
private:
    Vec3 position;
    double radius;

public:
    VPFSphereObstacle(const Vec3& pos, double r) : position(pos), radius(r) {}
    VPFSphereObstacle(double x, double y, double z, double r) : position(x, y, z), radius(r) {}

    std::tuple<Vec3, Vec3> closest_points_to_segment(const Vec3& seg_start, const Vec3& seg_end) const override;

    // Getters
    Vec3 get_position() const { return position; }
    double get_radius() const { return radius; }
};

class VPFBoxObstacle : public VPFObstacle {
private:
    Vec3 min_corner;
    Vec3 max_corner;
public:
    VPFBoxObstacle(const Vec3& min_c, const Vec3& max_c) : min_corner(min_c), max_corner(max_c) {}
    VPFBoxObstacle(double min_x, double min_y, double min_z, double max_x, double max_y, double max_z)
        : min_corner(min_x, min_y, min_z), max_corner(max_x, max_y, max_z) {}

    std::tuple<Vec3, Vec3> closest_points_to_segment(const Vec3& seg_start, const Vec3& seg_end) const override;
};

#endif // VPF_OBSTACLES_H
