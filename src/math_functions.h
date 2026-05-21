#ifndef MATH_FUNCTIONS_H
#define MATH_FUNCTIONS_H

#include <vector>

struct Vec3 {
    double x, y, z;

    Vec3(double x = 0, double y = 0, double z = 0) : x(x), y(y), z(z) {}

    Vec3 operator+(const Vec3& other) const;
    Vec3 operator-(const Vec3& other) const;
    Vec3 operator*(double scalar) const;
    Vec3 operator/(double scalar) const;
    Vec3 cross(const Vec3& other) const;
    double norm() const;
};

class Vector {
    std::vector<double> data;

public:
    Vector(int size = 0);

    int size() const;
    double& operator[](int i);
    const double& operator[](int i) const;

    Vector operator+(const Vector& other) const;
    Vector operator-(const Vector& other) const;
    double operator*(const Vector& other) const;
    Vector operator*(double scalar) const;
    double norm() const;
};

class Matrix {
    std::vector<double> data;
    int rows_, cols_;

public:
    Matrix(int rows, int cols);

    int rows() const;
    int cols() const;

    double& operator()(int i, int j);
    const double& operator()(int i, int j) const;

    Vector operator*(const Vector& v) const;
    Matrix transpose() const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(double scalar) const;
    Matrix operator/(double scalar) const;

    static Matrix identity(int size);
};

// Calculate the inverse of a matrix using Gauss-Jordan elimination
Matrix inverse_gauss_jordan(const Matrix& A);

// Calculate the damped pseudoinverse of a matrix J
Matrix pseudoinverse_damped(const Matrix& J, double lambda = 0.01);

// Calculate the pseudoinverse of given vector in euclidean space with constraints
Vector pseudoinverse_with_constraints(const Vector& v, const Matrix& J
    , double lambda, double mu, const Vector& q_diff, double delta_t, double nu, const Vector& grad, double kappa, const Vector& q_rep);
#endif // MATH_FUNCTIONS_H