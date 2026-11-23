#include <iostream>
#include <cmath>
#include <stdexcept>
#include "cahn_hilliard.hpp"
std::vector<double> ch::step(const std::vector<double> &x, double dz, double dt, double A, double x_alpha, double x_beta, double kappa, double mobility)
{
    if (x.size() < 3)
        throw std::invalid_argument("Input array length is too less.");
    for (double value : x)
    {
        if (!std::isfinite(value) || value < 0.0 || value > 1.0)
            throw std::invalid_argument("Input array is invalid.");
    }
    if (!std::isfinite(dz) || !std::isfinite(dt) || !std::isfinite(dt) || !std::isfinite(A) || !std::isfinite(x_alpha) || !std::isfinite(x_beta) || !std::isfinite(kappa) || !std::isfinite(mobility))
        throw std::invalid_argument("Coefficients are invalid");
    if (x_alpha < 0.0 || x_alpha > 1.0 || x_beta < 0.0 || x_beta > 1.0)
        throw std::invalid_argument("Equilibrium compositions are out of range");
    if (dz <= 0.0)
        throw std::invalid_argument("Grid spacing is invalid.");
    // Calculation of the Laplacian for Homogeneus Neumann BCs
    std::vector<double> laplacian(x.size(), 0.0);
    for (std::size_t i = 1; i < x.size() - 1; i++)
    {
        laplacian[i] = (x[i + 1] - 2.0 * x[i] + x[i - 1]) / (dz * dz);
    }
    laplacian[0] = (x[1] - x[0]) / (dz * dz);
    laplacian[x.size() - 1] = (x[x.size() - 2] - x[x.size() - 1]) / (dz * dz);
    std::vector<double> mu(x.size(), 0.0);
    std::vector<double> bulk(x.size(), 0.0);
    for (std::size_t i = 0; i < x.size(); i++)
    {
        bulk[i] = A * (x[i] - x_alpha) * (x[i] - x_alpha) * (x[i] - x_beta) * (x[i] - x_beta);
        mu[i] = 2.0 * A * (x[i] - x_alpha) * (x[i] - x_beta) * (2.0 * x[i] - x_alpha - x_beta) - kappa * laplacian[i];
    }
    std::vector<double> flux(x.size() + 1, 0.0);
    for (std::size_t i = 0; i < x.size() - 1; i++)
    {
        flux[i + 1] = -mobility * (mu[i + 1] - mu[i]) / dz;
    }
    std::vector<double> x_new(x.size(), 0.0);
    for (std::size_t i = 0; i < x.size(); i++)
    {
        x_new[i] = x[i] - (dt / dz) * (flux[i + 1] - flux[i]);
    }
    return x_new;
}

double ch::composition_integral(
    const std::vector<double> &x,
    double dz)
{
    double sum = 0.0;
    for (std::size_t i = 0;
         i < x.size(); i++)
    {
        sum += x[i];
    }
    return dz * sum;
}
