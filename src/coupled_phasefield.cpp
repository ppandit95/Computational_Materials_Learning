#include <iostream>
#include <vector>
#include "coupled_phasefield.hpp"
#include <stdexcept>
#include <cmath>

double coupled::laplacian_periodic(const std::vector<double> &u, std::size_t i, double dx)
{
    const std::size_t N = u.size();
    const std::size_t left = (i + N - 1) % N;
    const std::size_t right = (i + 1) % N;
    return (u[right] - 2.0 * u[i] + u[left]) / (dx * dx);
}

double coupled::dfdc(double c, double eta, const Parameters &p)
{
    double h;
    h = eta * eta * (3.0 - 2.0 * eta);
    return (2.0 * p.A * (c - p.c_alpha - (p.c_beta - p.c_alpha) * h));
}

double coupled::dfdeta(double c, double eta, const Parameters &p)
{
    double hprime = 6.0 * eta * (1.0 - eta);
    double gprime = 2.0 * eta * (1.0 - eta) * (1.0 - 2.0 * eta);
    double f_alpha = p.A * (c - p.c_alpha) * (c - p.c_alpha);
    double f_beta = p.A * (c - p.c_beta) * (c - p.c_beta);
    return hprime * (f_beta - f_alpha) + p.W * gprime;
}

void coupled::step(std::vector<double> &c, std::vector<double> &eta, const Parameters &p, Workspace &work)
{
    const std::size_t N = c.size();
    if (eta.size() != N || work.mu.size() != N || work.q.size() != N ||
        work.c_new.size() != N || work.eta_new.size() != N)
        throw std::invalid_argument("The sizes of driving forces and fields are incompatible.");

    if (p.dx <= 0.0 || p.dt <= 0.0)
        throw std::invalid_argument("dx or dt value is negative");

    for (std::size_t i = 0; i < N; i++)
    {
        work.mu[i] = dfdc(c[i], eta[i], p) - p.kappa_c * laplacian_periodic(c, i, p.dx);
        work.q[i] = dfdeta(c[i], eta[i], p) - p.kappa_eta * laplacian_periodic(eta, i, p.dx);
    }

    for (std::size_t i = 0; i < N; i++)
    {
        work.c_new[i] = c[i] + p.dt * p.M * laplacian_periodic(work.mu, i, p.dx);
        work.eta_new[i] = eta[i] - p.dt * p.L_eta * work.q[i];
    }
    c.swap(work.c_new);
    eta.swap(work.eta_new);
}

double coupled::bulk_energy_density(double c, double eta, const Parameters &p)
{
    double h = eta * eta * (3.0 - 2.0 * eta);
    double f_alpha = p.A * (c - p.c_alpha) * (c - p.c_alpha);
    double f_beta = p.A * (c - p.c_beta) * (c - p.c_beta);
    double g = eta * eta * (1.0 - eta) * (1.0 - eta);
    return (1.0 - h) * f_alpha + h * f_beta + p.W * g;
}

double coupled::total_energy(
    const std::vector<double> &c,
    const std::vector<double> &eta,
    const Parameters &p)
{
    const std::size_t N = c.size();

    if (N < 3 || eta.size() != N)
    {
        throw std::invalid_argument(
            "The sizes of fields are incompatible.");
    }

    if (!std::isfinite(p.dx) || p.dx <= 0.0)
    {
        throw std::invalid_argument(
            "Grid spacing must be finite and positive.");
    }

    double energy = 0.0;

    for (std::size_t i = 0; i < N; ++i)
    {
        const std::size_t right = (i + 1) % N;

        const double grad_c =
            (c[right] - c[i]) / p.dx;

        const double grad_eta =
            (eta[right] - eta[i]) / p.dx;

        const double bulk =
            bulk_energy_density(c[i], eta[i], p);

        const double gradient_c =
            0.5 * p.kappa_c * grad_c * grad_c;

        const double gradient_eta =
            0.5 * p.kappa_eta * grad_eta * grad_eta;

        energy += bulk + gradient_c + gradient_eta;
    }

    return energy * p.dx;
}