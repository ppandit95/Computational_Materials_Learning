#include <iostream>
#include <vector>
#include "coupled_phasefield.hpp"
#include <stdexcept>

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

    if (p.dx <= 0.0 || p.dt < 0.0)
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
