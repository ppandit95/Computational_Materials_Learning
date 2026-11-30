#pragma once

#include <vector>
#include <cstddef>

namespace coupled
{
    struct Parameters
    {
        double dx = 1.0 / 64.0;
        double dt = 1e-5;
        double M = 1.0;
        double L_eta = 1.0;
        double kappa_c = 1e-4;
        double kappa_eta = 1e-4;
        double A = 1.0;
        double c_alpha = 0.2;
        double c_beta = 0.8;
        double W = 1.0;
    };

    struct Workspace
    {
        std::vector<double> mu;
        std::vector<double> q;
        std::vector<double> c_new;
        std::vector<double> eta_new;

        explicit Workspace(std::size_t N) : mu(N), q(N), c_new(N), eta_new(N) {}
    };

    double laplacian_periodic(const std::vector<double> &u, std::size_t i, double dx);
    double dfdc(double c, double eta, const Parameters &p);
    double dfdeta(double c, double eta, const Parameters &p);
    void step(std::vector<double> &c, std::vector<double> &eta, const Parameters &p, Workspace &work);
    double bulk_energy_density(double c, double eta, const Parameters &p);
    double total_energy(const std::vector<double> &c, const std::vector<double> &eta, const Parameters &p);
}