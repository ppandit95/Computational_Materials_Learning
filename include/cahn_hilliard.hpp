#pragma once
#include <vector>

namespace ch
{

    /**
     * @brief Advance the one-dimensional Cahn--Hilliard composition field by one time step.
     *
     * @param x Current atomic-fraction field.
     * @param dz Uniform spatial grid spacing.
     * @param dt Time-step size.
     * @param A Double-well bulk free-energy coefficient.
     * @param x_alpha Equilibrium atomic fraction of the alpha phase.
     * @param x_beta Equilibrium atomic fraction of the beta phase.
     * @param kappa Gradient-energy coefficient.
     * @param mobility Atomic mobility.
     * @return Updated atomic-fraction field after one Cahn--Hilliard time step.
     */
    std::vector<double> step(const std::vector<double> &x, double dz, double dt, double A, double x_alpha, double x_beta, double kappa, double mobility);

    /**
     * @brief Compute the discrete one-dimensional integral of the atomic-fraction field.
     *
     * @param x Atomic-fraction field.
     * @param dz Uniform spatial grid spacing.
     * @return Composition integral, evaluated as `dz * sum(x_i)`.
     */
    double composition_integral(const std::vector<double> &x, double dz);
}
