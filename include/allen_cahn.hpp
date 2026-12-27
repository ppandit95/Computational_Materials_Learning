#pragma once

#include <vector>

namespace phasefield
{
    /**
     * @brief Calculate the 1D Laplacian of the order parameter field with homogeneous Neumann boundaries.
     *
     * @param eta Input order parameter vector (passed by const reference).
     * @param dx Uniform grid spacing between adjacent cells/nodes.
     *
     * @throws std::invalid_argument if dx is non-positive or non-finite (NaN/Inf).
     * @throws std::invalid_argument if eta has fewer than 2 elements or contains non-finite values.
     * @return std::vector<double> Discrete 1D Laplacian of eta with zero-flux boundaries.
     */
    std::vector<double> laplacian_neumann(const std::vector<double> &eta, double dx);

    /**
     * @brief Compute the right-hand side (d(eta)/dt) of the 1D Allen-Cahn equation.
     *
     * Evaluates M * (kappa * laplacian(eta) - W * eta * (eta^2 - 1)).
     *
     * @param eta Input order parameter vector.
     * @param dx Uniform grid spacing.
     * @param M Mobility coefficient.
     * @param kappa Gradient energy coefficient.
     * @param W Double-well potential barrier height.
     *
     * @throws std::invalid_argument if eta or dx validation fails, or if M, kappa, or W are negative/non-finite.
     * @return std::vector<double> Time derivative d(eta) at each grid point.
     */
    std::vector<double> allen_cahn_rhs(const std::vector<double> &eta, double dx, double M, double kappa, double W);

    /**
     * @brief Calculate the total Ginzburg-Landau free energy of the 1D system.
     *
     * Integrates bulk double-well energy (W/4)*(eta^2 - 1)^2 and interfacial gradient
     * energy (kappa/2)*|grad(eta)|^2 across the spatial domain.
     *
     * @param eta Input order parameter vector.
     * @param dx Uniform grid spacing.
     * @param kappa Gradient energy coefficient.
     * @param W Double-well potential barrier height.
     *
     * @throws std::invalid_argument if eta or dx validation fails, or if kappa or W are negative/non-finite.
     * @return double Total integrated free energy across the domain.
     */
    double total_free_energy(const std::vector<double> &eta, double dx, double kappa, double W);

    /**
     * @brief Advance the order parameter field by one time step using Forward Euler integration.
     *
     * Computes eta_new = eta + dt * allen_cahn_rhs(eta, ...).
     *
     * @param eta Current order parameter vector.
     * @param dx Uniform grid spacing.
     * @param dt Time step size.
     * @param M Mobility coefficient.
     * @param kappa Gradient energy coefficient.
     * @param W Double-well potential barrier height.
     *
     * @throws std::invalid_argument if dt is non-positive or non-finite, or if any RHS validation fails.
     * @return std::vector<double> Updated order parameter vector after time step dt.
     */
    std::vector<double> forward_euler_step(const std::vector<double> &eta, double dx, double dt, double M, double kappa, double W);
} // namespace phasefield
