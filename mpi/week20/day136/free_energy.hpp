#pragma once

#include <cmath>
#include <stdexcept>

/**
 * @brief Calculate double well free energy density
 *
 * @param c Dimensionless mole fraction in [0,1]
 * @param W Energy coefficient in J/m^3
 * @return Free energy in J/m^3
 *
 * @throws std::invalid_argument
 *         For invalid composition or coefficient
 *
 * @note Assumes a symmetric double well potential
 */

inline double free_energy_density(double c, double W)
{
    if (!std::isfinite(c) || !std::isfinite(W) || c < 0.0 || c > 1.0 || W < 0.0)
        throw std::invalid_argument("Invalid free energy parameters");
    const double a = c * (1.0 - c);

    return W * a * a;
}