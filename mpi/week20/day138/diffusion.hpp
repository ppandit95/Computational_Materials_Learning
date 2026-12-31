#pragma once

#include <cmath>
#include <stdexcept>

/**
 * @brief Validate the explicit diffusion number
 *
 * @param alpha Dimensionless D*dt/(dx*dx)
 * @throws std::invalid_argument If outside [0,0.5]
 *         or not finite
 */
inline void validate_alpha(double alpha)
{
    if (!std::isfinite(alpha) || alpha < 0.0 || alpha > 0.5)
        throw std::invalid_argument("Invalid Diffusion Number");
}

/**
 * 2brief Advance one composition value by explicit Euler
 *
 * @param left Left-neighbour mole fraction
 * @param center Current mole fraction
 * @param right Right-neighbour molde fraction
 * @param alpha Validated dimensionless diffusion number
 * @return Updated dimensionless mole fraction
 *
 * @note Assumes constant diffusivity and uniform spacing
 */

inline double diffusion_update(
    double left,
    double center,
    double right,
    double alpha) noexcept
{
    return center + alpha * (left - 2.0 * center + right);
}