#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "cahn_hilliard.hpp"
#include "numerical_foundations.hpp"

#include <vector>
#include <cmath>
#include <cstddef>
#include <stdexcept>

TEST_CASE("Uniform composition remains unchanged")
{
    const std::vector<double> x(10, 0.4);

    const double dz = 0.05;
    const double dt = 1e-8;
    const double A = 1.0;
    const double x_alpha = 0.2;
    const double x_beta = 0.8;
    const double kappa = 0.1;
    const double mobility = 1.0;

    const std::vector<double> x_original = x;

    const std::vector<double> x_new = ch::step(
        x, dz, dt, A, x_alpha, x_beta, kappa, mobility);

    REQUIRE(x_new.size() == x.size());

    for (std::size_t i = 0; i < x.size(); ++i)
    {
        CHECK(x_new[i] == doctest::Approx(x[i]).epsilon(1e-12));

        // Verify input vector was not modified
        CHECK(x[i] == x_original[i]);
    }
}

TEST_CASE("Composition integral conserved for sinusoidal IC")
{
    constexpr std::size_t N = 64;
    constexpr double pi = 3.14159265358979323846;

    const double dz = 1.0 / static_cast<double>(N);
    const double dt = 1e-8;

    const double A = 1.0;
    const double x_alpha = 0.2;
    const double x_beta = 0.8;
    const double kappa = 1e-4;
    const double mobility = 1.0;

    std::vector<double> x(N, 0.0);

    for (std::size_t i = 0; i < N; ++i)
    {
        const double z =
            (static_cast<double>(i) + 0.5) * dz;

        x[i] = 0.4 + 0.01 * std::cos(2.0 * pi * z);
    }

    const double initial_mass =
        ch::composition_integral(x, dz);

    const std::vector<double> x_original = x;

    const std::vector<double> x_new = ch::step(
        x, dz, dt, A, x_alpha, x_beta, kappa, mobility);

    REQUIRE(x_new.size() == N);

    const double final_mass =
        ch::composition_integral(x_new, dz);

    CHECK(
        final_mass ==
        doctest::Approx(initial_mass).epsilon(1e-12));

    // Verify original input remains unchanged
    CHECK(x == x_original);
}

TEST_CASE("Invalid grid spacing throws exception")
{
    const std::vector<double> x(10, 0.4);

    const double dt = 1e-8;
    const double A = 1.0;
    const double x_alpha = 0.2;
    const double x_beta = 0.8;
    const double kappa = 1e-4;
    const double mobility = 1.0;

    CHECK_THROWS_AS(
        ch::step(
            x, 0.0, dt, A,
            x_alpha, x_beta, kappa, mobility),
        std::invalid_argument);

    CHECK_THROWS_AS(
        ch::step(
            x, -0.01, dt, A,
            x_alpha, x_beta, kappa, mobility),
        std::invalid_argument);
}

TEST_CASE("Nonuniform Composition Evolves")
{
    constexpr std::size_t N = 64;
    constexpr double pi = 3.14159265358979323846;

    const double dz = 1.0 / static_cast<double>(N);
    const double dt = 1e-8;

    const double A = 1.0;
    const double x_alpha = 0.2;
    const double x_beta = 0.8;
    const double kappa = 1e-4;
    const double mobility = 1.0;

    std::vector<double> x(N, 0.0);
    std::vector<double> x_new(N, 0.0);

    for (std::size_t i = 0; i < N; ++i)
    {
        const double z =
            (static_cast<double>(i) + 0.5) * dz;

        x[i] = 0.4 + 0.01 * std::cos(2.0 * pi * z);
    }
    x_new = ch::step(x, dz, dt, A, x_alpha, x_beta, kappa, mobility);
    double max_abs_change = 0.0;
    max_abs_change = linf_error(x_new, x);

    CHECK(max_abs_change > 1e-12);

    for (std::size_t i = 0; i < x_new.size(); i++)
    {
        CHECK(std::isfinite(x_new[i]));
    }
}