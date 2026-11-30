#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "coupled_phasefield.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

TEST_CASE("Constant periodic Laplacian")
{
    constexpr std::size_t N = 256;

    const double dx = 1.0 / N;

    std::vector<double> c(N, 0.5);

    for (std::size_t i = 0; i < N; ++i)
    {
        const double laplacian =
            coupled::laplacian_periodic(c, i, dx);

        CHECK(std::abs(laplacian) < 1e-12);
    }
}

TEST_CASE("Equilibrium Preservation")
{
    constexpr std::size_t N = 256;

    coupled::Parameters p;
    p.dx = 1.0 / N;

    coupled::Workspace w(N);

    std::vector<double> c(N, 0.2);
    std::vector<double> eta(N, 0.0);

    const auto c_old = c;
    const auto eta_old = eta;

    coupled::step(c, eta, p, w);

    for (std::size_t i = 0; i < N; ++i)
    {
        CHECK(std::abs(c[i] - c_old[i]) < 1e-12);
        CHECK(std::abs(eta[i] - eta_old[i]) < 1e-12);
    }
}

TEST_CASE("Composition Conservation")
{
    constexpr std::size_t N = 64;
    constexpr std::size_t Nsteps = 100;

    coupled::Parameters p;

    p.dx = 1.0 / N;
    p.dt = 1e-5;

    coupled::Workspace w(N);

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N);

    const double pi = std::acos(-1.0);

    for (std::size_t i = 0; i < N; ++i)
    {
        const double x = i * p.dx;

        eta[i] =
            0.5 + 0.1 * std::cos(2.0 * pi * x);
    }

    const double initial_mass =
        p.dx * std::accumulate(
                   c.begin(), c.end(), 0.0);

    for (std::size_t step = 0; step < Nsteps; ++step)
    {
        coupled::step(c, eta, p, w);

        const double current_mass =
            p.dx * std::accumulate(
                       c.begin(), c.end(), 0.0);

        REQUIRE(std::isfinite(current_mass));

        CHECK(
            std::abs(current_mass - initial_mass) < 1e-12);
    }
}

TEST_CASE("Thermodynamic Coupling")
{
    constexpr std::size_t N = 64;

    coupled::Parameters p;

    p.dx = 1.0 / N;
    p.dt = 1e-5;

    coupled::Workspace w(N);

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N);

    const double pi = std::acos(-1.0);

    for (std::size_t i = 0; i < N; ++i)
    {
        const double x = i * p.dx;

        eta[i] =
            0.5 + 0.1 * std::cos(2.0 * pi * x);
    }

    coupled::step(c, eta, p, w);

    const auto [minimum, maximum] =
        std::minmax_element(c.begin(), c.end());

    CHECK(*maximum - *minimum > 1e-8);
}