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

TEST_CASE("Uniform equilibrium energy")
{
    constexpr std::size_t N = 64;

    coupled::Parameters p;
    p.dx = 1.0 / N;

    std::vector<double> c(N, p.c_alpha);
    std::vector<double> eta(N, 0.0);

    const double energy =
        coupled::total_energy(c, eta, p);

    CHECK(std::abs(energy) < 1e-12);
}

TEST_CASE("Uniform intermediate state energy")
{
    constexpr std::size_t N = 64;

    coupled::Parameters p;

    p.dx = 1.0 / N;
    p.A = 1.0;
    p.W = 1.0;
    p.c_alpha = 0.2;
    p.c_beta = 0.8;

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N, 0.5);

    const double energy =
        coupled::total_energy(c, eta, p);

    CHECK(std::abs(energy - 0.1525) < 1e-12);
}

TEST_CASE("Coupled evolution dissipates free energy")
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

    const double initial_energy =
        coupled::total_energy(c, eta, p);

    REQUIRE(std::isfinite(initial_energy));

    double previous_energy = initial_energy;

    for (std::size_t i = 0; i < Nsteps; ++i)
    {
        coupled::step(c, eta, p, w);

        const double current_energy =
            coupled::total_energy(c, eta, p);

        REQUIRE(std::isfinite(current_energy));

        CHECK(current_energy <= previous_energy + 1e-12);

        previous_energy = current_energy;
    }

    CHECK(previous_energy < initial_energy);
}

TEST_CASE("Reject mismatched field sizes")
{
    constexpr std::size_t N = 64;

    coupled::Parameters p;
    coupled::Workspace w(N);

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N - 1, 0.5);

    CHECK_THROWS_AS(
        coupled::step(c, eta, p, w),
        std::invalid_argument);

    CHECK_THROWS_AS(
        coupled::total_energy(c, eta, p),
        std::invalid_argument);
}

TEST_CASE("Reject incorrect workspace size")
{
    constexpr std::size_t N = 64;

    coupled::Parameters p;
    coupled::Workspace w(N - 1);

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N, 0.5);

    CHECK_THROWS_AS(
        coupled::step(c, eta, p, w),
        std::invalid_argument);
}
TEST_CASE("Reject invalid grid spacing")
{
    constexpr std::size_t N = 64;

    coupled::Parameters p;
    coupled::Workspace w(N);

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N, 0.5);

    SUBCASE("Zero grid spacing")
    {
        p.dx = 0.0;
    }

    SUBCASE("Negative grid spacing")
    {
        p.dx = -0.01;
    }

    CHECK_THROWS_AS(
        coupled::step(c, eta, p, w),
        std::invalid_argument);

    CHECK_THROWS_AS(
        coupled::total_energy(c, eta, p),
        std::invalid_argument);
}
TEST_CASE("Reject invalid timestep")
{
    constexpr std::size_t N = 64;

    coupled::Parameters p;
    coupled::Workspace w(N);

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N, 0.5);

    SUBCASE("Zero timestep")
    {
        p.dt = 0.0;
    }

    SUBCASE("Negative timestep")
    {
        p.dt = -1e-5;
    }

    CHECK_THROWS_AS(
        coupled::step(c, eta, p, w),
        std::invalid_argument);
}