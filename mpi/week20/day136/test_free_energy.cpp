#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest/doctest.h>
#include <limits>

#include "free_energy.hpp"

TEST_CASE("Double well minima")
{
    CHECK(free_energy_density(0.0, 1.0) == 0.0);
    CHECK(free_energy_density(1.0, 1.0) == 0.0);
}

TEST_CASE("Double well maxima")
{
    CHECK(free_energy_density(0.5, 1.0) == doctest::Approx(0.0625));
}

TEST_CASE("Free energy symmetry")
{
    CHECK(free_energy_density(0.2, 1.0) == doctest::Approx(free_energy_density(0.8, 1.0)));
}

TEST_CASE("Energy Coefficient Scaling")
{
    CHECK(free_energy_density(0.5, 2.0) == doctest::Approx(0.125));
}

TEST_CASE("Invalid free - energy parameters")
{
    CHECK_THROWS_WITH_AS(free_energy_density(-0.1, 1.0), "Invalid free energy parameters", std::invalid_argument);
    CHECK_THROWS_AS(
        free_energy_density(1.1, 1.0),
        std::invalid_argument);

    CHECK_THROWS_AS(
        free_energy_density(0.5, -1.0),
        std::invalid_argument);

    CHECK_THROWS_AS(
        free_energy_density(
            std::numeric_limits<double>::quiet_NaN(),
            1.0),
        std::invalid_argument);
}
