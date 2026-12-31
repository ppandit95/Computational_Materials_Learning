#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest/doctest.h>

#include <limits>
#include <vector>

#include "diffusion.hpp"

TEST_CASE("Uniform composition remains unchanged")
{
    CHECK(diffusion_update(0.5, 0.5, 0.5, 0.2) == doctest::Approx(0.5));
}

TEST_CASE("Diffusion smoothes a local maximum")
{
    CHECK(diffusion_update(0.0, 1.0, 0.0, 0.2) == doctest::Approx(0.6));
}

TEST_CASE("Zero diffusivity produces no evolution")
{
    CHECK(diffusion_update(0.1, 0.4, 0.9, 0.0) == doctest::Approx(0.4));
}

TEST_CASE("Invalid Diffusion Number")
{
    CHECK_NOTHROW(validate_alpha(0.5));

    CHECK_THROWS_AS(validate_alpha(0.51), std::invalid_argument);
    CHECK_THROWS_AS(validate_alpha(-0.1), std::invalid_argument);
    CHECK_THROWS_AS(validate_alpha(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST_CASE("Periodic diffusion conserves composition")
{
    const std::vector<double> c = {0.1, 0.3, 0.8, 0.6};
    double before = 0.0;
    double after = 0.0;

    for (std::size_t i = 0; i < c.size(); i++)
    {
        const auto left = (i + c.size() - 1) % c.size();
        const auto right = (i + 1) % c.size();

        before += c[i];

        after += diffusion_update(c[left], c[i], c[right], 0.2);
    }

    CHECK(after == doctest::Approx(before));
}