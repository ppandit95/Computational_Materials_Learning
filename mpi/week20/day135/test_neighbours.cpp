#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest/doctest.h>

#include "neighbours.hpp"

TEST_CASE("Interior periodic rank")
{
    const auto n = periodic_neighbours(1, 4);

    CHECK(n.left == 0);
    CHECK(n.right == 2);
}

TEST_CASE("First rank wraps around")
{
    const auto n = periodic_neighbours(0, 4);

    CHECK(n.left == 3);
    CHECK(n.right == 1);
}

TEST_CASE("Last rank wraps around")
{
    const auto n = periodic_neighbours(3, 4);

    CHECK(n.left == 2);
    CHECK(n.right == 0);
}

TEST_CASE("Single process topology")
{
    const auto n = periodic_neighbours(0, 1);

    CHECK(n.left == 0);
    CHECK(n.right == 0);
}

TEST_CASE("Two process topology")
{
    const auto n = periodic_neighbours(0, 2);

    CHECK(n.left == 1);
    CHECK(n.right == 1);
}

TEST_CASE("Neighbour relationships are resciprocal")
{
    for (int size = 1; size <= 16; size++)
    {
        for (int rank = 0; rank < size; rank++)
        {
            const auto n = periodic_neighbours(rank, size);

            CHECK(periodic_neighbours(n.left, size).right == rank);
            CHECK(periodic_neighbours(n.right, size).left == rank);
        }
    }
}

TEST_CASE("Invalid Topology")
{
    CHECK_THROWS_AS(periodic_neighbours(0, 0), std::invalid_argument);
    CHECK_THROWS_AS(periodic_neighbours(-1, 4), std::invalid_argument);
    CHECK_THROWS_WITH_AS(periodic_neighbours(4, 4), "Invalid rank or size", std::invalid_argument);
}