#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest/doctest.h>

#include <algorithm>
#include <vector>

#include "decomposition.hpp"

TEST_CASE("Uneven decomposition")
{
    const auto a = decompose(17, 4, 0);
    const auto b = decompose(17, 4, 1);
    const auto c = decompose(17, 4, 2);
    const auto d = decompose(17, 4, 3);

    CHECK(a.count() == 5);
    CHECK(b.count() == 4);
    CHECK(c.count() == 4);
    CHECK(d.count() == 4);

    CHECK(a.begin == 0);
    CHECK(d.end == 17);
}

TEST_CASE("More ranks than grid points")
{
    const auto block = decompose(3, 8, 7);

    CHECK(block.count() == 0);
    CHECK(block.begin == 3);
    CHECK(block.end == 3);
    CHECK_FALSE(block.own(3));
}

TEST_CASE("Global-local index conversion")
{
    const auto block = decompose(17, 4, 1);

    CHECK(block.begin == 5);
    CHECK(block.local_index(5) == 0);
    CHECK(block.global_index(3) == 8);

    CHECK_THROWS_AS(block.local_index(4), std::out_of_range);
    CHECK_THROWS_AS(block.global_index(4), std::out_of_range);
}

TEST_CASE("Invalid decomposition parameters")
{
    CHECK_THROWS_AS(decompose(-1, 4, 0), std::invalid_argument);
    CHECK_THROWS_AS(decompose(17, 0, 0), std::invalid_argument);
    CHECK_THROWS_AS(decompose(17, 4, 4), std::invalid_argument);
}

TEST_CASE("Exhaustive decomposition invariants")
{
    for (int N = 0; N <= 32; N++)
    {
        for (int P = 1; P <= 16; P++)
        {
            std::vector<int> visits(N, 0);

            int previous_end = 0;
            int total = 0;

            int minimum = N;
            int maximum = 0;

            for (int r = 0; r < P; r++)
            {
                const auto b = decompose(N, P, r);

                CHECK(b.begin == previous_end);
                CHECK(b.count() >= 0);

                minimum = std::min(minimum, b.count());
                maximum = std::max(maximum, b.count());

                total += b.count();

                for (int l = 0; l < b.count(); l++)
                {
                    const int g = b.global_index(l);

                    REQUIRE(g >= 0);
                    REQUIRE(g < N);

                    ++visits[g];

                    CHECK(b.local_index(g) == l);
                }

                previous_end = b.end;
            }

            CHECK(total == N);
            CHECK(previous_end == N);
            CHECK(maximum - minimum <= 1);

            for (int v : visits)
                CHECK(v == 1);
        }
    }
}