#define DOCTEST_CONFIG_IMPLEMENT

#include <doctest/doctest.h>
#include <mpi.h>

#include "halo_exchange.hpp"

TEST_CASE("Blocking and nonblocking equivalence")
{
    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int left =
        (rank - 1 + size) % size;

    const int right =
        (rank + 1) % size;

    for (int n : {1, 2, 8})
    {
        std::vector<double> a(n + 2, 0.0);
        std::vector<double> b(n + 2, 0.0);

        std::vector<double> out_a(n + 2, 0.0);
        std::vector<double> out_b(n + 2, 0.0);

        for (int i = 1; i <= n; ++i)
        {
            a[i] = 0.1 + 0.01 * (rank * n + i);
        }

        b = a;

        blocking_step(
            a, out_a, n,
            left, right, 0.2,
            MPI_COMM_WORLD);

        nonblocking_step(
            b, out_b, n,
            left, right, 0.2,
            MPI_COMM_WORLD);

        for (int i = 1; i <= n; ++i)
        {
            CHECK(
                out_a[i] ==
                doctest::Approx(out_b[i])
                    .epsilon(1.0e-12));
        }
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    doctest::Context context;
    context.applyCommandLine(argc, argv);

    const int local_result = context.run();

    int global_result = 0;

    MPI_Allreduce(
        &local_result, &global_result,
        1, MPI_INT, MPI_MAX,
        MPI_COMM_WORLD);

    MPI_Finalize();

    return global_result;
}