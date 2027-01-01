#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "../day137/decomposition.hpp"
#include "halo_exchange.hpp"

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr double alpha = 0.2;
    constexpr int steps = 500;
    constexpr int repeats = 3;
    constexpr int warmup = 20;

    const double pi = std::acos(-1.0);

    const int left =
        (rank - 1 + size) % size;

    const int right =
        (rank + 1) % size;

    validate_alpha(alpha);

    for (int N : {1024, 16384, 262144})
    {
        if (size > N)
        {
            continue;
        }

        const auto block =
            decompose(N, size, rank);

        const int n = block.count();

        std::vector<double> initial(n + 2, 0.0);
        std::vector<double> c(n + 2, 0.0);
        std::vector<double> next(n + 2, 0.0);

        for (int i = 1; i <= n; ++i)
        {
            const int g =
                block.global_index(i - 1);

            initial[i] = 0.5 + 0.25 *
                                   std::sin(2.0 * pi * g / N);
        }

        for (int repeat = 0;
             repeat < repeats;
             ++repeat)
        {
            for (int order = 0;
                 order < 2;
                 ++order)
            {
                // Alternate execution order
                // between repetitions.

                const int mode =
                    (repeat + order) % 2;

                auto advance = [&]()
                {
                    if (mode == 0)
                    {
                        blocking_step(
                            c, next, n,
                            left, right,
                            alpha, MPI_COMM_WORLD);
                    }
                    else
                    {
                        nonblocking_step(
                            c, next, n,
                            left, right,
                            alpha, MPI_COMM_WORLD);
                    }

                    c.swap(next);
                };

                c = initial;

                for (int k = 0; k < warmup; ++k)
                {
                    advance();
                }

                // Restore identical initial conditions.

                c = initial;

                MPI_Barrier(MPI_COMM_WORLD);

                const double start = MPI_Wtime();

                for (int k = 0; k < steps; ++k)
                {
                    advance();
                }

                const double elapsed =
                    MPI_Wtime() - start;

                double max_time = 0.0;

                MPI_Allreduce(
                    &elapsed, &max_time,
                    1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);

                // Verify numerical correctness
                // outside the timed region.

                const double s =
                    std::sin(pi / N);

                const double G =
                    1.0 - 4.0 * alpha * s * s;

                const double amplitude =
                    0.25 * std::pow(G, steps);

                double local_error = 0.0;
                double local_mass = 0.0;

                for (int i = 1; i <= n; ++i)
                {
                    const int g =
                        block.global_index(i - 1);

                    const double exact =
                        0.5 + amplitude *
                                  std::sin(2.0 * pi * g / N);

                    local_error = std::max(
                        local_error,
                        std::abs(c[i] - exact));

                    local_mass += c[i];
                }

                double global_error = 0.0;
                double global_mass = 0.0;

                MPI_Allreduce(
                    &local_error, &global_error,
                    1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);

                MPI_Allreduce(
                    &local_mass, &global_mass,
                    1, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);

                const double relative_mass_error =
                    std::abs(
                        global_mass - 0.5 * N) /
                    (0.5 * N);

                if (global_error > 1.0e-10 ||
                    relative_mass_error > 1.0e-10 ||
                    max_time <= 0.0)
                {
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }

                if (rank == 0)
                {
                    std::cout
                        << std::setprecision(15)
                        << N << ','
                        << size << ','
                        << steps << ','
                        << repeat << ','
                        << (mode == 0
                                ? "blocking"
                                : "nonblocking")
                        << ','
                        << max_time << ','
                        << global_error << ','
                        << relative_mass_error
                        << '\n';
                }
            }
        }
    }

    MPI_Finalize();

    return 0;
}