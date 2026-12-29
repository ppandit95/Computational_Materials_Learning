#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

#include "free_energy.hpp"

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int N = 16;
    constexpr double dV = 1.0;

    double W = 0.0;

    // Only the root initializes the parameter

    if (rank == 0)
        W = 1.0;

    MPI_Bcast(&W, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Contiguous domain decomposition
    // Also handles non-divisible domain sizes

    const int begin = rank * N / size;
    const int end = (rank + 1) * N / size;

    double local_energy = 0.0;
    double local_max = 0.0;

    for (int i = begin; i < end; ++i)
    {
        const double c = static_cast<double>(i) / N;

        local_energy += free_energy_density(c, W) * dV;
        local_max = std::max(local_max, c);
    }
    double global_energy = 0.0;

    MPI_Reduce(&local_energy, &global_energy, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double global_max = 0.0;

    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    // Independent analytical reference
    // Valid for today's N,W and dV

    constexpr double exact_energy = 0.5333251953125;

    constexpr double exact_max = 0.9375;
    constexpr double tolerance = 1.0e-12;

    bool valid = std::abs(global_max - exact_max) < tolerance;

    if (rank == 0)
    {
        valid = valid && std::abs(global_energy - exact_energy) < tolerance;
        std::cout << std::setprecision(15) << "Ranks: " << size
                  << "\nGlobal energy: "
                  << global_energy
                  << "J\nGlobal maximum : "
                  << global_max << '\n';
    }
    // All ranks must agree on test status

    const int local_pass = valid ? 1 : 0;
    int global_pass = 0;

    MPI_Allreduce(&local_pass, &global_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (rank == 0)
        std::cout << (global_pass ? "PASS" : "FAIL") << '\n';
    MPI_Finalize();

    return global_pass ? 0 : 1;
}