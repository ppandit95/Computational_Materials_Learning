#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "decomposition.hpp"

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 17;

    if (rank == 0 && argc > 1)
        N = std::atoi(argv[1]);

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (N <= 0)
    {
        MPI_Finalize();
        return 1;
    }
    const DomainBlock block = decompose(N, size, rank);

    std::vector<double> c(block.count());

    double local_mass = 0.0;
    double local_squared_norm = 0.0;

    for (int l = 0; l < block.count(); l++)
    {
        const int g = block.global_index(l);

        c[l] = (static_cast<double>(g) + 1.0) / N;

        local_mass += c[l];
        local_squared_norm += c[l] * c[l];
    }

    // Combine two scientific quantities
    // using a single collective call

    double local_values[2] = {
        local_mass,
        local_squared_norm};

    double global_values[2] = {0.0, 0.0};

    MPI_Allreduce(
        local_values,
        global_values,
        2,
        MPI_DOUBLE,
        MPI_SUM,
        MPI_COMM_WORLD);

    const int local_count = block.count();
    int global_count = 0;

    MPI_Allreduce(&local_count, &global_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    const double global_mass = global_values[0];

    const double global_norm = std::sqrt(global_values[1]);

    const double n = static_cast<double>(N);

    const double exact_mass = (n + 1.0) / 2.0;

    const double exact_norm = std::sqrt((n + 1.0) * (2.0 * n + 1.0) / (6.0 * n));

    constexpr double tol = 1.0e-12;

    const bool valid = global_count == N && std::abs(global_mass - exact_mass) < tol && std::abs(global_norm - exact_norm) < tol;

    if (rank == 0)
        std::cout << std::setprecision(15)
                  << "Grid Points: " << N
                  << "\nRanks: " << size
                  << "\nGlobal count: " << global_count
                  << "\nIntegrated Composition: " << global_mass
                  << "\nL2 Norm: " << global_norm
                  << '\n'
                  << (valid ? "PASS" : "FAIL")
                  << '\n';
    MPI_Finalize();

    return valid ? 0 : 1;
}