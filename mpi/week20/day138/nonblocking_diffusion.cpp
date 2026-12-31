#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "../day137/decomposition.hpp"
#include "diffusion.hpp"

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int N = 17;
    constexpr int steps = 20;
    constexpr double alpha = 0.2;

    const double pi = std::acos(-1.0);

    validate_alpha(alpha);

    if (size > N)
    {
        if (rank == 0)
            std::cerr << "Too many MPI ranks\n";
        MPI_Finalize();
        return 1;
    }

    const auto block = decompose(N, size, rank);
    const int n = block.count();

    const int left = (rank - 1 + size) % size;
    const int right = (rank + 1) % size;

    std::vector<double> c(n + 2, 0.0);
    std::vector<double> next(n + 2, 0.0);

    for (int i = 1; i <= n; i++)
    {
        const int g = block.global_index(i - 1);
        c[i] = 0.5 + 0.25 * std::sin(2.0 * pi * g / N);
    }

    for (int step = 0; step < steps; step++)
    {
        MPI_Request requests[4];
        MPI_Irecv(
            &c[0], 1, MPI_DOUBLE, left, 10, MPI_COMM_WORLD, &requests[0]);
        MPI_Irecv(
            &c[n + 1], 1, MPI_DOUBLE, right, 20, MPI_COMM_WORLD, &requests[1]);
        MPI_Isend(&c[n], 1, MPI_DOUBLE, right, 10, MPI_COMM_WORLD, &requests[2]);
        MPI_Isend(&c[1], 1, MPI_DOUBLE, left, 20, MPI_COMM_WORLD, &requests[3]);

        for (int i = 2; i < n; i++)
        {
            next[i] = diffusion_update(c[i - 1], c[i], c[i + 1], alpha);
        }

        MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);

        next[1] = diffusion_update(c[0], c[1], c[2], alpha);

        if (n > 1)
            next[n] = diffusion_update(c[n - 1], c[n], c[n + 1], alpha);
        c.swap(next);
    }

    const double s = std::sin(pi / N);

    const double G = 1.0 - 4.0 * alpha * s * s;

    double local_error = 0.0;
    double local_mass = 0.0;

    for (int i = 1; i <= n; i++)
    {
        const int g = block.global_index(i - 1);
        const double exact = 0.5 + 0.25 * std::pow(G, steps) * std::sin(2.0 * pi * g / N);
        local_error = std::max(local_error, std::abs(c[i] - exact));
        local_mass += c[i];
    }

    double global_error = 0.0;
    double global_mass = 0.0;

    MPI_Allreduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&local_mass, &global_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    const double mass_error = std::abs(global_mass - 0.5 * N);

    constexpr double tol = 1.0e-12;

    const bool valid = global_error < tol && mass_error < tol;

    if (rank == 0)
    {
        std::cout << std::setprecision(15)
                  << "Ranks: " << size
                  << "\nTimesteps :" << steps
                  << "\nComposition sum: " << global_mass
                  << "\nMass error: " << mass_error
                  << "\nMax Solution Error: " << global_error
                  << "\n"
                  << (valid ? "PASS" : "FAIL")
                  << '\n';
    }

    MPI_Finalize();
    return valid ? 0 : 1;
}