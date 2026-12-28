#include <mpi.h>
#include <array>
#include <iostream>

#include "neighbours.hpp"

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const auto neighbours = periodic_neighbours(rank, size);

    constexpr int local_n = 4;

    std::array<double, local_n> field{};

    for (int i = 0; i < local_n; i++)
    {
        field[i] = 4.0 * rank + i;
    }

    double left_ghost = -1.0;
    double right_ghost = -1.0;

    // Send right boundary,recieve left ghost

    MPI_Sendrecv(&field.back(), 1, MPI_DOUBLE, neighbours.right,
                 101, &left_ghost, 1, MPI_DOUBLE, neighbours.left, 101,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // Send left boundary,recieve right ghost

    MPI_Sendrecv(&field.front(), 1, MPI_DOUBLE, neighbours.left,
                 102, &right_ghost, 1, MPI_DOUBLE, neighbours.right, 102,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    const double expected_left = 4.0 * neighbours.left + 3.0;

    const double expected_right = 4.0 * neighbours.right;

    const bool valid = left_ghost == expected_left && right_ghost == expected_right;

    std::cout << "Rank " << rank << " | Left ghost: " << left_ghost
              << " | Right ghost: " << right_ghost
              << " | " << (valid ? "PASS" : "FAIL") << std::endl;

    MPI_Finalize();

    return valid ? 0 : 1;
}