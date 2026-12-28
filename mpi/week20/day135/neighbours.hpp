#pragma once

#include <stdexcept>

struct Neighbours
{
    int left;
    int right;
};
/**
 * @brief Determine periodic MPI neighbours
 *
 * @param rank Current process rank
 * @param size Number of processes
 *
 * @return Left and right neighbour ranks
 *
 * @throws std::invalid_argument
 *         for invalid rank or communicator size
 * @note Assumes a one-dimensional periodic process topology
 * @note Rank identifiers are dimensionless
 */
inline Neighbours periodic_neighbours(int rank, int size)
{
    if (size <= 0 || rank < 0 || rank >= size)
    {
        throw std::invalid_argument("Invalid rank or size");
    }
    const int left = rank == 0 ? size - 1 : rank - 1;
    const int right = rank == size - 1 ? 0 : rank + 1;
    return {left, right};
}