#pragma once

#include <algorithm>
#include <stdexcept>

/**
 * @brief Contiguous block of a global grid
 *
 * Indices are dimensionless integers
 * The interval is [begin,end)
 * Empty blocks are permitted
 */
struct DomainBlock
{
    int begin;
    int end;

    /** @return Number of owned grid points */
    int count() const noexcept
    {
        return end - begin;
    }

    /** @return whether the block owns index g*/
    bool own(int g) const noexcept
    {
        return g >= begin && g < end;
    }
    /**
     * @brief Convert global index to local index
     * @throws std::out_of_range if not owned
     */
    int local_index(int g) const
    {
        if (!own(g))
            throw std::out_of_range("Global index not owned");
        return g - begin;
    }
    /**
     * @brief Convert local index to global index
     * @throws std::out_of_range If invalid
     */
    int global_index(int l) const
    {
        if (l < 0 || l >= count())
            throw std::out_of_range("Invalid local index");
        return begin + l;
    }
};

/**
 * @brief Construct a balanced contiguous block
 *
 * @param N Total number of physical grid points
 * @param P Number of MPI processes
 * @param r MPI rank in [0,P)
 * @return Owned interval [begin,end)
 *
 * @throws std::invalid_argument Invalid inputs
 *
 * @note No ghost cells are included
 *  The first N%P ranks recieve one extra point
 */
inline DomainBlock decompose(int N, int P, int r)
{
    if (N < 0 || P <= 0 || r < 0 || r >= P)
    {
        throw std::invalid_argument("Invalid decomposition parameters");
    }
    const int q = N / P;
    const int s = N % P;

    const int begin = r * q + std::min(r, s);
    const int count = q + (r < s ? 1 : 0);

    return {begin, begin + count};
}