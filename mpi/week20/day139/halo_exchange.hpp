#pragma once

#include <mpi.h>
#include <vector>

#include "../day138/diffusion.hpp"

/**
 * @brief Advance a periodic diffusion field using blocking halo communication
 *
 * @param c Current field,including 2 ghost cells on each side
 * @param next Output field of identical size to c
 * @param n Number of owned physical grid points
 * @param left Left MPI neighbour
 * @param right Right MPI neighbour
 * @param alpha Validated dimensionless diffusion number
 * @param comm MPI communicator
 *
 * @pre n>=1; c and next contain n+2 entries
 * @pre Input and output buffers must not alias
 * @note Ghost cells in c are modified
 *       Only owned entries in next are updated
 */
inline void blocking_step(
    std::vector<double> &c,
    std::vector<double> &next,
    int n,
    int left,
    int right,
    double alpha,
    MPI_Comm comm)
{
    MPI_Sendrecv(
        &c[n], 1, MPI_DOUBLE, right, 10,
        &c[0], 1, MPI_DOUBLE, left, 10,
        comm, MPI_STATUS_IGNORE);

    MPI_Sendrecv(
        &c[1], 1, MPI_DOUBLE, left, 20,
        &c[n + 1], 1, MPI_DOUBLE, right, 20,
        comm, MPI_STATUS_IGNORE);

    for (int i = 1; i <= n; i++)
    {
        next[i] = diffusion_update(c[i - 1], c[i], c[i + 1], alpha);
    }
}

/**
 * @brief Advance a periodic diffusion field using
 *        nonblocking halo communication.
 *
 * @param c Current field,including 2 ghost cells
 * @param next Output field of identical size
 * @param n Number of owned physical grid points
 * @param left Left MPI neighbour
 * @param right Right MPI neighbour
 * @param alpha Validated dimensionless diffusion number
 * @param comm MPI communicator
 *
 * @pre n>=1; c and next contain n+2 entries
 * @pre Input and output buffers must not alias
 * @note Ghost cells in c are modified
 *      Only owned entries in next are updated
 */
inline void nonblocking_step(
    std::vector<double> &c,
    std::vector<double> &next,
    int n,
    int left,
    int right,
    double alpha,
    MPI_Comm comm)
{
    MPI_Request requests[4];

    MPI_Irecv(
        &c[0], 1, MPI_DOUBLE,
        left, 10, comm, &requests[0]);

    MPI_Irecv(
        &c[n + 1], 1, MPI_DOUBLE,
        right, 20, comm, &requests[1]);

    MPI_Isend(
        &c[n], 1, MPI_DOUBLE,
        right, 10, comm, &requests[2]);

    MPI_Isend(
        &c[1], 1, MPI_DOUBLE,
        left, 20, comm, &requests[3]);

    for (int i = 2; i < n; i++)
    {
        next[i] = diffusion_update(c[i - 1], c[i], c[i + 1], alpha);
    }

    MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);

    next[1] = diffusion_update(c[0], c[1], c[2], alpha);

    if (n > 1)
    {
        next[n] = diffusion_update(c[n - 1], c[n], c[n + 1], alpha);
    }
}