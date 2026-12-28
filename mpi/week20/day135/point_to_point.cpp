#include <mpi.h>
#include <iostream>
#include <array>

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 2)
    {
        if (rank == 0)
        {
            std::cerr << "Run with exactly 2 ranks.\n";
        }
        MPI_Finalize();
        return 1;
    }

    constexpr int tag = 100;

    std::array<double, 4> composition{};

    if (rank == 0)
    {
        composition = {0.1, 0.12, 0.14, 0.16};
        MPI_Send(composition.data(), static_cast<int>(composition.size()),
                 MPI_DOUBLE,
                 1,
                 tag,
                 MPI_COMM_WORLD);
        std::cout << "Rank 0 : composition set.\n";
    }
    else
    {
        MPI_Status status{};
        MPI_Recv(composition.data(), static_cast<int>(composition.size()),
                 MPI_DOUBLE, 0, tag, MPI_COMM_WORLD, &status);
        int recieved_count = 0;

        MPI_Get_count(&status, MPI_DOUBLE, &recieved_count);
        std::cout << "Source : " << status.MPI_SOURCE
                  << "\nTag : " << status.MPI_TAG
                  << "\nRecieved count : " << recieved_count
                  << "\nComposition : ";
        for (const double c : composition)
        {
            std::cout << c << " ";
        }
        std::cout << "\n";
    }
    MPI_Finalize();
    return 0;
}