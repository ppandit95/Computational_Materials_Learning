# Week 20: MPI fundamentals

## Implemented capabilities

- MPI process initialization and finalization
- Point-to-point communication
- Collective communication
- Balanced domain decomposition
- Blocking periodic halo exchange
- Nonblocking periodic halo exchange
- Distributed explicit diffusion
- Parallel performance benchmarking

## Scientific verification

- Domain ownership and coverage
- Conservation of total composition
- Discrete Fourier-mode solution
- Blocking/nonblocking numerical equivalence
- One-rank and multiple-rank execution

## Regression evidence

Record actual Debug and Release CTest results.

## Performance evidence

See results/day139/benchmark.csv
and results/day140/scaling.csv.

Record measured speedup and efficiency.

## Known limitations

- One-dimensional periodic diffusion
- Constant diffusivity
- Scalar halo messages
- Nonempty local domains required for halo exchange
- Single-node performance measurements
- No direct measurement of communication overlap

## Next learning objectives

- mpi4py
- HDF5 scientific data storage
- MPI-enabled HDF5
- Distributed hyperslab writing
- Parallel readback and verification
- Checkpoint/restart