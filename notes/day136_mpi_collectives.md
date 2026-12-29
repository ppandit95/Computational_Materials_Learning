# Day 136: MPI collective communication

## Concepts

- MPI_Bcast
- MPI_Reduce
- MPI_Allreduce
- MPI_SUM, MPI_MAX and MPI_MIN
- Uneven domain decomposition

## Scientific experiment

Calculate the global double-well chemical
free energy of a 16-point composition field.

Analytical energy: 0.5333251953125 J
Maximum composition: 0.9375

## Verification

Record actual doctest and CTest results.

## Scientific invariants

- Global energy is decomposition independent
  within floating-point tolerance.
- Every rank receives the global maximum.
- Each physical grid point is counted once.

## Limitations

- One-dimensional static field.
- No gradient or elastic energy.
- No time integration or performance benchmark.

## Next step

Generalized domain decomposition and
collective communication edge cases.