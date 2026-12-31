# Day 138: Nonblocking MPI diffusion

## Concepts

- MPI_Isend
- MPI_Irecv
- MPI_Request
- MPI_Waitall
- Periodic halo exchange
- Communication-computation overlap

## Scientific verification

- Discrete analytical Fourier-mode solution.
- Conservation of integrated composition.
- Agreement across MPI process counts.
- Uniform composition invariance.

## Results

Record actual CTest results and numerical errors.

## Limitations

- One-dimensional periodic domain.
- Constant diffusivity.
- Empty MPI ranks are rejected.
- Actual communication overlap not measured.

## Next step

Benchmark blocking and nonblocking halo exchange.