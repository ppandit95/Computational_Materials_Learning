# Day 135: MPI point-to-point communication

## Concepts

- Blocking send and receive
- Message tags and status
- Communication deadlocks
- MPI_Sendrecv
- Periodic process topology
- Ghost-cell exchange

## Scientific application

Neighbouring MPI ranks exchange boundary
values before evaluating finite-difference
stencils.

## Verification

Record actual unit and MPI integration
test results.

## Limitations

- Uniform local domain sizes
- One-dimensional decomposition
- Scalar boundary values
- Blocking communication
- No communication/computation overlap

## Next step

MPI collective communication.