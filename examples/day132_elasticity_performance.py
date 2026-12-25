from itertools import product

from python.elasticity_performance import benchmark_elasticity

ratios = [1.0, 1.5, 3.0]

references = [
    "matrix",
    "midpoint",
    "precipitate",
]

omegas = [1.0, 0.5]

for ratio, reference, omega in product(ratios, references, omegas):
    result = benchmark_elasticity(ratio, reference, omega)
    print(
        f"ratio={ratio:.4f} | "
        f"reference = {reference:12s} | "
        f"omega = {omega:.2f} | "
        f"converged = {result['converged']} | "
        f"iterations = {str(result['iterations']):4s} | "
        f"time={result['elapsed_s']} s "
    )
