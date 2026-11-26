import numpy as np
import time
import h5py

from pathlib import Path

from python.cahn_hilliard_solver import (
    ch_step,
    total_free_energy,
)

from python.cahn_hilliard_energy import total_mass

# Simulation parameters
L = 1.0
N = 64
dz = L / N
dt = 1e-5
Nsteps = 5000

A = 1.0
x_alpha = 0.2
x_beta = 0.8
kappa = 1e-4
M = 1.0


# Initial condition
z = (np.arange(N) + 0.5) * dz

x = 0.5 + 0.01 * np.cos(2.0 * np.pi * z)

x_initial = x.copy()


# Initialize diagnostics
simulation_times = [0.0]

timings = []

energies = [total_free_energy(x, dz, A, x_alpha, x_beta, kappa)]

masses = [total_mass(x, dz)]

max_comp_change = []


parameters = {
    "dz": dz,
    "dt": dt,
    "A": A,
    "x_alpha": x_alpha,
    "x_beta": x_beta,
    "kappa": kappa,
    "M": M,
}


# Time integration
for step in range(1, Nsteps + 1):

    start = time.perf_counter()

    x_new = ch_step(x, **parameters)

    end = time.perf_counter()

    timings.append(end - start)

    simulation_times.append(step * dt)

    energies.append(total_free_energy(x_new, dz, A, x_alpha, x_beta, kappa))

    masses.append(total_mass(x_new, dz))

    max_comp_change.append(np.max(np.abs(x_new - x)))

    x = x_new


# Validate before writing
if not (z.shape == x_initial.shape == x.shape == (N,)):
    raise ValueError("Incompatible composition field shapes")

if not (len(simulation_times) == len(energies) == len(masses) == Nsteps + 1):
    raise ValueError("Incompatible state diagnostic sizes")

if not (len(timings) == len(max_comp_change) == Nsteps):
    raise ValueError("Incompatible timestep diagnostic sizes")


# Output path
output_path = Path("data/energy_history.h5")

output_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# HDF5 output
with h5py.File(output_path, "w") as f:

    mesh = f.create_group("mesh")
    mesh.create_dataset("z", data=z)

    fields = f.create_group("fields")
    fields.create_dataset("x_initial", data=x_initial)
    fields.create_dataset("x_final", data=x)

    diagnostics = f.create_group("diagnostics")

    diagnostics.create_dataset("time", data=simulation_times)

    diagnostics.create_dataset("energy", data=energies)

    diagnostics.create_dataset("mass", data=masses)

    diagnostics.create_dataset("max_change", data=max_comp_change)

    diagnostics.create_dataset("wall_time_per_step", data=timings)

    for key, value in parameters.items():
        f.attrs[key] = value

    f.attrs["N"] = N
    f.attrs["L"] = L
    f.attrs["Nsteps"] = Nsteps
    f.attrs["total_wall_time"] = sum(timings)


# Scientific diagnostics
print(f"Initial energy: {energies[0]:.12e}")

print(f"Final energy: {energies[-1]:.12e}")

print(f"Maximum energy increase: " f"{max(0.0, np.max(np.diff(energies))):.12e}")

print(f"Maximum mass error: " f"{np.max(np.abs(np.asarray(masses) - masses[0])):.12e}")

print(f"Physical simulation time: {simulation_times[-1]}")

print(f"Solver runtime: {sum(timings):.6f} s")

print(f"Output saved to: {output_path}")
