import numpy as np

from python.microelasticity import cubic_stiffness

from python.spectral_elasticity import (
    reconstruct_elastic_fields,
    build_kernel_grid,
    elastic_energy,
)

# ============================================================
# 1. Material parameters
# ============================================================

E = 200e9
nu = 0.3
eps0 = 0.01

# Shear modulus
G = E / (2.0 * (1.0 + nu))

# Bulk modulus
K = E / (3.0 * (1.0 - 2.0 * nu))

# First Lamé parameter
lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

# Isotropic stiffness constants
C11 = lam + 2.0 * G
C12 = lam
C44 = G

C = cubic_stiffness(C11, C12, C44)

eigenstrain = eps0 * np.eye(3)

Nx = 33
Ny = 33

Lx = 1e-6
Ly = 1e-6

dx = Lx / Nx
dy = Ly / Ny

x = np.arange(Nx) * dx
y = np.arange(Ny) * dy

X, Y = np.meshgrid(x, y, indexing="ij")

theta_mean = 0.5
amplitude = 0.1

wave_number = 2.0 * np.pi / Lx

cosine = np.cos(wave_number * X)
sine = np.sin(wave_number * X)

theta = theta_mean + amplitude * cosine

displacement, strain, stress = reconstruct_elastic_fields(theta, C, eigenstrain, Lx, Ly)

strain_amplitude = (1.0 + nu) / (1.0 - nu) * eps0 * amplitude

stress_amplitude = -E / (1.0 - nu) * eps0 * amplitude

displacement_amplitude = strain_amplitude / wave_number

displacement_exact = np.zeros((Nx, Ny, 3))

displacement_exact[..., 0] = displacement_amplitude * sine

strain_exact = np.zeros((Nx, Ny, 3, 3))

strain_exact[..., 0, 0] = eps0 * theta_mean + strain_amplitude * cosine

strain_exact[..., 1, 1] = eps0 * theta_mean

strain_exact[..., 2, 2] = eps0 * theta_mean

stress_exact = np.zeros((Nx, Ny, 3, 3))

stress_exact[..., 1, 1] = stress_amplitude * cosine
stress_exact[..., 2, 2] = stress_amplitude * cosine

local_eigenstrain = theta[..., None, None] * eigenstrain

elastic_strain = strain - local_eigenstrain

energy_real = 0.5 * np.mean(np.einsum("xyij,xyij->xy", stress, elastic_strain))

B = build_kernel_grid(C, eigenstrain, Nx, Ny, Lx, Ly)

energy_fourier = elastic_energy(theta, B)

B_iso = 2.0 * E / (1.0 - nu) * eps0**2

energy_exact = 0.25 * B_iso * amplitude**2

displacement_error = np.max(np.abs(displacement - displacement_exact))

strain_error = np.max(np.abs(strain - strain_exact))

stress_error = np.max(np.abs(stress - stress_exact))

energy_error = abs(energy_real - energy_fourier) / abs(energy_fourier)

print("\n========== MATERIAL PARAMETERS ==========")

print(f"Young's modulus: {E / 1e9:.6f} GPa")
print(f"Poisson's ratio: {nu:.6f}")
print(f"Bulk modulus: {K / 1e9:.6f} GPa")
print(f"Shear modulus: {G / 1e9:.6f} GPa")
print(f"Lambda: {lam / 1e9:.6f} GPa")

print("\n========== DISPLACEMENT ==========")

print("Numerical maximum (nm):", np.max(np.abs(displacement)) * 1e9)

print("Analytical grid maximum (nm):", np.max(np.abs(displacement_exact)) * 1e9)

print("Analytical continuous amplitude (nm):", displacement_amplitude * 1e9)

print("Maximum absolute error (nm):", displacement_error * 1e9)

print("\n========== STRAIN ==========")

print("Mean epsilon_11:", np.mean(strain[..., 0, 0]))

print("Mean epsilon_22:", np.mean(strain[..., 1, 1]))

print("Mean epsilon_33:", np.mean(strain[..., 2, 2]))

print("Maximum absolute error:", strain_error)

print("\n========== STRESS ==========")

print("Maximum |sigma_11| (MPa):", np.max(np.abs(stress[..., 0, 0])) / 1e6)

print("Maximum |sigma_22| (MPa):", np.max(np.abs(stress[..., 1, 1])) / 1e6)

print("Maximum |sigma_33| (MPa):", np.max(np.abs(stress[..., 2, 2])) / 1e6)

print("Maximum absolute error (Pa):", stress_error)

print("\n========== ELASTIC ENERGY ==========")

print(f"Real-space energy: {energy_real:.10f} J/m³")
print(f"Fourier energy:    {energy_fourier:.10f} J/m³")
print(f"Analytical energy: {energy_exact:.10f} J/m³")

print(f"Relative energy error: {energy_error:.6e}")
