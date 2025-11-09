# Assignment 5: Grey Wolf Optimizer (Console Version)
# Example: Rosenbrock Function Minimization

import numpy as np
import pandas as pd

# --- Parameters ---
NUM_WOLVES = 8
DIM = 2
LOW, HIGH = -5, 5
MAX_ITERS = 20

# --- Objective Function ---
def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2
"""
def sphere(x):
    return np.sum(x**2)

    fitness = np.apply_along_axis(sphere, 1, positions)

"""


# --- Initialize Wolves ---
positions = np.random.uniform(LOW, HIGH, (NUM_WOLVES, DIM))

# --- GWO Main Loop ---
for gen in range(MAX_ITERS):
    fitness = np.apply_along_axis(rosenbrock, 1, positions)
    sorted_idx = np.argsort(fitness)
    alpha, beta, delta = positions[sorted_idx[:3]]
    alpha_fit, beta_fit, delta_fit = fitness[sorted_idx[:3]]

    a = 2 - 2 * (gen / MAX_ITERS)
    new_positions = []
    for i in range(NUM_WOLVES):
        X = positions[i]
        for leader in [alpha, beta, delta]:
            r1, r2 = np.random.rand(), np.random.rand()
            A = 2 * a * r1 - a
            C = 2 * r2
            D = abs(C * leader - X)
            X = leader - A * D
        X = np.clip(X, LOW, HIGH)
        new_positions.append(X)
    positions = np.array(new_positions)

    # --- Display Progress in Table ---
    df = pd.DataFrame({
        "Wolf": range(1, NUM_WOLVES+1),
        "x1": np.round(positions[:,0], 3),
        "x2": np.round(positions[:,1], 3),
        "Fitness": np.round(np.apply_along_axis(rosenbrock, 1, positions), 6)
    })
    print(f"\n=== Iteration {gen+1} ===")
    print(df.to_string(index=False))
    print(f"Alpha Fitness: {alpha_fit:.6f}, Beta: {beta_fit:.6f}, Delta: {delta_fit:.6f}")

# --- Final Output ---
best_idx = np.argmin(np.apply_along_axis(rosenbrock, 1, positions))
best_pos = positions[best_idx]
print("\nGWO Finished.")
print(f"Best Position: x1={best_pos[0]:.4f}, x2={best_pos[1]:.4f}")
print(f"Best Fitness: {rosenbrock(best_pos):.6f}")
