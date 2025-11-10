
import numpy as np
import matplotlib.pyplot as plt

NUM_WOLVES = 8
DIM = 2
LOW, HIGH = -5, 5
MAX_ITERS = 20


def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

def prey_position(t, step=0.5, box=[-4, 4, -4, 4]):
    xmin, xmax, ymin, ymax = box
    perimeter = 2 * ((xmax - xmin) + (ymax - ymin))
    dist = (t * step) % perimeter
    if dist < (xmax - xmin):  return np.array([xmin + dist, ymin])
    dist -= (xmax - xmin)
    if dist < (ymax - ymin):  return np.array([xmax, ymin + dist])
    dist -= (ymax - ymin)
    if dist < (xmax - xmin):  return np.array([xmax - dist, ymax])
    dist -= (xmax - xmin)
    return np.array([xmin, ymax - dist])


positions = np.random.uniform(LOW, HIGH, (NUM_WOLVES, DIM))


for gen in range(MAX_ITERS):
    fitness = np.apply_along_axis(rosenbrock, 1, positions)
    sorted_idx = np.argsort(fitness)
    alpha, beta, delta = positions[sorted_idx[:3]]
    prey_xy = prey_position(gen)

    a = 2 - 2 * (gen / MAX_ITERS)
    new_positions = []

    for i in range(NUM_WOLVES):
        X = positions[i]
        for leader in [alpha, beta, delta, prey_xy]:
            r1, r2 = np.random.rand(), np.random.rand()
            A = 2 * a * r1 - a
            C = 2 * r2
            D = abs(C * leader - X)
            X = leader - A * D
        X = np.clip(X, LOW, HIGH)
        new_positions.append(X)
    positions = np.array(new_positions)

    plt.figure(figsize=(6,5))
    plt.scatter(positions[:,0], positions[:,1], c='red', s=60, label='Other Wolves')
    plt.scatter(alpha[0], alpha[1], c='blue', s=120, marker='*', label='Alpha (Best)')
    plt.scatter(beta[0], beta[1], c='orange', s=100, marker='D', label='Beta (2nd Best)')
    plt.scatter(delta[0], delta[1], c='green', s=100, marker='s', label='Delta (3rd Best)')
    plt.scatter(prey_xy[0], prey_xy[1], c='black', s=150, marker='X', label='Prey (Target)')
    plt.xlim(LOW-0.5, HIGH+0.5)
    plt.ylim(LOW-0.5, HIGH+0.5)
    plt.title(f"GWO Generation {gen+1}")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend(loc='upper right')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

best_idx = np.argmin(np.apply_along_axis(rosenbrock, 1, positions))
best_pos = positions[best_idx]
print("\nGWO Finished.")
print(f"Best Position: x1={best_pos[0]:.4f}, x2={best_pos[1]:.4f}")
print(f"Best Fitness: {rosenbrock(best_pos):.6f}")

"""
# --- Objective Function (Sphere) ---
def sphere(x):
    return np.sum(x**2)
fitness = np.apply_along_axis(sphere, 1, positions)
best_idx = np.argmin(np.apply_along_axis(sphere, 1, positions))
best_pos = positions[best_idx]
print(f"Best Fitness: {sphere(best_pos):.6f}")

"""