# Assignment 6: Ant Colony Optimization (With & Without Evaporation)
# Final Visual + Console Version (Perfect Layout, No Overlap)

import numpy as np
import matplotlib.pyplot as plt

# --- Graph Setup ---
graph = np.array([
    [0, 1, 4, 15],
    [1, 0, 8, 4],
    [4, 8, 0, 5],
    [15, 4, 5, 0]
])
num_nodes = len(graph)
alpha, beta, rho, Q = 1, 1, 0.1, 1.0

# --- Helper Functions ---
def path_length(path):
    return sum(graph[path[i]][path[i+1]] for i in range(len(path)-1))

def probabilistic_choice(current, visited, pheromone):
    nums, nodes = [], []
    for j in range(num_nodes):
        if graph[current][j] > 0 and j not in visited:
            tau = pheromone[current][j] ** alpha
            eta = (1 / graph[current][j]) ** beta
            nums.append(tau * eta)
            nodes.append(j)
    probs = np.array(nums) / sum(nums)
    return np.random.choice(nodes, p=probs)

def ant_walk(start, pheromone, seed=None):
    if seed: np.random.seed(seed)
    path = [start]
    while len(path) < num_nodes:
        nxt = probabilistic_choice(path[-1], path, pheromone)
        path.append(nxt)
    path.append(start)
    return path

def update_pheromone(paths, pheromone, evap=False):
    pher = pheromone.copy()
    if evap: pher = (1 - rho) * pher
    for path in paths:
        L = path_length(path)
        d = Q / L
        for i in range(len(path)-1):
            a, b = path[i], path[i+1]
            pher[a][b] += d
            pher[b][a] += d
    return pher

# --- Input Paths for 3 Ants ---
print("Enter 3 paths (include return, e.g. 0 1 3 2 0):")
paths = [[int(x) for x in input(f"Ant {i+1}: ").split()] for i in range(3)]
for i, p in enumerate(paths):
    print(f"Ant {i+1} length = {path_length(p)}")

# --- Pheromone Updates ---
pher_init = np.ones((num_nodes, num_nodes))
pher_no = update_pheromone(paths, pher_init, evap=False)
pher_ev = update_pheromone(paths, pher_init, evap=True)

# --- Ant 4’s Decision ---
path_no = ant_walk(0, pher_no, seed=42)
path_ev = ant_walk(0, pher_ev, seed=100)

# --- Output Comparison ---
print("\n=== ANT 4 COMPARISON ===")
print(f"Without evaporation: path = {[int(x) for x in path_no]}, length = {path_length(path_no)}")
print(f"With evaporation:    path = {[int(x) for x in path_ev]}, length = {path_length(path_ev)}")

print("\n=== PHEROMONE MATRICES ===")
print("\nWithout evaporation:\n", np.round(pher_no, 3))
print("\nWith evaporation (ρ = 0.1):\n", np.round(pher_ev, 3))

print("\nObservation:")
print("• Without evaporation: pheromone accumulates, Ant 4 repeats strong trails (exploitation).")
print("• With evaporation: pheromone decays, Ant 4 explores new paths (exploration).")

# --- Visualization (Perfect Layout with External Colorbar) ---
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
titles = ['Without Evaporation', 'With Evaporation (ρ=0.1)']

# Plot both matrices
for ax, data, title in zip(axs, [pher_no, pher_ev], titles):
    im = ax.imshow(data, cmap='coolwarm', vmin=np.min(pher_ev), vmax=np.max(pher_no))
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(num_nodes))
    ax.set_yticks(range(num_nodes))
    ax.set_xlabel("To Node")
    ax.set_ylabel("From Node")
    for i in range(num_nodes):
        for j in range(num_nodes):
            ax.text(j, i, f"{data[i,j]:.2f}", ha='center', va='center', fontsize=9)

# Create separate axis for colorbar outside the subplots
cbar_ax = fig.add_axes([0.92, 0.2, 0.02, 0.6])  # [left, bottom, width, height]
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label("Pheromone Level", fontsize=10)

plt.suptitle("Pheromone Matrices Comparison", fontsize=13, fontweight='bold')
plt.subplots_adjust(left=0.07, right=0.9, wspace=0.3)
plt.show()
