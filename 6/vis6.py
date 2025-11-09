# Assignment 6: Ant Colony Optimization (With & Without Evaporation)
# Visual Version (Bar Graph Comparison + Ant 4 Decision)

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
alpha, beta, rho, Q = 1, 2, 0.1, 1.0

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

def update_pheromone(pheromone, all_paths, use_evap):
    pher = pheromone.copy()
    if use_evap:
        pher = (1 - rho) * pher
    for path in all_paths:
        L = path_length(path)
        deposit = Q / L
        for i in range(len(path)-1):
            a, b = path[i], path[i+1]
            pher[a][b] += deposit
            pher[b][a] += deposit
    return pher

# --- Manual Input Paths ---
print("Enter 3 paths (include return, e.g. 0 1 3 2 0):")
paths = [[int(x) for x in input(f"Ant {i+1}: ").split()] for i in range(3)]
for i, p in enumerate(paths):
    print(f"Ant {i+1} length = {path_length(p)}")

# --- Initialize Pheromone Matrices ---
pher_init = np.ones((num_nodes, num_nodes))
pher_no_evap = update_pheromone(pher_init, paths, use_evap=False)
pher_with_evap = update_pheromone(pher_init, paths, use_evap=True)

# --- Ant 4 Decision ---
path_no_evap = ant_walk(0, pher_no_evap, seed=42)
path_with_evap = ant_walk(0, pher_with_evap, seed=100)

print("\n=== ANT 4 COMPARISON ===")
print(f"Without evaporation: path = {[int(x) for x in path_no_evap]}, length = {path_length(path_no_evap)}")
print(f"With evaporation:    path = {[int(x) for x in path_with_evap]}, length = {path_length(path_with_evap)}")

# --- Prepare Data for Bar Graphs ---
edges, val_no_evap, val_with_evap = [], [], []
for i in range(num_nodes):
    for j in range(i+1, num_nodes):
        if graph[i][j] > 0:
            edges.append(f"{i}-{j}")
            val_no_evap.append(pher_no_evap[i][j])
            val_with_evap.append(pher_with_evap[i][j])

# --- Bar Graph Comparison ---
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.bar(edges, val_no_evap, color='orange')
plt.title("Without Evaporation")
plt.xlabel("Edges")
plt.ylabel("Pheromone Level")
plt.ylim(0.9, max(val_no_evap) + 0.2)

plt.subplot(1, 2, 2)
plt.bar(edges, val_with_evap, color='teal')
plt.title("With Evaporation (ρ = 0.1)")
plt.xlabel("Edges")
plt.ylim(0.9, max(val_no_evap) + 0.2)

plt.suptitle("Comparison of Pheromone Levels (With vs Without Evaporation)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

print("\nObservation:")
print("• Without evaporation: pheromone accumulates, old paths dominate.")
print("• With evaporation: pheromone decays, encouraging new path exploration.")
