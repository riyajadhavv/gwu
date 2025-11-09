# Assignment 6: Ant Colony Optimization (With & Without Evaporation)
# Console Version (Ant 4 auto path shown)

import numpy as np

# --- Graph Setup ---
graph = np.array([
    [0, 1, 4, 15],
    [1, 0, 8, 4],
    [4, 8, 0, 5],
    [15, 4, 5, 0]
])
num_nodes = len(graph)

alpha, beta, rho, Q = 1, 2, 0.1, 1.0  # rho = evaporation rate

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

def ant_walk(start, pheromone):
    path = [start]
    while len(path) < num_nodes:
        nxt = probabilistic_choice(path[-1], path, pheromone)
        path.append(nxt)
    path.append(start)
    return path

def update_pheromone(pheromone, all_paths, use_evap):
    pher = pheromone.copy()
    if use_evap:
        pher = (1 - rho) * pher  # evaporation
    for path in all_paths:
        L = path_length(path)
        deposit = Q / L
        for i in range(len(path)-1):
            a, b = path[i], path[i+1]
            pher[a][b] += deposit
            pher[b][a] += deposit
    return pher

# --- Manual Input for Ant Paths ---
print("Enter 3 paths (include return to start, e.g. 0 1 3 2 0):")
paths = []
for i in range(3):
    p = [int(x) for x in input(f"Ant {i+1}: ").split()]
    paths.append(p)
    print(f"Ant {i+1} length = {path_length(p)}")

# --- Initialize pheromone matrix ---
pheromone_init = np.ones((num_nodes, num_nodes))

# --- Case 1: Without Evaporation ---
pher_no_evap = update_pheromone(pheromone_init, paths, use_evap=False)

# --- Case 2: With Evaporation ---
pher_with_evap = update_pheromone(pheromone_init, paths, use_evap=True)

# --- Display Pheromone Matrices ---
print("\n=== WITHOUT EVAPORATION ===")
print(np.round(pher_no_evap, 3))

print("\n=== WITH EVAPORATION (rho = 0.1) ===")
print(np.round(pher_with_evap, 3))

# --- Ant 4 chooses path based on pheromone levels ---
ant4_no_evap = ant_walk(0, pher_no_evap)
ant4_with_evap = ant_walk(0, pher_with_evap)

print("\n=== ANT 4 PATH COMPARISON ===")
print(f"Without evaporation: path = {ant4_no_evap}, length = {path_length(ant4_no_evap)}")
print(f"With evaporation:    path = {ant4_with_evap}, length = {path_length(ant4_with_evap)}")

print("\nObservation:")
print("• Without evaporation: pheromone keeps accumulating, old paths dominate — Ant 4 follows same high-pheromone edges.")
print("• With evaporation: pheromone decays, encouraging exploration — Ant 4 may explore new or shorter paths.")
