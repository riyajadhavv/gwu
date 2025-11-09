import numpy as np
import matplotlib.pyplot as plt
import random

SWARM_SIZE = 8
DIM = 2
LOW, HIGH = -5.0, 5.0
MAX_ITERS = 20
W = 0.7
C1 = 1.5
C2 = 1.5

def rosenbrock(x):
    a, b = 1.0, 100.0
    return (a - x[0])**2 + b * (x[1] - x[0]**2)**2


pos = np.zeros((SWARM_SIZE, DIM))
print("Enter initial positions for 8 particles (x1 and x2 between -5 and 5):")
for i in range(SWARM_SIZE):
    x1 = float(input(f"Particle {i+1} (x1): "))
    x2 = float(input(f"Particle {i+1} (x2): "))
    pos[i] = [x1, x2]

vel = np.random.uniform(-0.5, 0.5, (SWARM_SIZE, DIM))
pbest_pos = pos.copy()
pbest_val = np.array([rosenbrock(p) for p in pos])
gbest_idx = np.argmin(pbest_val)
gbest_pos = pbest_pos[gbest_idx].copy()
gbest_val = pbest_val[gbest_idx]


trajectories = np.zeros((MAX_ITERS + 1, SWARM_SIZE, DIM))
trajectories[0] = pos.copy()


for gen in range(MAX_ITERS):
    fitness = np.array([rosenbrock(p) for p in pos])
    improved = fitness < pbest_val
    pbest_pos[improved] = pos[improved]
    pbest_val[improved] = fitness[improved]

    best_idx = np.argmin(pbest_val)
    if pbest_val[best_idx] < gbest_val:
        gbest_val = pbest_val[best_idx]
        gbest_pos = pbest_pos[best_idx].copy()


    r1, r2 = np.random.rand(SWARM_SIZE, DIM), np.random.rand(SWARM_SIZE, DIM)
    vel = W * vel + C1 * r1 * (pbest_pos - pos) + C2 * r2 * (gbest_pos - pos)
    pos += vel
    pos = np.clip(pos, LOW, HIGH)
    trajectories[gen+1] = pos.copy()


plt.figure(figsize=(7,6))
colors = plt.cm.get_cmap("tab10", SWARM_SIZE)
for i in range(SWARM_SIZE):
    traj = trajectories[:, i, :]
    plt.plot(traj[:,0], traj[:,1], marker='o', markersize=3, color=colors(i))
    plt.scatter(traj[0,0], traj[0,1], marker='s', color=colors(i), s=30, alpha=0.7)  # Start
    plt.scatter(traj[-1,0], traj[-1,1], marker='*', color=colors(i), s=70, edgecolor='k')  # End
"""Sphere Function
def sphere(x):
    return np.sum(x**2)

    all rosenbrock(p) calls to sphere(p)
Booth Function
    def booth(x):
    return (x[0] + 2*x[1] - 7)**2 + (2*x[0] + x[1] - 5)**2
    all rosenbrock(p) calls to booth(p)

    def rastrigin(x):
    return 10*len(x) + np.sum(x**2 - 10*np.cos(2*np.pi*x))

    def ackley(x):
    a, b, c = 20, 0.2, 2*np.pi
    n = len(x)
    s1 = np.sum(x**2)
    s2 = np.sum(np.cos(c*x))
    return -a*np.exp(-b*np.sqrt(s1/n)) - np.exp(s2/n) + a + np.e

"""


plt.title("PSO Particle Trajectories (User Input)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.xlim(LOW-1, HIGH+1)
plt.ylim(LOW-1, HIGH+1)
plt.grid(True, linestyle=":")
plt.tight_layout()
plt.show()

print("\nPSO Finished.")
print(f"Global Best Value: {gbest_val:.8f}")
print(f"Global Best Position: x1 = {gbest_pos[0]:.4f}, x2 = {gbest_pos[1]:.4f}")
