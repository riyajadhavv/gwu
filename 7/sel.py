import numpy as np
import random

cities = ['A', 'B', 'C', 'D']


distance = {
    ('A','B'): 10, ('A','C'): 15, ('A','D'): 20,
    ('B','C'): 35, ('B','D'): 25,
    ('C','D'): 30
}

def get_distance(a, b):
    if (a, b) in distance: return distance[(a, b)]
    if (b, a) in distance: return distance[(b, a)]
    return 0

POP_SIZE = 6
def create_population():
    return [random.sample(cities, len(cities)) for _ in range(POP_SIZE)]

population = create_population()

def route_length(route):
    total = 0
    for i in range(len(route)-1):
        total += get_distance(route[i], route[i+1])
    total += get_distance(route[-1], route[0])  
    return total

fitness_values = [1 / route_length(r) for r in population]

print("\n=== INITIAL POPULATION (Random Routes) ===")
for i, r in enumerate(population):
    print(f"{i+1}. {r} → Distance = {1/fitness_values[i]:.1f}, Fitness = {fitness_values[i]:.4f}")
print()

def canonical_selection(pop, fit, k=3):
    idx = np.argsort(fit)[::-1][:k]
    return [pop[i] for i in idx]

def roulette_selection(pop, fit, k=3):
    probs = fit / np.sum(fit)
    chosen = np.random.choice(len(pop), size=k, p=probs)
    return [pop[i] for i in chosen]

def rank_selection(pop, fit, k=3):
    ranks = np.argsort(np.argsort(fit))
    probs = (ranks + 1) / np.sum(ranks + 1)
    chosen = np.random.choice(len(pop), size=k, p=probs)
    return [pop[i] for i in chosen]

def tournament_selection(pop, fit, k=3, size=3):
    chosen = []
    for _ in range(k):
        contenders = random.sample(range(len(pop)), size)
        best = max(contenders, key=lambda i: fit[i])
        chosen.append(pop[best])
    return chosen

def random_selection(pop, k=3):
    return random.sample(pop, k)

def display_selection(name, selected_routes):
    print(f"\n{name}:")
    for r in selected_routes:
        dist = route_length(r)
        fit = 1 / dist
        print(f"  {r} → Distance = {dist:.1f}, Fitness = {fit:.4f}")


print("=== SELECTION METHODS SHOWCASE (TSP) ===")
display_selection("1️⃣ Canonical Selection", canonical_selection(population, fitness_values))
display_selection("2️⃣ Roulette Wheel Selection", roulette_selection(population, fitness_values))
display_selection("3️⃣ Rank-Based Selection", rank_selection(population, fitness_values))
display_selection("4️⃣ Tournament Selection", tournament_selection(population, fitness_values))
display_selection("5️⃣ Random Selection", random_selection(population))

print("\n=== EXPLANATION ===")
print("• Canonical → Picks the best (shortest routes) deterministically.")
print("• Roulette Wheel → Probability ∝ Fitness, so shorter routes are more likely.")
print("• Rank-Based → Balances selection by ranking routes instead of raw fitness.")
print("• Tournament → Random groups compete, the fittest in each wins.")
print("• Random → Ignores fitness, keeps diversity in the population.")
