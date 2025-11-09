import random
cities = ['A', 'B', 'C', 'D']
population_size = 4

distance = {
    ('A', 'B'): 10, ('A', 'C'): 25, ('A', 'D'): 40,
    ('B', 'C'): 20, ('B', 'D'): 30, ('C', 'D'): 15
}

def route_distance(route):
    """Calculate total distance of a route"""
    total = 0
    for i in range(len(route) - 1):
        pair = tuple(sorted((route[i], route[i + 1])))
        total += distance[pair]
    return total

def fitness(route):
    """Fitness = 1 / distance"""
    return round(1 / route_distance(route), 4)

def initialize_population():
    population = []
    for _ in range(population_size):
        route = cities[:]
        random.shuffle(route)
        population.append(route)
    return population


def roulette_selection(population):
    """Select based on fitness probability"""
    fitness_values = [fitness(r) for r in population]
    total = sum(fitness_values)
    probabilities = [f / total for f in fitness_values]
    r = random.random()
    cumulative = 0
    for route, prob in zip(population, probabilities):
        cumulative += prob
        if r <= cumulative:
            return route
    return population[-1]

def tournament_selection(population, k=2):
    """Pick k random routes, choose best"""
    chosen = random.sample(population, k)
    best = max(chosen, key=fitness)
    return best

def rank_selection(population):
    """Rank-based selection"""
    ranked = sorted(population, key=fitness)
    ranks = list(range(1, len(ranked) + 1))
    total = sum(ranks)
    probabilities = [r / total for r in ranks]
    r = random.random()
    cumulative = 0
    for route, prob in zip(ranked, probabilities):
        cumulative += prob
        if r <= cumulative:
            return route
    return ranked[-1]

def single_point_crossover(p1, p2):
    point = random.randint(1, len(p1) - 2)
    child = p1[:point]
    for c in p2:
        if c not in child:
            child.append(c)
    return child

def two_point_crossover(p1, p2):
    i, j = sorted(random.sample(range(len(p1)), 2))
    child = [None] * len(p1)
    child[i:j] = p1[i:j]
    pos = 0
    for c in p2:
        if c not in child:
            while child[pos] is not None:
                pos += 1
            child[pos] = c
    return child

def uniform_crossover(p1, p2):
    mask = [random.randint(0, 1) for _ in range(len(p1))]
    child = []
    for i in range(len(p1)):
        if mask[i] == 1 and p1[i] not in child:
            child.append(p1[i])
        elif mask[i] == 0 and p2[i] not in child:
            child.append(p2[i])
    for c in cities:
        if c not in child:
            child.append(c)
    return child

def order_crossover(p1, p2):
    i, j = sorted(random.sample(range(len(p1)), 2))
    child = [None] * len(p1)
    child[i:j] = p1[i:j]
    fill = [x for x in p2 if x not in child]
    pos = 0
    for k in range(len(p1)):
        if child[k] is None:
            child[k] = fill[pos]
            pos += 1
    return child


def swap_mutation(route):
    r = route[:]
    i, j = random.sample(range(len(r)), 2)
    r[i], r[j] = r[j], r[i]
    return r

def inversion_mutation(route):
    r = route[:]
    i, j = sorted(random.sample(range(len(r)), 2))
    r[i:j] = reversed(r[i:j])
    return r

def scramble_mutation(route):
    r = route[:]
    i, j = sorted(random.sample(range(len(r)), 2))
    subset = r[i:j]
    random.shuffle(subset)
    r[i:j] = subset
    return r

def insertion_mutation(route):
    r = route[:]
    i, j = random.sample(range(len(r)), 2)
    gene = r.pop(i)
    r.insert(j, gene)
    return r

if __name__ == "__main__":
    population = initialize_population()

    print("\n=== INITIAL POPULATION ===")
    for route in population:
        print(f"{route} → Distance = {route_distance(route)} | Fitness = {fitness(route)}")

    # ---- User chooses methods ----
    print("\nSelection Methods: 1) Roulette  2) Tournament  3) Rank")
    sel_choice = input("Enter selection method (1-3): ").strip()

    print("\nCrossover Methods: 1) Single Point  2) Two Point  3) Uniform  4) Order  ")
    cross_choice = input("Enter crossover method (1-5): ").strip()

    print("\nMutation Methods: 1) Swap  2) Inversion  3) Scramble  4) Insertion")
    mut_choice = input("Enter mutation method (1-4): ").strip()

    # ---- Method explanations ----
    sel_explain = {
        '1': "Roulette → Probability-based: higher fitness = higher chance",
        '2': "Tournament → Picks best out of random group",
        '3': "Rank → Based on ranked fitness order"
    }
    cross_explain = {
        '1': "Single Point → Split parents once & combine halves",
        '2': "Two Point → Mix two sections from both parents",
        '3': "Uniform → Random gene-by-gene mix using bitmask",
        '4': "Order → Keeps relative order from parents"
    }
    mut_explain = {
        '1': "Swap → Swaps two cities randomly",
        '2': "Inversion → Reverses a sub-sequence",
        '3': "Scramble → Randomly shuffles a segment",
        '4': "Insertion → Takes one city and inserts elsewhere"
    }

    # ---- Selection ----
    if sel_choice == '1':
        parent1 = roulette_selection(population)
        parent2 = roulette_selection(population)
        sel_method = "Roulette"
    elif sel_choice == '2':
        parent1 = tournament_selection(population)
        parent2 = tournament_selection(population)
        sel_method = "Tournament"
    else:
        parent1 = rank_selection(population)
        parent2 = rank_selection(population)
        sel_method = "Rank"

    print(f"\n=== SELECTION ({sel_method}) ===")
    print(f"{sel_explain[sel_choice]}")
    print(f"Parent 1: {parent1} → Distance = {route_distance(parent1)} | Fitness = {fitness(parent1)}")
    print(f"Parent 2: {parent2} → Distance = {route_distance(parent2)} | Fitness = {fitness(parent2)}")

    # ---- Crossover ----
    crossover_methods = {
        '1': ("Single Point", single_point_crossover),
        '2': ("Two Point", two_point_crossover),
        '3': ("Uniform", uniform_crossover),
        '4': ("Order", order_crossover),
        
    }
    cross_method, cross_func = crossover_methods.get(cross_choice, ("Single Point", single_point_crossover))
    child = cross_func(parent1, parent2)

    print(f"\n=== CROSSOVER ({cross_method}) ===")
    print(f"{cross_explain[cross_choice]}")
    print(f"Child: {child} → Distance = {route_distance(child)} | Fitness = {fitness(child)}")

    # ---- Mutation ----
    mutation_methods = {
        '1': ("Swap", swap_mutation),
        '2': ("Inversion", inversion_mutation),
        '3': ("Scramble", scramble_mutation),
        '4': ("Insertion", insertion_mutation),
    }
    mut_method, mut_func = mutation_methods.get(mut_choice, ("Swap", swap_mutation))
    mutated = mut_func(child)

    print(f"\n=== MUTATION ({mut_method}) ===")
    print(f"{mut_explain[mut_choice]}")
    print(f"Before: {child} → Distance = {route_distance(child)} | Fitness = {fitness(child)}")
    print(f"After : {mutated} → Distance = {route_distance(mutated)} | Fitness = {fitness(mutated)}")

    # ---- Final Output ----
    print("\n=== FINAL OFFSPRING ===")
    print(f"Final Route: {mutated} → Distance = {route_distance(mutated)} | Fitness = {fitness(mutated)}")
