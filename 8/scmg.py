import random

# ---------------------------
# BASIC SETUP
# ---------------------------
cities = ['A', 'B', 'C', 'D']
distance = {
    ('A', 'B'): 10, ('A', 'C'): 25, ('A', 'D'): 40,
    ('B', 'C'): 20, ('B', 'D'): 30, ('C', 'D'): 15
}

def route_distance(route):
    total = 0
    for i in range(len(route) - 1):
        total += distance[tuple(sorted((route[i], route[i + 1])))]
    total += distance[tuple(sorted((route[-1], route[0])))]
    return total

def fitness(route):
    return round(1 / route_distance(route), 4)

# ---------------------------
# POPULATION INITIALIZATION
# ---------------------------
def initialize_population(size=6):
    pop = []
    for _ in range(size):
        r = cities[:]
        random.shuffle(r)
        pop.append(r)
    return pop

# ---------------------------
# SELECTION METHODS
# ---------------------------
def roulette_selection(pop):
    fit = [fitness(r) for r in pop]
    total = sum(fit)
    probs = [f / total for f in fit]
    r = random.random()
    cum = 0
    for route, p in zip(pop, probs):
        cum += p
        if r <= cum:
            return route
    return pop[-1]

def tournament_selection(pop, k=2):
    chosen = random.sample(pop, k)
    return min(chosen, key=route_distance)

def rank_selection(pop):
    ranked = sorted(pop, key=route_distance)
    ranks = list(range(1, len(ranked) + 1))
    total = sum(ranks)
    probs = [r / total for r in ranks]
    r = random.random()
    cum = 0
    for route, p in zip(ranked, probs):
        cum += p
        if r <= cum:
            return route
    return ranked[-1]

# ---------------------------
# CROSSOVER METHODS
# ---------------------------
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
    fill = [x for x in p2 if x not in child]
    pos = 0
    for k in range(len(p1)):
        if child[k] is None:
            child[k] = fill[pos]
            pos += 1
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

# ---------------------------
# MUTATION METHODS
# ---------------------------
def swap_mutation(route):
    r = route[:]
    i, j = random.sample(range(len(r)), 2)
    r[i], r[j] = r[j], r[i]
    return r

def scramble_mutation(route):
    r = route[:]
    i, j = sorted(random.sample(range(len(r)), 2))
    subset = r[i:j]
    random.shuffle(subset)
    r[i:j] = subset
    return r

def inversion_mutation(route):
    r = route[:]
    i, j = sorted(random.sample(range(len(r)), 2))
    r[i:j] = reversed(r[i:j])
    return r

def insertion_mutation(route):
    r = route[:]
    i, j = random.sample(range(len(r)), 2)
    gene = r.pop(i)
    r.insert(j, gene)
    return r

# ---------------------------
# GENETIC ALGORITHM
# ---------------------------
def genetic_algorithm(selection_func, crossover_func, mutation_func, generations=8, pop_size=6):
    population = initialize_population(pop_size)
    print("\n=== INITIAL POPULATION ===")
    for r in population:
        print(f"{r} → Distance = {route_distance(r)} | Fitness = {fitness(r)}")

    best_route = min(population, key=route_distance)
    best_dist = route_distance(best_route)

    print("\n=== EVOLUTION START ===")
    for gen in range(1, generations + 1):
        new_pop = []
        for _ in range(pop_size):
            p1 = selection_func(population)
            p2 = selection_func(population)
            child = crossover_func(p1, p2)
            child = mutation_func(child)
            new_pop.append(child)

        population = new_pop
        gen_best = min(population, key=route_distance)
        gen_best_dist = route_distance(gen_best)

        if gen_best_dist < best_dist:
            best_route, best_dist = gen_best, gen_best_dist

        print(f"Gen {gen:02d}: Best Route = {gen_best} | Distance = {gen_best_dist} | Fitness = {fitness(gen_best)}")

    print("\n=== FINAL RESULT ===")
    print(f"Best Route Found: {best_route}")
    print(f"Total Distance: {best_dist}")
    print(f"Fitness: {fitness(best_route)}")

# ---------------------------
# USER MENU
# ---------------------------
if __name__ == "__main__":
    print("=== GENETIC ALGORITHM FOR TSP (MULTI-GENERATION) ===")

    print("\nSelection Methods: 1) Roulette  2) Tournament  3) Rank")
    s_choice = input("Choose selection (1-3): ").strip()
    selection_map = {'1': roulette_selection, '2': tournament_selection, '3': rank_selection}
    selection_func = selection_map.get(s_choice, tournament_selection)

    print("\nCrossover Methods: 1) Single Point  2) Two Point  3) Uniform  4) Order")
    c_choice = input("Choose crossover (1-4): ").strip()
    crossover_map = {'1': single_point_crossover, '2': two_point_crossover, '3': uniform_crossover, '4': order_crossover}
    crossover_func = crossover_map.get(c_choice, two_point_crossover)

    print("\nMutation Methods: 1) Swap  2) Scramble  3) Inversion  4) Insertion")
    m_choice = input("Choose mutation (1-4): ").strip()
    mutation_map = {'1': swap_mutation, '2': scramble_mutation, '3': inversion_mutation, '4': insertion_mutation}
    mutation_func = mutation_map.get(m_choice, scramble_mutation)

    generations = int(input("\nEnter number of generations (e.g. 8): ") or "8")

    genetic_algorithm(selection_func, crossover_func, mutation_func, generations=generations, pop_size=6)
