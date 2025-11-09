

import numpy as np
import matplotlib.pyplot as plt

def triangular(x, a, b, c):
    return np.maximum(0, np.minimum((x-a)/(b-a), np.minimum((c-x)/(c-b), 1)))

def gaussian(x, mean, sigma):
    return np.exp(-((x-mean)**2) / (2*sigma**2))


print("Fuzzy Set Example: Temperature Classification")
start = int(input("Enter start of universe (e.g. 0): "))
end = int(input("Enter end of universe (e.g. 50): "))
x = np.linspace(start, end, 500)


def create_set(name):
    print(f"\nChoose Membership Function for Set {name}:")
    print("1. Triangular\n2. Gaussian")
    choice = int(input("Enter choice (1/2): "))
    if choice == 1:
        a, b, c = map(float, input("Enter a, b, c: ").split())
        return triangular(x, a, b, c)
    else:
        mean, sigma = map(float, input("Enter mean, sigma: ").split())
        return gaussian(x, mean, sigma)


A = create_set("A")
B = create_set("B")


equality = np.isclose(A, B, atol=0.05).astype(int)
subset = (A <= B).astype(int)
superset = (A >= B).astype(int)
complement_A = 1 - A


titles = [
    "Fuzzy Sets A & B",
    "Relational Equality (A = B ?)",
    "Subset / Superset Relations",
    "Complement of A"
]

data = [
    (A, B),
    (equality,),
    (subset, superset),
    (A, complement_A)
]

colors = [
    ("blue", "red"),
    ("purple",),
    ("green", "orange"),
    ("blue", "brown")
]

labels = [
    ("Set A", "Set B"),
    ("A = B?",),
    ("A ⊆ B", "A ⊇ B"),
    ("A", "¬A")
]

plt.figure(figsize=(12, 10))
for i in range(4):
    plt.subplot(2, 2, i + 1)
    for j, y in enumerate(data[i]):
        plt.plot(x, y, label=labels[i][j], color=colors[i][j])
    plt.title(titles[i])
    plt.xlabel("Universe")
    plt.ylabel("Membership Degree / Result (0 or 1)")
    plt.legend()
    plt.grid()

plt.tight_layout()
plt.show()
