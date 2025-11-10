
import numpy as np


def triangular(x, a, b, c):
    """Triangular membership function"""
    return np.maximum(0, np.minimum((x - a) / (b - a), np.minimum((c - x) / (c - b), 1)))

def gaussian(x, mean, sigma):
    """Gaussian membership function"""
    return np.exp(-((x - mean)**2) / (2 * sigma**2))


print("Fuzzy Set Example: Temperature Classification")
start = int(input("Enter start of universe (e.g. 0): "))
end = int(input("Enter end of universe (e.g. 50): "))
x = np.linspace(start, end, 11)  


def create_set(name):
    print(f"\nChoose Membership Function for Set {name}:")
    print("1. Triangular\n2. Gaussian")
    choice = int(input("Enter choice (1/2): "))

    if choice == 1:
        a, b, c = map(float, input("Enter parameters a, b, c: ").split())
        values = triangular(x, a, b, c)
    else:
        mean, sigma = map(float, input("Enter mean and sigma: ").split())
        values = gaussian(x, mean, sigma)
    
    print(f"\nMembership values for Set {name}:")
    for i in range(len(x)):
        print(f"x = {x[i]:.1f} --> u{name}(x) = {values[i]:.2f}")
    return values


A = create_set("A")
B = create_set("B")


union = np.maximum(A, B)
intersection = np.minimum(A, B)
complement_A = 1 - A
difference = np.minimum(A, 1 - B)


print("\n=== Fuzzy Operations Results ===")
print("x\tA(x)\tB(x)\tA Union B\tA Intersection B\t ComplementA\tA difference B")
print("-" * 80)
for i in range(len(x)):
    print(f"{x[i]:.1f}\t{A[i]:.2f}\t{B[i]:.2f}\t{union[i]:.2f}\t\t{intersection[i]:.2f}\t\t\t\t{complement_A[i]:.2f}\t\t\t{difference[i]:.2f}")
