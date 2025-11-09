
import numpy as np
import pandas as pd


def triangular(x, a, b, c):
    return np.maximum(0, np.minimum((x-a)/(b-a), np.minimum((c-x)/(c-b), 1)))

def gaussian(x, mean, sigma):
    return np.exp(-((x-mean)**2) / (2*sigma**2))


print("Fuzzy Set Example: Temperature Classification")
start = int(input("Enter start of universe (e.g. 0): "))
end = int(input("Enter end of universe (e.g. 50): "))
x = np.linspace(start, end, 10)  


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


data = {
    "x": np.round(x, 2),
    "A(x)": np.round(A, 2),
    "B(x)": np.round(B, 2),
    "A=B": equality,
    "A⊆B": subset,
    "A⊇B": superset,
    "¬A": np.round(complement_A, 2)
}

df = pd.DataFrame(data)
print("\n=== Relational Operations on Fuzzy Sets ===")
print(df.to_string(index=False))
