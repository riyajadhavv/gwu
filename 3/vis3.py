

import numpy as np
import matplotlib.pyplot as plt


def triangular(x, a, b, c):
    return np.maximum(0, np.minimum((x-a)/(b-a), np.minimum((c-x)/(c-b), 1)))

def trapezoidal(x, a, b, c, d):
    return np.maximum(0, np.minimum(np.minimum((x-a)/(b-a), 1), np.minimum((d-x)/(d-c), 1)))

def gaussian(x, mean, sigma):
    return np.exp(-((x-mean)**2) / (2*sigma**2))

def bell(x, a, b, c):
    return 1 / (1 + np.abs((x-c)/a)**(2*b))

def sigmoidal(x, a, c):
    return 1 / (1 + np.exp(-a*(x-c)))

def left_shoulder(x, a, b):
    return np.where(x <= a, 1, np.where(x >= b, 0, (b-x)/(b-a)))

def right_shoulder(x, a, b):
    return np.where(x <= a, 0, np.where(x >= b, 1, (x-a)/(b-a)))

def pi_shape(x, a, b, c, d):
    left = trapezoidal(x, a, b, c, d)
    right = trapezoidal(x, b, c, d, d+(d-b))
    return np.maximum(left, right)

def s_shape(x, a, b):
    return np.where(x <= a, 0, np.where(x >= b, 1,
                                        np.where(x < (a+b)/2, 2*((x-a)/(b-a))**2, 1-2*((b-x)/(b-a))**2)))

def z_shape(x, a, b):
    return 1 - s_shape(x, a, b)



print("Fuzzy Set Example: Rain Intensity Classification (mm/h)")
start = float(input("Enter minimum rain intensity: "))
end = float(input("Enter maximum rain intensity: "))
x = np.linspace(start, end, 500)


funcs = {
    1: ("Triangular", triangular, ["a", "b", "c"]),
    2: ("Trapezoidal", trapezoidal, ["a", "b", "c", "d"]),
    3: ("Gaussian", gaussian, ["mean", "sigma"]),
    4: ("Bell", bell, ["a", "b", "c"]),
    5: ("Sigmoidal", sigmoidal, ["a", "c"]),
    6: ("Left Shoulder", left_shoulder, ["a", "b"]),
    7: ("Right Shoulder", right_shoulder, ["a", "b"]),
    8: ("Pi Shape", pi_shape, ["a", "b", "c", "d"]),
    9: ("S-Shape", s_shape, ["a", "b"]),
    10: ("Z-Shape", z_shape, ["a", "b"])
}


for k, v in funcs.items():
    print(f"{k}. {v[0]}")
choice = int(input("Enter choice (1–10): "))

name, func, params = funcs.get(choice, (None, None, None))
if not func:
    print("Invalid choice.")
    exit()

values = list(map(float, input(f"Enter parameters {params}: ").split()))
y = func(x, *values)


plt.figure(figsize=(10, 6))
plt.plot(x, y, label=f"{name} MF", color="blue")
plt.title(f"{name} Membership Function for Rain Intensity")
plt.xlabel("Rain Intensity (mm/h)")
plt.ylabel("Membership Degree")
plt.legend()
plt.grid()
plt.show()
