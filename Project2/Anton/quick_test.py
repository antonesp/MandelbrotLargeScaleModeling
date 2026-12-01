import numpy as np

base = 500**3

cores = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96]
for i in cores:
    print(i, np.round((base * i) ** (1 / 3)))