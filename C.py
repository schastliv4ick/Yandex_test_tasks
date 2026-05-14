
import numpy as np
from scipy.optimize import minimize_scalar

# Координаты: O=(0,0), A=(-1800,0), V=(160,150), B=(0,2100)

# Фаза 1: Проспект(A→O) + Бульвар(O→(0,y)) + откр.территория((0,y)→V)
def phase1(y):
    return 1800/1.7 + y/2.0 + np.sqrt(160**2 + (150-y)**2)/1.2

# Фаза 2: откр.территория(V→(0,y)) + Бульвар((0,y)→B)
def phase2(y):
    return np.sqrt(160**2 + (y-150)**2)/1.2 + (2100-y)/2.3

t1 = minimize_scalar(phase1, bounds=(0, 150), method='bounded').fun
t2 = minimize_scalar(phase2, bounds=(150, 2100), method='bounded').fun

print(round(t1 + t2, 2))  # 2202.06