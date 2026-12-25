import numpy as np

def mishra_bird(x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    term1 = np.sin(y) * np.exp((1.0 - np.cos(x)) ** 2)
    term2 = np.cos(x) * np.exp((1.0 - np.sin(y)) ** 2)
    term3 = (x - y) ** 2
    return term1 + term2 + term3


if __name__ == "__main__":
    for pt in [(-3.130, -1.582), (-9.413, -7.865), (-5.393, -5.604)]:
        print(f"{pt} -> f={mishra_bird(*pt):.3f}")