from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GDConfig:
    lr: float = 0.002
    steps: int = 400
    eps: float = 1e-6
    grad_clip: float = 50.0
    bounds_x: tuple[float, float] = (-10.0, 0.0)
    bounds_y: tuple[float, float] = (-10.0, 0.0)


def mishra_bird(x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    term1 = np.sin(y) * np.exp((1.0 - np.cos(x)) ** 2)
    term2 = np.cos(x) * np.exp((1.0 - np.sin(y)) ** 2)
    term3 = (x - y) ** 2
    return term1 + term2 + term3


def finite_diff_grad(x: float, y: float, eps: float = 1e-6) -> np.ndarray:
    df_dx = (mishra_bird(x + eps, y) - mishra_bird(x - eps, y)) / (2.0 * eps)
    df_dy = (mishra_bird(x, y + eps) - mishra_bird(x, y - eps)) / (2.0 * eps)
    return np.array([df_dx, df_dy], dtype=float)


def run_gradient_descent(start: tuple[float, float], cfg: GDConfig) -> dict[str, np.ndarray]:
    x, y = float(start[0]), float(start[1])
    xs, ys, fs, grad_norms = [x], [y], [float(mishra_bird(x, y))], []

    for _ in range(cfg.steps):
        grad = finite_diff_grad(x, y, eps=cfg.eps)
        norm = float(np.linalg.norm(grad))
        grad_norms.append(norm)

        if cfg.grad_clip > 0 and norm > cfg.grad_clip:
            grad = grad * (cfg.grad_clip / norm)

        x = float(np.clip(x - cfg.lr * grad[0], cfg.bounds_x[0], cfg.bounds_x[1]))
        y = float(np.clip(y - cfg.lr * grad[1], cfg.bounds_y[0], cfg.bounds_y[1]))

        xs.append(x)
        ys.append(y)
        fs.append(float(mishra_bird(x, y)))

    grad_norms.append(float(np.linalg.norm(finite_diff_grad(x, y, eps=cfg.eps))))
    return {
        "x": np.array(xs),
        "y": np.array(ys),
        "f": np.array(fs),
        "grad_norm": np.array(grad_norms),
    }


if __name__ == "__main__":
    cfg = GDConfig(lr=0.002, steps=500, grad_clip=25.0)
    for start in [(-2.0, -2.0), (-6.0, -5.0), (-8.5, -9.0)]:
        res = run_gradient_descent(start, cfg)
        print(
            f"start={start} -> end=({res['x'][-1]:.3f}, {res['y'][-1]:.3f}), "
            f"f={res['f'][-1]:.3f}, |g|={res['grad_norm'][-1]:.3f}"
        )