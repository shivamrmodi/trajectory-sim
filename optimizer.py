from collections.abc import Callable
from dataclasses import dataclass, replace
import numpy as np

from sim_config import SimConfig
from trajectory_sim import simulate_rocket

def make_trajectory_objective(
    base_cfg: SimConfig,
    mode: str = "range_target",
    target_range: float = 150.0,
) -> Callable[[float, float], float]:
    # optimizing against a scalar flight objective
    def objective(angle_deg: float, thrust_force: float) -> float:
        cfg = replace(base_cfg, angle_deg=float(angle_deg), thrust_force=float(thrust_force))
        x_rkt, y_rkt, _, _ = simulate_rocket(config=cfg)
        if mode == "max_apogee":
            return float(-np.max(y_rkt))
        return float((x_rkt[-1] - target_range) ** 2)

    return objective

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


def finite_diff_grad_fn(
    fn: Callable[[float, float], float],
    x: float,
    y: float,
    eps: float,
    bounds_x: tuple[float, float],
    bounds_y: tuple[float, float],
) -> np.ndarray:
    hx = min(eps, (bounds_x[1] - bounds_x[0]) * 0.25)
    hy = min(eps, (bounds_y[1] - bounds_y[0]) * 0.25)

    x_plus = min(x + hx, bounds_x[1])
    x_minus = max(x - hx, bounds_x[0])
    denom_x = x_plus - x_minus
    df_dx = (fn(x_plus, y) - fn(x_minus, y)) / denom_x if denom_x > 0 else 0.0

    y_plus = min(y + hy, bounds_y[1])
    y_minus = max(y - hy, bounds_y[0])
    denom_y = y_plus - y_minus
    df_dy = (fn(x, y_plus) - fn(x, y_minus)) / denom_y if denom_y > 0 else 0.0

    return np.array([df_dx, df_dy], dtype=float)


def make_trajectory_objective(
    base_cfg: SimConfig,
    mode: str = "range_target",
    target_range: float = 150.0,
) -> Callable[[float, float], float]:
    """Optimize (angle_deg, thrust_force) against a scalar flight objective."""
    def objective(angle_deg: float, thrust_force: float) -> float:
        cfg = replace(base_cfg, angle_deg=float(angle_deg), thrust_force=float(thrust_force))
        x_rkt, y_rkt, _, _ = simulate_rocket(config=cfg)
        if mode == "max_apogee":
            return float(-np.max(y_rkt))
        # Default: hit a target downrange distance
        return float((x_rkt[-1] - target_range) ** 2)

    return objective


def run_gradient_descent(
    start: tuple[float, float],
    cfg: GDConfig,
    objective: Callable[[float, float], float] | None = None,
) -> dict[str, np.ndarray]:
    fn = objective if objective is not None else (lambda x, y: float(mishra_bird(x, y)))

    x = float(np.clip(start[0], cfg.bounds_x[0], cfg.bounds_x[1]))
    y = float(np.clip(start[1], cfg.bounds_y[0], cfg.bounds_y[1]))
    xs, ys, fs, grad_norms = [x], [y], [float(fn(x, y))], []

    for _ in range(cfg.steps):
        grad = finite_diff_grad_fn(fn, x, y, cfg.eps, cfg.bounds_x, cfg.bounds_y)
        norm = float(np.linalg.norm(grad))
        grad_norms.append(norm)

        if cfg.grad_clip > 0 and norm > cfg.grad_clip:
            grad = grad * (cfg.grad_clip / norm)

        x = float(np.clip(x - cfg.lr * grad[0], cfg.bounds_x[0], cfg.bounds_x[1]))
        y = float(np.clip(y - cfg.lr * grad[1], cfg.bounds_y[0], cfg.bounds_y[1]))

        xs.append(x)
        ys.append(y)
        fs.append(float(fn(x, y)))

    grad_norms.append(float(np.linalg.norm(finite_diff_grad_fn(fn, x, y, cfg.eps, cfg.bounds_x, cfg.bounds_y))))
    return {
        "x": np.array(xs),
        "y": np.array(ys),
        "f": np.array(fs),
        "grad_norm": np.array(grad_norms),
    }