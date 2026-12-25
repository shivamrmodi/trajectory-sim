from collections.abc import Callable
from dataclasses import dataclass, replace
import numpy as np

from sim_config import SimConfig
from trajectory_sim import simulate_rocket

def make_trajectory_objective(
    base_cfg: SimConfig,
    mode: str = "range_target",
    target_range: float = 150.0,
    opt_dt: float = 0.01,
    max_impulse_ns: float | None = 1200.0,
    impulse_weight: float = 0.05,
    min_apogee_m: float = 0.0,
    apogee_weight: float = 0.5,
) -> Callable[[float, float], float]:
    cfg_fast = replace(base_cfg, dt=min(float(base_cfg.dt), opt_dt))
    cache: dict[tuple[float, float], float] = {}

    def objective(angle_deg: float, thrust_force: float) -> float:
        key = (round(float(angle_deg), 4), round(float(thrust_force), 3))
        if key in cache:
            return cache[key]

        cfg = replace(cfg_fast, angle_deg=key[0], thrust_force=key[1])
        x_rkt, y_rkt, _, _ = simulate_rocket(config=cfg)

        if mode == "max_apogee":
            cost = float(-np.max(y_rkt))
        else:
            cost = float(abs(x_rkt[-1] - target_range))

        # constraint 1: total impulse budget (N*s)
        if max_impulse_ns is not None:
            impulse = key[1] * float(cfg.burn_time)
            over_impulse = max(0.0, impulse - float(max_impulse_ns))
            cost += impulse_weight * (over_impulse ** 2)

        # constraint 2: minimum altitude floor (m)
        if min_apogee_m > 0.0:
            shortfall = max(0.0, float(min_apogee_m) - float(np.max(y_rkt)))
            cost += apogee_weight * (shortfall ** 2)

        cache[key] = cost
        return cost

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