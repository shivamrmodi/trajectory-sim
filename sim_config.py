from dataclasses import dataclass

@dataclass
class SimConfig:
    # integration and the initial launch
    method: str = "rk4"
    speed: float = 10.0
    angle_deg: float = 80.0
    dt: float = 0.01

    # vehicle and propulsion
    thrust_on: bool = True
    thrust_force: float = 80.0
    burn_time: float = 2.0
    dry_mass: float = 1.5
    prop_mass: float = 1.0
    cd: float = 0.45
    area: float = 0.015

    # atmosphere and wind
    drag_on: bool = True
    varying_density: bool = True
    wind_on: bool = True

    # recovery/parachute
    chute_on: bool = True