# 2d rocket trajectory
from sim_config import SimConfig
import matplotlib.pyplot as plt
import numpy as np
import argparse

# gravitational constant (m/s^2)
G = 9.81

# atmospheric model constants
RHO_0 = 1.225  # sea-level air density (kg/m^3)
SCALE_HEIGHT = 8500.0  # atmospheric scale height (m)

# default rocket parameters (adjustable test rocket)
DRY_MASS = 1.5  # structural/payload mass without the propellant (kg)
PROP_MASS = 1.0  # burnable propellant mass (kg)
THRUST = 120.0  # constant thrust magnitude during burn (N)
BURN_TIME = 2.0  # engine burn duration (s)
ROCKET_RADIUS = 0.05  # body radius (m)
ROCKET_AREA = np.pi * ROCKET_RADIUS**2  # cross-sectional area (m^2)
ROCKET_CD = 0.5  # drag coefficient

# default wind parameters (m/s, s)
BASE_WIND = 5.0  # steady horizontal wind: +x is downrange and -x is headwind
GUST_AMP = 4.0  # peak gust speed (m/s)
GUST_CENTER_T = 2.5  # time of peak gust (s)
GUST_WIDTH = 0.8  # gust duration spread (s)

# defaults for parachute/recovery that would be used during descent
CHUTE_ON = True
CHUTE_AREA_MULT = 12.0  # a multiplier on ROCKET_AREA once it has deployed
CHUTE_CD = 1.4  # the drag coefficient for the parachute

def air_density(h):
    # return air density (kg/m^3) at altitude h (m) using exponential decay
    h_safe = max(0.0, h)
    return RHO_0 * np.exp(-h_safe / SCALE_HEIGHT)

def pitch_angle_rad(t, initial_pitch_deg=90.0, pitch_start_t=0.5, pitch_end_t=2.0, final_pitch_deg=45.0):
    # return rocket pitch angle (in radians) at time t
    # holds initial_pitch_deg until pitch_start_t
    # smoothly pitches toward final_pitch_deg between pitch_start_t and pitch_end_t
    # holds final_pitch_deg after pitch_end_t
    
    if t <= pitch_start_t:
        pitch_deg = initial_pitch_deg
    elif t >= pitch_end_t or pitch_end_t <= pitch_start_t:
        pitch_deg = final_pitch_deg
    else:
        frac = (t - pitch_start_t) / (pitch_end_t - pitch_start_t)
        pitch_deg = initial_pitch_deg + frac * (final_pitch_deg - initial_pitch_deg)

    return np.radians(pitch_deg)

def wind_x(
    t,
    _y,
    base_wind=BASE_WIND,
    gust_amp=GUST_AMP,
    gust_center_t=GUST_CENTER_T,
    gust_width=GUST_WIDTH,
):
    # returns the horizontal wind velocity (m/s) at a time t and altitude y
    if gust_width > 0.0:
        gust = gust_amp * np.exp(-((t - gust_center_t) / gust_width) ** 2)
    else:
        gust = 0.0
    return base_wind + gust

def derivatives(
    state,
    t,
    drag_on=True,
    varying_density=True,
    wind_on=True,
    chute_on=CHUTE_ON,
    thrust_on=True,
    thrust_force=THRUST,
    burn_time=BURN_TIME,
    dry_mass=DRY_MASS,
    prop_mass=PROP_MASS,
    cd=ROCKET_CD,
    area=ROCKET_AREA,
    angle_deg: float = 80.0
):
    # compute time derivatives of state = [x, y, vx, vy, m]
    # returns: np.ndarray: [vx, vy, ax, ay, m_dot]
    _x, y, vx, vy, m = state

    # guard mass so it never drops below dry mass
    current_mass = max(m, dry_mass)

    # 1. gravity acceleration
    ax = 0.0
    ay = -G

    # 2. rocket thrust & mass burn (this is active only during burn while propellant remains)
    m_dot = 0.0
    if thrust_on and (0.0 <= t <= burn_time) and (m > dry_mass) and (burn_time > 0.0):
        theta = np.radians(angle_deg)
        ax += (thrust_force * np.cos(theta)) / current_mass
        ay += (thrust_force * np.sin(theta)) / current_mass
        m_dot = -prop_mass / burn_time

    # 3. aerodynamic drag acceleration (opposite to the velocity vector)
    if drag_on:
        rho = air_density(y) if varying_density else RHO_0
        wx = wind_x(t, y) if wind_on else 0.0
        wy = 0.0

        vx_rel = vx - wx
        vy_rel = vy - wy
        rel_speed = np.hypot(vx_rel, vy_rel)

        # deploy the chute, but only after apogee
        deploy_chute = chute_on and (t > burn_time) and (vy < 0.0)
        eff_cd = CHUTE_CD if deploy_chute else cd
        eff_area = area * CHUTE_AREA_MULT if deploy_chute else area

        if rel_speed > 0.0:
            drag_mag = 0.5 * rho * (rel_speed**2) * eff_cd * eff_area
            ax += (-drag_mag * (vx_rel / rel_speed)) / current_mass
            ay += (-drag_mag * (vy_rel / rel_speed)) / current_mass

    return np.array([vx, vy, ax, ay, m_dot], dtype=float)


def euler_step(state, t, dt, **deriv_kwargs):
    # advance state by dt using explicit Euler's method.
    return state + derivatives(state, t, **deriv_kwargs) * dt


def rk4_step(state, t, dt, **deriv_kwargs):
    # advance state by dt using classical 4th-order Runge-Kutta (RK4)
    k1 = derivatives(state, t, **deriv_kwargs)
    k2 = derivatives(state + 0.5 * dt * k1, t + 0.5 * dt, **deriv_kwargs)
    k3 = derivatives(state + 0.5 * dt * k2, t + 0.5 * dt, **deriv_kwargs)
    k4 = derivatives(state + dt * k3, t + dt, **deriv_kwargs)

    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_rocket(
    method="rk4",
    speed=20.0,
    angle_deg=80.0,
    dt=0.01,
    drag_on=True,
    varying_density=True,
    wind_on=True,
    chute_on=CHUTE_ON,
    thrust_on=True,
    thrust_force=THRUST,
    burn_time=BURN_TIME,
    dry_mass=DRY_MASS,
    prop_mass=PROP_MASS,
    cd=ROCKET_CD,
    area=ROCKET_AREA,
    config: SimConfig | None = None,
):
    if config is not None:
        method = config.method
        speed = config.speed
        angle_deg = config.angle_deg
        dt = config.dt
        drag_on = config.drag_on
        varying_density = config.varying_density
        wind_on = config.wind_on
        chute_on = config.chute_on
        thrust_on = config.thrust_on
        thrust_force = config.thrust_force
        burn_time = config.burn_time
        dry_mass = config.dry_mass
        prop_mass = config.prop_mass
        cd = config.cd
        area = config.area
    # simulate a 2D rocket trajectory starting at (0, 0) with initial mass dry_mass + prop_mass
    # stops once altitude is y < 0 after launch
    angle_rad = np.radians(angle_deg)
    init_mass = dry_mass + prop_mass if thrust_on else dry_mass

    state = np.array(
        [
            0.0,
            0.0,
            speed * np.cos(angle_rad),
            speed * np.sin(angle_rad),
            init_mass,
        ],
        dtype=float,
    )
    t = 0.0

    x_history = [state[0]]
    y_history = [state[1]]
    m_history = [state[4]]
    t_history = [t]

    step_fn = rk4_step if method == "rk4" else euler_step

    deriv_kwargs = {
        "drag_on": drag_on,
        "varying_density": varying_density,
        "wind_on": wind_on,
        "chute_on": chute_on,
        "thrust_on": thrust_on,
        "thrust_force": thrust_force,
        "burn_time": burn_time,
        "dry_mass": dry_mass,
        "prop_mass": prop_mass,
        "cd": cd,
        "area": area,
        "angle_deg": angle_deg,
    }

    while True:
        state = step_fn(state, t, dt, **deriv_kwargs)
        # Pprevent mass from drifting below dry_mass because of numerical rounding
        if state[4] < dry_mass:
            state[4] = dry_mass

        t += dt
        x_history.append(state[0])
        y_history.append(state[1])
        m_history.append(state[4])
        t_history.append(t)

        # stop once the rocket hits the ground after leaving the pad
        if state[1] < 0.0 and t > dt:
            break

    return (
        np.array(x_history),
        np.array(y_history),
        np.array(m_history),
        np.array(t_history),
    )

def parse_args():
    parser = argparse.ArgumentParser(description="2D rocket trajectory simulator")
    parser.add_argument("--angle", type=float, default=None, help="Launch angle in degrees")
    parser.add_argument("--dt", type=float, default=None, help="Time step in seconds")
    parser.add_argument("--no-wind", action="store_true", help="Disable wind on base run")
    parser.add_argument("--no-chute", action="store_true", help="Disable parachute on base run")
    parser.add_argument("--no-plot", action="store_true", help="Skip showing Matplotlib windows")
    parser.add_argument("--speed", type=float, default=None, help="Initial speed in m/s")
    parser.add_argument("--thrust", type=float, default=None, help="Thrust force in N")
    parser.add_argument("--burn-time", type=float, default=None, help="Burn duration in s")
    return parser.parse_args()

if __name__ == "__main__":
    from dataclasses import replace

    base_cfg = SimConfig()

    args = parse_args()
    overrides = {}
    if args.angle is not None:
        overrides["angle_deg"] = args.angle
    if args.dt is not None:
        overrides["dt"] = args.dt
    if args.no_wind:
        overrides["wind_on"] = False
    if args.no_chute:
        overrides["chute_on"] = False
    if args.speed is not None:
        overrides["speed"] = args.speed
    if args.thrust is not None:
        overrides["thrust_force"] = args.thrust
    if args.burn_time is not None:
        overrides["burn_time"] = args.burn_time
    if overrides:
        base_cfg = replace(base_cfg, **overrides)
    

    nowind_cfg = replace(base_cfg, wind_on=False, chute_on=False)
    wind_nochute_cfg = replace(base_cfg, chute_on=False)
    fine_cfg = replace(base_cfg, dt=0.005)

    x_rkt, y_rkt, m_rkt, t_rkt = simulate_rocket(config=base_cfg)
    x_nowind, y_nowind, _m_nw, _t_nw = simulate_rocket(config=nowind_cfg)
    x_wind_nochute, y_wind_nochute, _m_wc, _t_wc = simulate_rocket(config=wind_nochute_cfg)

    print(f"Wind + Chute    -> Max height: {max(y_rkt):.2f} m, Range: {x_rkt[-1]:.2f} m, Flight time: {t_rkt[-1]:.2f} s")
    print(f"Wind, No Chute  -> Max height: {max(y_wind_nochute):.2f} m, Range: {x_wind_nochute[-1]:.2f} m")
    print(f"No Wind, No Chute-> Max height: {max(y_nowind):.2f} m, Range: {x_nowind[-1]:.2f} m")

    drift = x_wind_nochute[-1] - x_nowind[-1]
    chute_drift = x_rkt[-1] - x_wind_nochute[-1]
    apogee_idx = int(np.argmax(y_rkt))
    print(f"Apogee (wind + chute): {y_rkt[apogee_idx]:.2f} m at t = {t_rkt[apogee_idx]:.2f} s")
    print(f"Wind drift (no chute): {drift:+.2f} m | Extra drift from chute: {chute_drift:+.2f} m")

    x_fine, y_fine, _m_fine, t_fine = simulate_rocket(config=fine_cfg)
    print(
        f"dt check (0.01 vs 0.005) -> "
        f"d_height: {max(y_rkt) - max(y_fine):+.2f} m, "
        f"d_range: {x_rkt[-1] - x_fine[-1]:+.2f} m"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax1.plot(x_rkt, y_rkt, label="Wind + Chute")
    ax1.plot(x_wind_nochute, y_wind_nochute, "--", label="Wind, No Chute")
    ax1.plot(x_nowind, y_nowind, ":", label="No Wind, No Chute")
    ax1.set_xlabel("Horizontal Distance x (m)")
    ax1.set_ylabel("Altitude y (m)")
    ax1.set_title(f"Rocket Trajectory Comparison ({base_cfg.angle_deg:.0f}° Launch)")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(t_rkt, m_rkt, color="tab:orange")
    ax2.axvline(
        base_cfg.burn_time,
        color="gray",
        linestyle=":",
        label=f"Burnout ({base_cfg.burn_time:.1f} s)",
    )
    ax2.set_xlabel("Time t (s)")
    ax2.set_ylabel("Vehicle Mass m (kg)")
    ax2.set_title("Mass vs. Time During Flight")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    if not args.no_plot:
        plt.show()