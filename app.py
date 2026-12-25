from dataclasses import replace
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from optimizer import GDConfig, mishra_bird, run_gradient_descent
from sim_config import SimConfig
from trajectory_sim import simulate_rocket

st.set_page_config(page_title="Trajectory & Optimization Project", layout="wide")
st.title("Rocket Trajectory Simulator Project")
st.markdown(
    """
    <div style="line-height: 1.15; margin-bottom: 0.75rem;">
        <div style="margin: 0 0 0.1rem 0; font-size: 1.05rem;">Shivam Modi</div>
        <div style="margin: 0; font-size: 0.92rem; font-style: italic; color: #6c757d;">
            Bachelor of Science in Aeronautical &amp Astronautical Engineering <br>
            Minor in Applied Mathematics
        </div>
        <div style="margin: 0 0 0.1rem
    </div>
    """,
    unsafe_allow_html=True,
)

tab_rocket, tab_opt = st.tabs(["Rocket Simulator", "Bird Function (Next)"])

with tab_rocket:
    base = SimConfig()

    with st.sidebar:
        st.header("Rocket Parameters")
        angle_deg = st.slider("Launch Angle (deg)", 10.0, 89.0, float(base.angle_deg), 1.0)
        speed = st.slider("Initial Speed (m/s)", 0.0, 60.0, float(base.speed), 1.0)
        thrust_force = st.slider("Thrust (N)", 0.0, 1000.0, float(base.thrust_force), 5.0)
        burn_time = st.slider("Burn Time (s)", 0.5, 30.0, float(base.burn_time), 0.1)
        dt = st.select_slider("Time Step dt (s)", options=[0.02, 0.01, 0.005, 0.001], value=float(base.dt))
        wind_on = st.checkbox("Wind Enabled", value=bool(base.wind_on))
        chute_on = st.checkbox("Parachute Enabled", value=bool(base.chute_on))

    cfg = replace(
        base,
        angle_deg=angle_deg,
        speed=speed,
        thrust_force=thrust_force,
        burn_time=burn_time,
        dt=dt,
        wind_on=wind_on,
        chute_on=chute_on,
    )

    x_rkt, y_rkt, m_rkt, t_rkt = simulate_rocket(config=cfg)
    x_nowind, y_nowind, _, _ = simulate_rocket(config=replace(cfg, wind_on=False, chute_on=False))
    x_wind_nc, y_wind_nc, _, _ = simulate_rocket(config=replace(cfg, chute_on=False))

    apogee_idx = int(np.argmax(y_rkt))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Max Height", f"{max(y_rkt):.2f} m")
    c2.metric("Range", f"{x_rkt[-1]:.2f} m")
    c3.metric("Flight Time", f"{t_rkt[-1]:.2f} s")
    c4.metric("Apogee Time", f"{t_rkt[apogee_idx]:.2f} s")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.plot(x_rkt, y_rkt, label="Wind + Chute")
    ax1.plot(x_wind_nc, y_wind_nc, "--", label="Wind, No Chute")
    ax1.plot(x_nowind, y_nowind, ":", label="No Wind, No Chute")
    ax1.set_xlabel("Horizontal Distance x (m)")
    ax1.set_ylabel("Altitude y (m)")
    ax1.set_title(f"Trajectory Comparison ({cfg.angle_deg:.0f}° Launch)")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(t_rkt, m_rkt, color="tab:orange")
    ax2.axvline(cfg.burn_time, color="gray", linestyle=":", label=f"Burnout ({cfg.burn_time:.1f} s)")
    ax2.set_xlabel("Time t (s)")
    ax2.set_ylabel("Vehicle Mass m (kg)")
    ax2.set_title("Mass vs. Time")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

with tab_opt:
    st.subheader("Mishra's Bird Function — Finite-Difference Gradient Descent")

    ctrl_cols = st.columns(5)
    start_x = ctrl_cols[0].slider("Start X", -10.0, 0.0, -6.0, 0.1)
    start_y = ctrl_cols[1].slider("Start Y", -10.0, 0.0, -5.0, 0.1)
    lr = ctrl_cols[2].number_input("Learning Rate (lr)", min_value=0.0001, max_value=0.05, value=0.002, step=0.0005, format="%.4f")
    steps = ctrl_cols[3].slider("Steps", 50, 2000, 500, 50)
    grad_clip = ctrl_cols[4].slider("Grad Clip Norm", 0.0, 100.0, 25.0, 5.0)

    gd_cfg = GDConfig(lr=float(lr), steps=int(steps), grad_clip=float(grad_clip))
    res = run_gradient_descent((start_x, start_y), gd_cfg)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final X", f"{res['x'][-1]:.3f}")
    m2.metric("Final Y", f"{res['y'][-1]:.3f}")
    m3.metric("Final f(x, y)", f"{res['f'][-1]:.3f}")
    m4.metric("Final |∇f|", f"{res['grad_norm'][-1]:.3f}")

    grid_x = np.linspace(gd_cfg.bounds_x[0], gd_cfg.bounds_x[1], 220)
    grid_y = np.linspace(gd_cfg.bounds_y[0], gd_cfg.bounds_y[1], 220)
    X, Y = np.meshgrid(grid_x, grid_y)
    Z = mishra_bird(X, Y)

    fig_opt, (ax_c, ax_f) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    contour = ax_c.contourf(X, Y, Z, levels=45, cmap="viridis")
    fig_opt.colorbar(contour, ax=ax_c, label="f(x, y)")
    ax_c.plot(res["x"], res["y"], color="white", linewidth=2.0, label="GD Path")
    ax_c.scatter([res["x"][0]], [res["y"][0]], color="cyan", edgecolor="black", s=65, zorder=5, label="Start")
    ax_c.scatter([res["x"][-1]], [res["y"][-1]], color="crimson", edgecolor="white", s=75, zorder=6, label="End")
    ax_c.set_xlim(gd_cfg.bounds_x)
    ax_c.set_ylim(gd_cfg.bounds_y)
    ax_c.set_xlabel("x")
    ax_c.set_ylabel("y")
    ax_c.set_title("Contour & Descent Trajectory")
    ax_c.legend(loc="upper left")

    iters = np.arange(len(res["f"]))
    ax_f.plot(iters, res["f"], color="tab:blue", linewidth=1.8, label="f(x, y)")
    ax_f.set_xlabel("Iteration")
    ax_f.set_ylabel("f(x, y)")
    ax_f.set_title("Objective Value vs. Iteration")
    ax_f.grid(True)
    ax_f.legend()

    plt.tight_layout()
    st.pyplot(fig_opt, clear_figure=True)