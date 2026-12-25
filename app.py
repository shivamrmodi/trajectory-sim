from dataclasses import replace
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from optimizer import (
    GDConfig,
    make_trajectory_objective,
    #mishra_bird,
    run_gradient_descent,
)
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

tab_rocket, tab_opt = st.tabs(["Rocket Simulator", "Trajectory Optimizer"])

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
    #st.subheader("Finite-Difference Gradient Descent")
    #mode = st.radio(
    #    "Objective Mode",
    #    ["Bird Function (Benchmark)", "Rocket Parameters (Bridged)"],
    #    horizontal=True,
    #)

    #if mode == "Bird Function (Benchmark)":
    #    bounds_x = (-10.0, 0.0)
    #    bounds_y = (-10.0, 0.0)

    #    ctrl = st.columns(5)
    #    start_x = ctrl[0].slider("Start X", -10.0, 0.0, -8.5, 0.1)
    #    start_y = ctrl[1].slider("Start Y", -10.0, 0.0, -5.5, 0.1)
    #    lr = ctrl[2].number_input("Learning Rate", 0.0001, 0.05, 0.001, 0.0005, format="%.4f")
    #    steps = ctrl[3].slider("Steps", 50, 2000, 1150, 50)
    #    grad_clip = ctrl[4].slider("Grad Clip Norm", 0.0, 100.0, 40.0, 5.0)

    #    gd_cfg = GDConfig(
    #        lr=float(lr),
    #        steps=int(steps),
    #        eps=1e-6,
    #        grad_clip=float(grad_clip),
    #        bounds_x=bounds_x,
    #        bounds_y=bounds_y,
    #    )
    #    objective = lambda x, y: float(mishra_bird(x, y))
    #   res = run_gradient_descent((start_x, start_y), gd_cfg, objective=objective)

    #    m1, m2, m3, m4 = st.columns(4)
    #    m1.metric("Final X", f"{res['x'][-1]:.3f}")
    #    m2.metric("Final Y", f"{res['y'][-1]:.3f}")
    #    m3.metric("Final f(x, y)", f"{res['f'][-1]:.3f}")
    #    m4.metric("Final |∇f|", f"{res['grad_norm'][-1]:.3f}")

    #    gx = np.linspace(bounds_x[0], bounds_x[1], 180)
    #    gy = np.linspace(bounds_y[0], bounds_y[1], 180)
    #    X, Y = np.meshgrid(gx, gy)
    #    Z = mishra_bird(X, Y)

    #    fig_opt, (ax_c, ax_f) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    #    contour = ax_c.contourf(X, Y, Z, levels=45, cmap="viridis")
    #    fig_opt.colorbar(contour, ax=ax_c, label="f(x, y)")
    #    ax_c.plot(res["x"], res["y"], color="white", linewidth=2.0, label="GD Path")
    #    ax_c.scatter([res["x"][0]], [res["y"][0]], color="cyan", edgecolor="black", s=65, zorder=5, label="Start")
    #    ax_c.scatter([res["x"][-1]], [res["y"][-1]], color="crimson", edgecolor="white", s=75, zorder=6, label="End")
    #    ax_c.set_xlim(bounds_x)
    #    ax_c.set_ylim(bounds_y)
    #   ax_c.set_xlabel("x")
    #    ax_c.set_ylabel("y")
    #    ax_c.set_title("Contour & Descent Trajectory")
    #    ax_c.legend(loc="upper left")

    #    ax_f.plot(np.arange(len(res["f"])), res["f"], color="tab:blue", linewidth=1.8, label="f(x, y)")
    #    ax_f.set_xlabel("Iteration")
    #    ax_f.set_ylabel("f(x, y)")
    #    ax_f.set_title("Objective Value vs. Iteration")
    #    ax_f.grid(True)
    #    ax_f.legend()

    #    plt.tight_layout()
    #    st.pyplot(fig_opt, clear_figure=True)

    #else:
    bounds_x = (15.0, 85.0)
    bounds_y = (20.0, 300.0)

    top_ctrl = st.columns(3)
    rkt_mode = top_ctrl[0].radio("Flight Goal", ["range_target", "max_apogee"], horizontal=True)
    target_range = top_ctrl[1].slider("Target Range (m)", 20.0, 400.0, 150.0, 5.0, disabled=(rkt_mode != "range_target"))
    eps_fd = top_ctrl[2].select_slider("Finite-Diff Step eps", options=[0.1, 0.25, 0.5, 1.0], value=0.5)

    ctrl = st.columns(5)
    start_angle = ctrl[0].slider("Start Angle (deg)", 15.0, 85.0, float(cfg.angle_deg), 1.0)
    start_thrust = ctrl[1].slider("Start Thrust (N)", 20.0, 300.0, float(cfg.thrust_force), 5.0)
    lr = ctrl[2].number_input("Learning Rate", 0.01, 25.0, 2.0, 0.25, format="%.2f")
    steps = ctrl[3].slider("Steps", 10, 300, 80, 10)
    grad_clip = ctrl[4].slider("Grad Clip Norm", 1.0, 200.0, 50.0, 5.0)

    gd_cfg = GDConfig(
        lr=float(lr),
        steps=int(steps),
        eps=float(eps_fd),
        grad_clip=float(grad_clip),
        bounds_x=bounds_x,
        bounds_y=bounds_y,
    )

    con_cols = st.columns(2)
    max_impulse = con_cols[0].number_input(
        "Max Impulse (N·s)", min_value=100.0, max_value=10000.0, value=1200.0, step=50.0
    )
    min_apogee = con_cols[1].number_input(
        "Min Apogee (m)", min_value=0.0, max_value=1000.0, value=0.0, step=10.0
    )

    objective = make_trajectory_objective(
        cfg,
        mode=rkt_mode,
        target_range=float(target_range),
        max_impulse_ns=float(max_impulse),
        min_apogee_m=float(min_apogee),
    )

    objective = make_trajectory_objective(cfg, mode=rkt_mode, target_range=float(target_range))

    with st.spinner("Running trajectory optimization..."):
        res = run_gradient_descent((start_angle, start_thrust), gd_cfg, objective=objective)

    opt_cfg = replace(cfg, angle_deg=float(res["x"][-1]), thrust_force=float(res["y"][-1]))
    x_init, y_init, _, _ = simulate_rocket(config=replace(cfg, angle_deg=float(start_angle), thrust_force=float(start_thrust)))
    x_opt, y_opt, _, _ = simulate_rocket(config=opt_cfg)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Opt Angle", f"{res['x'][-1]:.1f}°", delta=f"{res['x'][-1] - start_angle:+.1f}°")
    m2.metric("Opt Thrust", f"{res['y'][-1]:.1f} N", delta=f"{res['y'][-1] - start_thrust:+.1f} N")
    m3.metric("Opt Range", f"{x_opt[-1]:.1f} m", delta=f"{x_opt[-1] - x_init[-1]:+.1f} m")
    m4.metric("Opt Apogee", f"{np.max(y_opt):.1f} m", delta=f"{np.max(y_opt) - np.max(y_init):+.1f} m")

    opt_impulse = float(res["y"][-1]) * float(cfg.burn_time)
    status = "Feasible" if opt_impulse <= max_impulse and np.max(y_opt) >= min_apogee else "Penalty active"
    st.caption(f"Optimized Impulse: {opt_impulse:.1f} N·s / {max_impulse:.1f} N·s  —  {status}")

    fig_rkt, (ax_traj, ax_conv) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax_traj.plot(x_init, y_init, "--", label=f"Initial ({start_angle:.0f}°, {start_thrust:.0f} N)")
    ax_traj.plot(x_opt, y_opt, linewidth=2.2, label=f"Optimized ({res['x'][-1]:.1f}°, {res['y'][-1]:.1f} N)")
    if rkt_mode == "range_target":
        ax_traj.axvline(target_range, color="tab:green", linestyle=":", label=f"Target ({target_range:.0f} m)")
    ax_traj.set_xlabel("Horizontal Distance x (m)")
    ax_traj.set_ylabel("Altitude y (m)")
    ax_traj.set_title("Before vs. After Flight Trajectory")
    ax_traj.grid(True)
    ax_traj.legend()

    ax_conv.plot(np.arange(len(res["f"])), res["f"], color="tab:orange", linewidth=1.8, label="Cost J")
    ax_conv.set_xlabel("Iteration")
    ax_conv.set_ylabel("Objective Cost")
    ax_conv.set_title("Trajectory Cost vs. Iteration")
    ax_conv.grid(True)
    ax_conv.legend()

    plt.tight_layout()
    st.pyplot(fig_rkt, clear_figure=True)