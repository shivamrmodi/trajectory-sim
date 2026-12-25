from dataclasses import replace
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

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
    st.info("Implement `optimizer.py` next to populate contour plots and gradient descent paths here.")