from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from src.demo_data import generate_demo_tracking
from src.features import build_features, summarize_players
from src.data_io import profile_dataset
from src.modeling import evaluate_regression

st.set_page_config(
    page_title="KINET!C | NFL Intelligence Arena",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global design system ──────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --ink: #eaf2ff;
  --muted: #91a2bb;
  --panel: rgba(13, 25, 42, 0.88);
  --line: #233653;
  --cyan: #49e2df;
  --amber: #ffb454;
  --violet: #a78bfa;
  --pink: #f472b6;
  --green: #8bd17c;
}

.stApp {
  background:
    radial-gradient(ellipse at 85% -10%, rgba(73, 226, 223, 0.08) 0%, transparent 42%),
    radial-gradient(ellipse at 10% 100%, rgba(167, 139, 250, 0.06) 0%, transparent 40%),
    radial-gradient(ellipse at 50% 0%, #17304a 0%, #091321 48%, #060c15 100%);
  color: var(--ink);
}

h1, h2, h3, h4 {
  font-family: 'Barlow Condensed', sans-serif !important;
  letter-spacing: 0.04em;
}

.block-container {
  padding-top: 1.25rem;
  padding-bottom: 2.5rem;
  max-width: 1600px;
}

/* Metrics */
[data-testid="stMetric"] {
  background: linear-gradient(155deg, rgba(20, 36, 58, 0.95), rgba(10, 20, 34, 0.9));
  border: 1px solid var(--line);
  padding: 18px 16px;
  border-radius: 16px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 12px !important; letter-spacing: 0.08em; }
[data-testid="stMetricValue"] { color: var(--cyan) !important; font-family: 'Barlow Condensed', sans-serif !important; font-size: 1.85rem !important; }
[data-testid="stMetricDelta"] { color: var(--amber) !important; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #08111e 0%, #060d18 100%);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label { color: #b8cce2 !important; }

/* Buttons */
.stButton > button {
  border-radius: 10px !important;
  border: 1px solid #35506e !important;
  background: linear-gradient(145deg, #1a2d44, #122033) !important;
  color: #eaf2ff !important;
  font-weight: 600 !important;
  transition: all 0.15s ease !important;
}
.stButton > button:hover {
  border-color: var(--cyan) !important;
  box-shadow: 0 0 16px rgba(73, 226, 223, 0.25) !important;
}
.stButton > button[kind="primary"] {
  background: linear-gradient(145deg, #49e2df, #2bb8b5) !important;
  color: #061018 !important;
  border: none !important;
}

/* Inputs */
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-baseweb="input"] {
  background-color: #0d1727 !important;
  border-radius: 10px !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
  border: 1px solid var(--line);
  border-radius: 14px;
  overflow: hidden;
}

/* Custom components */
.kicker {
  color: var(--cyan);
  font-size: 11px;
  letter-spacing: 0.24em;
  font-weight: 700;
  margin-bottom: 4px;
}
.hero {
  padding: 26px 30px;
  border: 1px solid #29415e;
  border-radius: 20px;
  background:
    linear-gradient(120deg, rgba(21, 46, 70, 0.94), rgba(10, 20, 34, 0.88)),
    radial-gradient(circle at 90% 20%, rgba(73, 226, 223, 0.12), transparent 50%);
  margin-bottom: 1.25rem;
  box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3);
}
.hero h1 {
  font-size: clamp(2rem, 4vw, 3.25rem);
  margin: 0;
  color: #f4f8ff;
  line-height: 1.05;
}
.hero p {
  color: #a8bad0;
  margin: 8px 0 0 0;
  font-size: 0.95rem;
}
.panel {
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 18px 20px;
  background: var(--panel);
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
  margin-bottom: 1rem;
}
.panel-title {
  font-family: 'Barlow Condensed', sans-serif;
  font-size: 1.15rem;
  letter-spacing: 0.06em;
  color: #f0f6ff;
  margin: 0 0 12px 0;
}
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.06em;
  background: rgba(73, 226, 223, 0.12);
  color: var(--cyan);
  border: 1px solid rgba(73, 226, 223, 0.3);
}
.badge-amber {
  background: rgba(255, 180, 84, 0.12);
  color: var(--amber);
  border-color: rgba(255, 180, 84, 0.3);
}
.nav-hint {
  font-size: 11px;
  color: var(--muted);
  letter-spacing: 0.04em;
}
.small-muted { color: var(--muted); font-size: 12px; }
.card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px;
}
.feature-card {
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 16px;
  background: linear-gradient(160deg, rgba(20, 36, 58, 0.9), rgba(10, 18, 30, 0.85));
}
.feature-card h4 {
  margin: 0 0 6px 0;
  color: var(--cyan);
  font-size: 1rem;
}
.feature-card p {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.45;
}
.divider-glow {
  height: 1px;
  background: linear-gradient(90deg, transparent, #35506e, transparent);
  margin: 1.25rem 0;
}
</style>
""",
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#c9d8eb", size=12),
    margin=dict(l=40, r=20, t=48, b=40),
    legend=dict(bgcolor="rgba(8,18,32,0.6)", bordercolor="#233653", borderwidth=1),
    xaxis=dict(gridcolor="rgba(35,54,83,0.5)", zerolinecolor="rgba(35,54,83,0.4)"),
    yaxis=dict(gridcolor="rgba(35,54,83,0.5)", zerolinecolor="rgba(35,54,83,0.4)"),
)

PALETTE = ["#45e0df", "#ffb454", "#a78bfa", "#f472b6", "#8bd17c", "#60a5fa"]


def style_fig(fig, height: int | None = None):
    fig.update_layout(**PLOTLY_LAYOUT)
    if height:
        fig.update_layout(height=height)
    return fig


@st.cache_data
def load_demo(players: int, frames: int, seed: int):
    raw = generate_demo_tracking(players=players, frames=frames, seed=seed)
    feats = build_features(raw)
    return raw, feats, summarize_players(feats)


raw, features, summary = load_demo(6, 80, 17)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏈 KINET!C")
    st.markdown('<span class="badge">LIVE 3D · v2 UI</span>', unsafe_allow_html=True)
    st.caption("NFL Intelligence Arena")
    st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)

    page = st.radio(
        "COMMAND NAVIGATION",
        [
            "Command Center",
            "3D Live Dashboard",
            "Biomechanics Lab",
            "Model Studio",
            "Data Explorer",
            "About & Data",
        ],
        label_visibility="collapsed",
    )
    st.markdown(
        f'<p class="nav-hint">Active · {page}</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
    st.markdown("**DEMO CONTROLS**")
    selected_player = st.selectbox("Focus player", summary["player_id"].tolist())
    show_all = st.toggle("Show all players on charts", value=True)
    st.caption("Synthetic demonstration data only — not real NFL tracking.")

# ── Pages ─────────────────────────────────────────────────────────────────────
if page == "Command Center":
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">THINK IN MOTION · DISCOVER THE MECHANICS</div>
          <h1>KINET!C COMMAND CENTER</h1>
          <p>Unified intelligence view — movement signatures, field heat, and player mechanics from synthetic tracking.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="badge badge-amber">SYNTHETIC DEMO MODE</span>',
        unsafe_allow_html=True,
    )
    st.caption("Trajectories are generated for interface testing and are not real NFL observations.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Athletes", f"{features.player_id.nunique():,}")
    c2.metric("Frames", f"{len(features):,}")
    c3.metric("Mean speed", f"{features.speed.mean():.2f}", "yd/s")
    c4.metric("Peak speed", f"{features.speed.max():.2f}", "yd/s")
    c5.metric("Peak braking", f"{features.braking.max():.2f}", "yd/s²")

    st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.4, 1])
    with left:
        st.markdown('<div class="panel"><p class="panel-title">MOVEMENT SIGNATURE · SPEED OVER TIME</p>', unsafe_allow_html=True)
        chart_df = features if show_all else features[features.player_id == selected_player]
        fig = px.line(
            chart_df,
            x="time_seconds",
            y="speed",
            color="player_id",
            color_discrete_sequence=PALETTE,
            labels={"time_seconds": "Time (s)", "speed": "Speed (yd/s)", "player_id": "Player"},
        )
        fig.update_traces(line=dict(width=2.2))
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel"><p class="panel-title">FIELD HEAT · POSITION DENSITY</p>', unsafe_allow_html=True)
        heat = features if show_all else features[features.player_id == selected_player]
        fig_h = px.density_heatmap(
            heat,
            x="x",
            y="y",
            nbinsx=24,
            nbinsy=12,
            color_continuous_scale=["#07111e", "#0f3d32", "#49e2df", "#ffb454"],
            labels={"x": "X (yards)", "y": "Y (yards)"},
        )
        fig_h.update_layout(coloraxis_colorbar=dict(title="Density"))
        st.plotly_chart(style_fig(fig_h, 340), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><p class="panel-title">3D TRAJECTORY SPACE</p>', unsafe_allow_html=True)
    traj = features if show_all else features[features.player_id == selected_player]
    fig3 = px.scatter_3d(
        traj,
        x="x",
        y="y",
        z="speed",
        color="player_id",
        color_discrete_sequence=PALETTE,
        size="acceleration",
        size_max=12,
        opacity=0.75,
        labels={"x": "X (yd)", "y": "Y (yd)", "z": "Speed (yd/s)", "player_id": "Player"},
    )
    fig3.update_layout(
        scene=dict(
            bgcolor="rgba(7,17,30,0.9)",
            xaxis=dict(backgroundcolor="rgba(7,17,30,0.6)", gridcolor="#233653"),
            yaxis=dict(backgroundcolor="rgba(7,17,30,0.6)", gridcolor="#233653"),
            zaxis=dict(backgroundcolor="rgba(7,17,30,0.6)", gridcolor="#233653"),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
        ),
        height=420,
    )
    st.plotly_chart(style_fig(fig3), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><p class="panel-title">PLAYER MECHANICS SNAPSHOT</p>', unsafe_allow_html=True)
    st.dataframe(summary.round(3), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "3D Live Dashboard":
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">IMMERSIVE LIVE TRACKING</div>
          <h1>3D LIVE DASHBOARD</h1>
          <p>Frame-accurate playback · camera presets · live kinematics on a synthetic NFL field.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="badge badge-amber">PROTOTYPE FIELD · NOT OFFICIAL NFL MODEL</span>',
        unsafe_allow_html=True,
    )

    cols = [
        "player_id",
        "frame",
        "time_seconds",
        "x",
        "y",
        "speed",
        "acceleration",
        "braking",
        "heading_deg",
    ]
    player_rows = features[cols].to_dict(orient="records")
    payload = json.dumps(player_rows)

    html = r"""
    <div id="kinetic-shell" style="font-family:Inter,system-ui,sans-serif;color:#eaf2ff;">
      <div style="display:grid;grid-template-columns:1fr 300px;gap:14px;">
        <div id="kinetic3d" style="width:100%;height:660px;border:1px solid #29415e;border-radius:18px;overflow:hidden;background:#07111e;position:relative;box-shadow:0 12px 40px rgba(0,0,0,.35)">
          <div style="position:absolute;z-index:3;top:14px;left:16px;color:#b8cce2;font:11px Inter,Arial;letter-spacing:2.5px;font-weight:600">KINET!C · LIVE 3D ARENA</div>
          <div id="hud-frame" style="position:absolute;z-index:3;top:12px;right:14px;background:rgba(8,18,32,.8);border:1px solid #2a4462;border-radius:12px;padding:8px 14px;font:12px Inter,Arial;color:#7fe8e1;backdrop-filter:blur(8px)">FRAME 0 / 0</div>
          <div id="status" style="position:absolute;z-index:3;bottom:14px;left:16px;color:#91a2bb;font:11px Inter,Arial">Loading 3D arena…</div>
        </div>
        <div style="display:flex;flex-direction:column;gap:12px;">
          <div style="border:1px solid #29415e;border-radius:16px;background:linear-gradient(160deg,rgba(16,30,48,.95),rgba(10,18,30,.92));padding:16px;box-shadow:0 8px 24px rgba(0,0,0,.25)">
            <div style="color:#49e2df;font:11px Inter;letter-spacing:2.2px;font-weight:700;margin-bottom:12px">PLAYBACK</div>
            <div style="display:flex;gap:8px;margin-bottom:12px;">
              <button id="btn-play" style="flex:1;background:linear-gradient(145deg,#49e2df,#2bb8b5);color:#061018;border:0;border-radius:10px;padding:11px;font-weight:700;cursor:pointer;font-size:13px">▶ PLAY</button>
              <button id="btn-reset" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:10px;padding:11px 14px;cursor:pointer">↺</button>
            </div>
            <label style="font:11px Inter;color:#91a2bb;letter-spacing:.04em">Speed</label>
            <input id="speed-slider" type="range" min="0.25" max="3" step="0.25" value="1" style="width:100%;margin:8px 0 12px;accent-color:#49e2df"/>
            <label style="font:11px Inter;color:#91a2bb;letter-spacing:.04em">Scrub frame</label>
            <input id="frame-slider" type="range" min="0" max="79" step="1" value="0" style="width:100%;margin:8px 0 6px;accent-color:#49e2df"/>
            <div id="speed-label" style="font:11px Inter;color:#7fe8e1;margin-top:4px">1.0× · 10 fps</div>
          </div>
          <div style="border:1px solid #29415e;border-radius:16px;background:linear-gradient(160deg,rgba(16,30,48,.95),rgba(10,18,30,.92));padding:16px;flex:1;box-shadow:0 8px 24px rgba(0,0,0,.25);overflow:auto;max-height:320px">
            <div style="color:#49e2df;font:11px Inter;letter-spacing:2.2px;font-weight:700;margin-bottom:12px">LIVE STATS</div>
            <div id="live-stats" style="font:12px Inter;line-height:1.55;color:#c9d8eb"></div>
          </div>
          <div style="border:1px solid #29415e;border-radius:16px;background:linear-gradient(160deg,rgba(16,30,48,.95),rgba(10,18,30,.92));padding:16px;box-shadow:0 8px 24px rgba(0,0,0,.25)">
            <div style="color:#49e2df;font:11px Inter;letter-spacing:2.2px;font-weight:700;margin-bottom:12px">CAMERA</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
              <button class="cam-btn" data-cam="iso" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:10px;padding:9px;cursor:pointer;font:11px Inter">Isometric</button>
              <button class="cam-btn" data-cam="sideline" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:10px;padding:9px;cursor:pointer;font:11px Inter">Sideline</button>
              <button class="cam-btn" data-cam="endzone" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:10px;padding:9px;cursor:pointer;font:11px Inter">End zone</button>
              <button class="cam-btn" data-cam="top" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:10px;padding:9px;cursor:pointer;font:11px Inter">Top-down</button>
            </div>
          </div>
        </div>
      </div>
    </div>
    <script type="importmap">
    {"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}
    </script>
    <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    const rows = __DATA__;
    const root = document.getElementById('kinetic3d');
    const hudFrame = document.getElementById('hud-frame');
    const statusEl = document.getElementById('status');
    const liveStats = document.getElementById('live-stats');
    const btnPlay = document.getElementById('btn-play');
    const btnReset = document.getElementById('btn-reset');
    const speedSlider = document.getElementById('speed-slider');
    const frameSlider = document.getElementById('frame-slider');
    const speedLabel = document.getElementById('speed-label');

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x07111e);
    scene.fog = new THREE.Fog(0x07111e, 100, 250);

    const camera = new THREE.PerspectiveCamera(48, root.clientWidth / root.clientHeight, 0.1, 500);
    camera.position.set(78, 78, 92);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(root.clientWidth, root.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    root.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.target.set(60, 0, 26.65);

    scene.add(new THREE.HemisphereLight(0xb9dcff, 0x14251b, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 2.1);
    key.position.set(45, 95, 25);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x6aa8ff, 0.5);
    fill.position.set(-35, 40, -25);
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0x49e2df, 0.25);
    rim.position.set(60, 20, -40);
    scene.add(rim);

    // Stadium bowl hint
    const bowl = new THREE.Mesh(
      new THREE.RingGeometry(75, 95, 64),
      new THREE.MeshStandardMaterial({ color: 0x0a1522, roughness: 0.95, metalness: 0.05, side: THREE.DoubleSide })
    );
    bowl.rotation.x = -Math.PI / 2;
    bowl.position.set(60, -0.5, 26.65);
    scene.add(bowl);

    const fieldMat = new THREE.MeshStandardMaterial({ color: 0x0f3d32, roughness: 0.88, metalness: 0.04 });
    const field = new THREE.Mesh(new THREE.PlaneGeometry(120, 53.3), fieldMat);
    field.rotation.x = -Math.PI / 2;
    field.position.set(60, -0.1, 26.65);
    field.receiveShadow = true;
    scene.add(field);

    const ezMat = new THREE.MeshStandardMaterial({ color: 0x0a2f4a, roughness: 0.85 });
    for (const cx of [5, 115]) {
      const ez = new THREE.Mesh(new THREE.PlaneGeometry(10, 53.3), ezMat);
      ez.rotation.x = -Math.PI / 2;
      ez.position.set(cx, -0.09, 26.65);
      scene.add(ez);
    }

    const lineMat = new THREE.LineBasicMaterial({ color: 0xd8eadc, transparent: true, opacity: 0.72 });
    const hashMat = new THREE.LineBasicMaterial({ color: 0xc5d9c8, transparent: true, opacity: 0.5 });
    for (let x = 0; x <= 120; x += 5) {
      const g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x, 0.05, 0),
        new THREE.Vector3(x, 0.05, 53.3),
      ]);
      scene.add(new THREE.Line(g, lineMat));
      if (x > 0 && x < 120 && x % 10 === 0) {
        for (const zy of [18.5, 29.8]) {
          const h = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(x - 0.55, 0.06, zy),
            new THREE.Vector3(x + 0.55, 0.06, zy),
          ]);
          scene.add(new THREE.Line(h, hashMat));
        }
      }
    }
    for (const y of [0, 53.3]) {
      const g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0.06, y),
        new THREE.Vector3(120, 0.06, y),
      ]);
      scene.add(new THREE.Line(g, lineMat));
    }

    const postMat = new THREE.MeshStandardMaterial({ color: 0xf5d76e, metalness: 0.65, roughness: 0.28 });
    function addGoal(x) {
      const uprightL = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 10, 10), postMat);
      uprightL.position.set(x, 5, 18.5);
      const uprightR = uprightL.clone();
      uprightR.position.set(x, 5, 34.8);
      const cross = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 16.3, 10), postMat);
      cross.rotation.z = Math.PI / 2;
      cross.position.set(x, 10, 26.65);
      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 4, 10), postMat);
      stem.position.set(x, 2, 26.65);
      scene.add(uprightL, uprightR, cross, stem);
    }
    addGoal(0);
    addGoal(120);

    const groups = new Map();
    rows.forEach((r) => {
      if (!groups.has(r.player_id)) groups.set(r.player_id, []);
      groups.get(r.player_id).push(r);
    });
    const palette = [0x45e0df, 0xffb454, 0xa78bfa, 0xf472b6, 0x8bd17c, 0x60a5fa];
    const actors = [];
    let maxFrame = 0;

    [...groups.entries()].forEach(([id, points], i) => {
      points.sort((a, b) => a.frame - b.frame);
      maxFrame = Math.max(maxFrame, points[points.length - 1].frame);
      const color = palette[i % palette.length];

      const pathPts = points.map((p) => new THREE.Vector3(p.x, 0.55, p.y));
      const path = new THREE.BufferGeometry().setFromPoints(pathPts);
      const trail = new THREE.Line(
        path,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.42 })
      );
      scene.add(trail);

      const body = new THREE.Mesh(
        new THREE.CapsuleGeometry(0.52, 1.05, 6, 10),
        new THREE.MeshStandardMaterial({ color, metalness: 0.28, roughness: 0.32, emissive: color, emissiveIntensity: 0.08 })
      );
      body.castShadow = true;
      scene.add(body);

      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(1.08, 0.05, 10, 40),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.88 })
      );
      ring.rotation.x = Math.PI / 2;
      scene.add(ring);

      const glow = new THREE.Mesh(
        new THREE.CircleGeometry(1.4, 24),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.15, side: THREE.DoubleSide })
      );
      glow.rotation.x = -Math.PI / 2;
      scene.add(glow);

      const canvas = document.createElement('canvas');
      canvas.width = 256;
      canvas.height = 64;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = 'rgba(8,18,32,0.82)';
      ctx.beginPath();
      ctx.roundRect(4, 10, 248, 44, 12);
      ctx.fill();
      ctx.strokeStyle = '#' + color.toString(16).padStart(6, '0');
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = '#eaf2ff';
      ctx.font = 'bold 26px Inter, Arial';
      ctx.textAlign = 'center';
      ctx.fillText(id, 128, 40);
      const tex = new THREE.CanvasTexture(canvas);
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true }));
      sprite.scale.set(5.5, 1.4, 1);
      scene.add(sprite);

      actors.push({ id, points, body, ring, glow, sprite, color });
    });

    frameSlider.max = String(maxFrame);

    let playing = true;
    let playSpeed = 1.0;
    let currentFrame = 0;
    let accum = 0;
    const fps = 10;

    function setCamera(mode) {
      if (mode === 'iso') {
        camera.position.set(78, 78, 92);
        controls.target.set(60, 0, 26.65);
      } else if (mode === 'sideline') {
        camera.position.set(60, 28, 110);
        controls.target.set(60, 0, 26.65);
      } else if (mode === 'endzone') {
        camera.position.set(-18, 38, 26.65);
        controls.target.set(42, 0, 26.65);
      } else if (mode === 'top') {
        camera.position.set(60, 125, 26.7);
        controls.target.set(60, 0, 26.65);
      }
      controls.update();
    }

    document.querySelectorAll('.cam-btn').forEach((btn) => {
      btn.addEventListener('click', () => setCamera(btn.dataset.cam));
    });

    btnPlay.addEventListener('click', () => {
      playing = !playing;
      btnPlay.textContent = playing ? '⏸ PAUSE' : '▶ PLAY';
    });
    btnReset.addEventListener('click', () => {
      currentFrame = 0;
      accum = 0;
      frameSlider.value = '0';
      applyFrame(0);
    });
    speedSlider.addEventListener('input', () => {
      playSpeed = parseFloat(speedSlider.value);
      speedLabel.textContent = playSpeed.toFixed(2) + '× · ' + (fps * playSpeed).toFixed(1) + ' fps';
    });
    frameSlider.addEventListener('input', () => {
      currentFrame = parseInt(frameSlider.value, 10);
      accum = 0;
      applyFrame(currentFrame);
    });

    function applyFrame(f) {
      const stats = [];
      actors.forEach((a) => {
        const pts = a.points;
        let p = pts[0];
        for (let i = 0; i < pts.length; i++) {
          if (pts[i].frame <= f) p = pts[i];
          else break;
        }
        a.body.position.set(p.x, 1.2, p.y);
        a.ring.position.set(p.x, 0.08, p.y);
        a.glow.position.set(p.x, 0.02, p.y);
        a.sprite.position.set(p.x, 3.3, p.y);

        if (typeof p.heading_deg === 'number') {
          a.body.rotation.y = -THREE.MathUtils.degToRad(p.heading_deg);
        }

        // Pulse ring by speed
        const spd = p.speed ?? 0;
        a.ring.scale.setScalar(0.9 + Math.min(spd, 8) * 0.04);

        const acc = (p.acceleration ?? 0).toFixed(2);
        const brk = (p.braking ?? 0).toFixed(2);
        stats.push(
          `<div style="margin-bottom:10px;padding-bottom:10px;border-bottom:1px solid #1e3350">` +
          `<span style="color:#${a.color.toString(16).padStart(6,'0')};font-weight:700;letter-spacing:.04em">${a.id}</span><br/>` +
          `<span style="color:#91a2bb">Speed</span> <b>${spd.toFixed(2)}</b> yd/s<br/>` +
          `<span style="color:#91a2bb">Accel</span> <b>${acc}</b> · <span style="color:#91a2bb">Brake</span> <b>${brk}</b></div>`
        );
      });
      liveStats.innerHTML = stats.join('') || '<span style="color:#91a2bb">No players</span>';
      hudFrame.textContent = `FRAME ${f} / ${maxFrame} · ${(f / fps).toFixed(1)}s`;
      frameSlider.value = String(f);
    }

    applyFrame(0);

    const clock = new THREE.Clock();
    function animate() {
      requestAnimationFrame(animate);
      const dt = clock.getDelta();
      if (playing) {
        accum += dt * playSpeed;
        const step = 1 / fps;
        while (accum >= step) {
          accum -= step;
          currentFrame += 1;
          if (currentFrame > maxFrame) currentFrame = 0;
          applyFrame(currentFrame);
        }
      }
      // subtle ring spin
      actors.forEach((a) => {
        a.ring.rotation.z += dt * 0.4;
      });
      controls.update();
      renderer.render(scene, camera);
    }

    const resize = () => {
      camera.aspect = root.clientWidth / root.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(root.clientWidth, root.clientHeight);
    };
    new ResizeObserver(resize).observe(root);

    statusEl.textContent = 'Drag orbit · Scroll zoom · ' + actors.length + ' players · live playback';
    btnPlay.textContent = '⏸ PAUSE';
    animate();
    </script>
    """

    components.html(html.replace("__DATA__", payload), height=700, scrolling=False)
    st.caption(
        "Live dashboard: play/pause, scrub frames, change speed, switch cameras. "
        "Capsules, trails, glow rings, and kinematics update every frame."
    )

elif page == "Biomechanics Lab":
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">KINEMATIC FEATURE ANALYSIS</div>
          <h1>BIOMECHANICS LAB</h1>
          <p>Deep dive into speed, acceleration, braking, and turn rate for the selected athlete.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="badge badge-amber">SYNTHETIC COORDINATES</span>',
        unsafe_allow_html=True,
    )

    player = features[features.player_id == selected_player]
    a, b, c, d = st.columns(4)
    a.metric("Mean speed", f"{player.speed.mean():.2f}", "yd/s")
    b.metric("Mean accel", f"{player.acceleration.mean():.2f}", "yd/s²")
    c.metric("Peak braking", f"{player.braking.max():.2f}", "yd/s²")
    d.metric("Peak turn rate", f"{player.turn_rate_deg_s.abs().max():.1f}", "°/s")

    st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="panel"><p class="panel-title">MECHANIC TIME SERIES</p>', unsafe_allow_html=True)
        metric = st.selectbox(
            "Mechanic",
            ["speed", "acceleration", "braking", "turn_rate_deg_s"],
            key="bio_metric",
        )
        fig = px.area(
            player,
            x="time_seconds",
            y=metric,
            color_discrete_sequence=[PALETTE[0]],
            labels={"time_seconds": "Time (s)", metric: metric.replace("_", " ")},
        )
        fig.update_traces(line=dict(width=2.5), fillcolor="rgba(73,226,223,0.15)")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel"><p class="panel-title">PLAYER RADAR PROFILE</p>', unsafe_allow_html=True)
        row = summary[summary.player_id == selected_player].iloc[0]

        def _norm(val, col):
            mx = summary[col].max()
            return float(val / mx) if mx and mx > 0 else 0.0

        cats = ["Speed mean", "Speed max", "Accel mean", "Braking max", "Turn max"]
        vals = [
            _norm(row.get("speed_mean", 0), "speed_mean"),
            _norm(row.get("speed_max", 0), "speed_max"),
            _norm(row.get("acceleration_mean", 0), "acceleration_mean"),
            _norm(row.get("braking_max", 0), "braking_max"),
            _norm(row.get("turn_rate_deg_s_max", 0) if "turn_rate_deg_s_max" in row else row.get("turn_rate_deg_s_mean", 0), "turn_rate_deg_s_max" if "turn_rate_deg_s_max" in summary.columns else "turn_rate_deg_s_mean"),
        ]
        fig_r = go.Figure()
        fig_r.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=cats + [cats[0]],
                fill="toself",
                fillcolor="rgba(73,226,223,0.2)",
                line=dict(color="#49e2df", width=2),
                name=selected_player,
            )
        )
        fig_r.update_layout(
            polar=dict(
                bgcolor="rgba(7,17,30,0.6)",
                radialaxis=dict(visible=True, range=[0, 1], gridcolor="#233653", tickfont=dict(size=10)),
                angularaxis=dict(gridcolor="#233653", tickfont=dict(size=11)),
            ),
            showlegend=False,
            height=320,
        )
        st.plotly_chart(style_fig(fig_r), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><p class="panel-title">PATH ON FIELD · SPEED COLOR</p>', unsafe_allow_html=True)
    fig_p = px.scatter(
        player,
        x="x",
        y="y",
        color="speed",
        color_continuous_scale=["#0f3d32", "#49e2df", "#ffb454"],
        size="acceleration",
        size_max=14,
        labels={"x": "X (yards)", "y": "Y (yards)", "speed": "Speed"},
    )
    fig_p.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(style_fig(fig_p, 360), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><p class="panel-title">FRAME TABLE</p>', unsafe_allow_html=True)
    st.dataframe(
        player[
            ["frame", "time_seconds", "x", "y", "speed", "acceleration", "braking", "turn_rate_deg_s"]
        ].round(3),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Model Studio":
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">RESEARCH-GRADE EVALUATION</div>
          <h1>MODEL STUDIO</h1>
          <p>Upload observed data · temporal holdout · baseline vs Random Forest vs Gradient Boosting.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="badge badge-amber">DO NOT USE SYNTHETIC DEMO ROWS FOR CLAIMS</span>',
        unsafe_allow_html=True,
    )
    st.caption("Results are only as valid as the provenance, labels, and sampling design of your uploaded data.")

    st.markdown('<div class="panel"><p class="panel-title">DATASET UPLOAD</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Research dataset (CSV or Parquet)", type=["csv", "parquet"], key="model_upload"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is not None:
        try:
            uploaded_frame = (
                pd.read_parquet(uploaded)
                if uploaded.name.lower().endswith((".parquet", ".pq"))
                else pd.read_csv(uploaded)
            )
            quality = profile_dataset(uploaded_frame)
            st.markdown('<div class="panel"><p class="panel-title">DATA QUALITY</p>', unsafe_allow_html=True)
            q1, q2, q3 = st.columns(3)
            q1.metric("Rows", f"{quality.rows:,}")
            q2.metric("Columns", f"{quality.columns}")
            q3.metric("Missing cells", f"{quality.missing_cells:,}")
            with st.expander("Full quality report", expanded=False):
                st.json(quality.to_dict())
            st.markdown("</div>", unsafe_allow_html=True)

            columns = uploaded_frame.columns.tolist()
            if len(columns) >= 3:
                st.markdown('<div class="panel"><p class="panel-title">MODEL CONFIG</p>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                with c1:
                    target_col = st.selectbox("Numeric outcome / target", columns, index=len(columns) - 1)
                with c2:
                    time_options = [c for c in columns if c != target_col]
                    time_col = st.selectbox("Chronological split column", time_options)
                candidates = [c for c in columns if c not in {target_col, time_col}]
                defaults = [
                    c
                    for c in candidates
                    if pd.api.types.is_numeric_dtype(uploaded_frame[c])
                    and not any(token in c.lower() for token in ("id", "player", "game", "play"))
                ]
                feature_cols = st.multiselect(
                    "Predictor features (target and time excluded)", candidates, default=defaults
                )
                fraction = st.slider("Future holdout fraction", 0.10, 0.40, 0.20, 0.05)
                run = st.button("RUN TEMPORAL MODEL EVALUATION", type="primary", use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

                if run:
                    try:
                        result = evaluate_regression(
                            uploaded_frame,
                            target_col=target_col,
                            time_col=time_col,
                            feature_cols=feature_cols,
                            test_fraction=fraction,
                        )
                        st.session_state["kinetic_model_result"] = result
                        st.session_state["kinetic_model_signature"] = f"{uploaded.name}:{target_col}:{time_col}"
                        st.success("Temporal evaluation completed. Metrics use future holdout rows only.")
                    except Exception as exc:
                        st.error(f"Evaluation could not run: {exc}")
            else:
                st.error("The uploaded dataset needs at least three columns.")

            result = st.session_state.get("kinetic_model_result")
            if result is not None and st.session_state.get("kinetic_model_signature", "").startswith(
                uploaded.name + ":"
            ):
                st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
                st.markdown('<div class="panel"><p class="panel-title">FUTURE HOLDOUT SCORECARD</p>', unsafe_allow_html=True)
                st.caption(
                    f"Train {result['train_rows']:,} · Holdout {result['holdout_rows']:,} · "
                    f"Cutoff {result['cutoff']}"
                )
                st.dataframe(result["metrics"].round(4), use_container_width=True, hide_index=True)
                st.markdown("</div>", unsafe_allow_html=True)

                left, right = st.columns(2)
                with left:
                    st.markdown('<div class="panel"><p class="panel-title">PERMUTATION IMPORTANCE</p>', unsafe_allow_html=True)
                    importance_fig = px.bar(
                        result["importance"],
                        x="importance_mean",
                        y="feature",
                        orientation="h",
                        error_x="importance_std",
                        color_discrete_sequence=[PALETTE[2]],
                        title=None,
                    )
                    st.plotly_chart(style_fig(importance_fig, 360), use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                with right:
                    st.markdown('<div class="panel"><p class="panel-title">ACTUAL VS PREDICTED</p>', unsafe_allow_html=True)
                    pred = result["predictions"].reset_index(drop=True)
                    pred_fig = px.scatter(
                        pred,
                        x="actual",
                        y="predicted_gradient_boosting",
                        color="residual",
                        color_continuous_scale="RdBu",
                        title=None,
                    )
                    st.plotly_chart(style_fig(pred_fig, 360), use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                st.markdown('<div class="panel"><p class="panel-title">HOLDOUT PREDICTIONS</p>', unsafe_allow_html=True)
                st.dataframe(result["predictions"].round(4), use_container_width=True)
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        "Download predictions",
                        result["predictions"].to_csv().encode("utf-8"),
                        "kinetic_holdout_predictions.csv",
                        "text/csv",
                        use_container_width=True,
                    )
                with d2:
                    st.download_button(
                        "Download metrics",
                        result["metrics"].to_csv(index=False).encode("utf-8"),
                        "kinetic_model_metrics.csv",
                        "text/csv",
                        use_container_width=True,
                    )
                st.markdown("</div>", unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Could not read this file: {exc}")

elif page == "Data Explorer":
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">TRANSPARENT DATA ACCESS</div>
          <h1>DATA EXPLORER</h1>
          <p>Inspect and export the synthetic tracking and engineered feature tables.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="badge">GENERATED LOCALLY · NO REAL NFL DATA</span>',
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Raw rows", f"{len(raw):,}")
    m2.metric("Feature rows", f"{len(features):,}")
    m3.metric("Players", f"{features.player_id.nunique()}")

    st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇ Synthetic tracking CSV",
            raw.to_csv(index=False),
            "kinetic_synthetic_tracking.csv",
            "text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "⬇ Engineered features CSV",
            features.to_csv(index=False),
            "kinetic_synthetic_features.csv",
            "text/csv",
            use_container_width=True,
        )

    tab1, tab2 = st.tabs(["Features table", "Distribution charts"])
    with tab1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.dataframe(features, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with tab2:
        st.markdown('<div class="panel"><p class="panel-title">FEATURE DISTRIBUTIONS</p>', unsafe_allow_html=True)
        dist_cols = [c for c in ["speed", "acceleration", "braking", "turn_rate_deg_s"] if c in features.columns]
        fig = make_subplots(rows=2, cols=2, subplot_titles=dist_cols)
        for i, col in enumerate(dist_cols):
            r, c = divmod(i, 2)
            fig.add_trace(
                go.Histogram(
                    x=features[col],
                    name=col,
                    marker_color=PALETTE[i % len(PALETTE)],
                    opacity=0.85,
                    showlegend=False,
                ),
                row=r + 1,
                col=c + 1,
            )
        fig.update_layout(height=420)
        st.plotly_chart(style_fig(fig), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

else:
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">PROJECT NOTES</div>
          <h1>ABOUT KINET!C</h1>
          <p>Experimental platform for movement intelligence, biomechanics, and temporal modeling.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="card-grid">
          <div class="feature-card">
            <h4>Mission</h4>
            <p>Reveal movement mechanics that box scores and combine summaries miss.</p>
          </div>
          <div class="feature-card">
            <h4>Live 3D</h4>
            <p>Three.js field with playback, scrubbing, camera presets, and frame-synced stats.</p>
          </div>
          <div class="feature-card">
            <h4>Biomechanics</h4>
            <p>Speed, acceleration, braking, turn rate — engineered per player and play.</p>
          </div>
          <div class="feature-card">
            <h4>Model Studio</h4>
            <p>Temporal holdout evaluation with importance and residual exports.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown(
        """
        ### Research integrity
        The companion research notebook examines observational associations between Combine braking
        mechanics and receiving separation. Results must not be presented as causal evidence or as
        model performance from this application.

        ### Roadmap
        1. Licensed real tracking adapters
        2. Tactical overlays on the 3D arena
        3. Nested temporal validation & uncertainty
        4. API persistence and one-click deploy
        5. Model / data cards and experiment registry

        ### Disclaimer
        KINET!C is a research prototype — not an official NFL product, medical tool, or guaranteed
        scouting system.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)
