from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.demo_data import generate_demo_tracking
from src.features import build_features, summarize_players
from src.data_io import validate_tracking, profile_dataset
from src.modeling import evaluate_regression

st.set_page_config(
    page_title="KINET!C | NFL Intelligence Arena",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
:root { --ink:#eaf2ff; --muted:#91a2bb; --panel:#101b2d; --line:#233653; --cyan:#49e2df; }
.stApp { background: radial-gradient(ellipse at 80% 0%, #17304a 0%, #091321 48%, #060c15 100%); color:var(--ink); }
h1,h2,h3 { font-family:'Barlow Condensed',sans-serif !important; letter-spacing:.04em; }
.block-container { padding-top:1.5rem; max-width:1600px; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#14243a,#0d1727); border:1px solid var(--line); padding:16px; border-radius:14px; }
[data-testid="stMetricValue"] { color:var(--cyan); }
[data-testid="stSidebar"] { background:#08111e; border-right:1px solid var(--line); }
.kicker { color:var(--cyan); font-size:12px; letter-spacing:.22em; font-weight:700; }
.hero { padding:24px 28px; border:1px solid #29415e; border-radius:18px; background:linear-gradient(110deg,rgba(21,46,70,.92),rgba(10,20,34,.84)); }
.hero h1 { font-size:52px; margin:0; color:#f4f8ff; }
.hero p { color:#a8bad0; margin:4px 0 0 0; }
.panel { border:1px solid var(--line); border-radius:14px; padding:16px; background:rgba(13,25,42,.8); }
.small-muted { color:#91a2bb; font-size:12px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_demo(players: int, frames: int, seed: int):
    raw = generate_demo_tracking(players=players, frames=frames, seed=seed)
    feats = build_features(raw)
    return raw, feats, summarize_players(feats)

raw, features, summary = load_demo(6, 80, 17)

with st.sidebar:
    st.markdown("## 🏈 KINET!C")
    st.caption("NFL INTELLIGENCE ARENA · LIVE 3D")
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
    )
    st.divider()
    st.markdown("**DEMO CONTROLS**")
    selected_player = st.selectbox("Select player", summary["player_id"].tolist())
    st.caption("All displayed tracking records are synthetic demonstration data.")

if page == "Command Center":
    st.markdown(
        '<div class="hero"><div class="kicker">THINK IN MOTION · DISCOVER THE MECHANICS</div>'
        "<h1>KINET!C COMMAND CENTER</h1>"
        "<p>Explore movement mechanics through a synthetic tracking-data demonstration.</p></div>",
        unsafe_allow_html=True,
    )
    st.warning(
        "SYNTHETIC DEMO MODE — these trajectories are generated for interface testing and are not real NFL tracking observations."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DEMO ATHLETES", f"{features.player_id.nunique():,}")
    c2.metric("TRACKING FRAMES", f"{len(features):,}")
    c3.metric("MEAN SPEED", f"{features.speed.mean():.2f}", "yards / second")
    c4.metric("PEAK BRAKING", f"{features.braking.max():.2f}", "yards / second²")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Movement signature")
        fig = px.line(
            features,
            x="time_seconds",
            y="speed",
            color="player_id",
            template="plotly_dark",
            labels={"time_seconds": "Time (s)", "speed": "Speed (yd/s)", "player_id": "Demo player"},
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Player mechanics snapshot")
        st.dataframe(summary.round(3), use_container_width=True, hide_index=True)
    st.caption("Metrics above summarize generated demo coordinates only. They are not NFL benchmarks.")

elif page == "3D Live Dashboard":
    st.markdown(
        '<div class="kicker">IMMERSIVE LIVE TRACKING</div><h1>3D LIVE DASHBOARD</h1>',
        unsafe_allow_html=True,
    )
    st.warning(
        "Synthetic demonstration trajectories. 3D visualization is a prototype and not an official NFL field model."
    )

    cols = ["player_id", "frame", "time_seconds", "x", "y", "speed", "acceleration", "braking", "heading_deg"]
    player_rows = features[cols].to_dict(orient="records")
    payload = json.dumps(player_rows)

    html = r"""
    <div id="kinetic-shell" style="font-family:Inter,system-ui,sans-serif;color:#eaf2ff;">
      <div style="display:grid;grid-template-columns:1fr 280px;gap:14px;">
        <div id="kinetic3d" style="width:100%;height:640px;border:1px solid #29415e;border-radius:16px;overflow:hidden;background:#07111e;position:relative">
          <div style="position:absolute;z-index:3;top:12px;left:14px;color:#b8cce2;font:11px Inter,Arial;letter-spacing:2px">KINET!C · LIVE 3D ARENA</div>
          <div id="hud-frame" style="position:absolute;z-index:3;top:12px;right:14px;background:rgba(8,18,32,.75);border:1px solid #2a4462;border-radius:10px;padding:8px 12px;font:12px Inter,Arial;color:#7fe8e1">FRAME 0 / 0</div>
          <div id="status" style="position:absolute;z-index:3;bottom:12px;left:14px;color:#91a2bb;font:11px Inter,Arial">Loading 3D arena…</div>
        </div>
        <div style="display:flex;flex-direction:column;gap:12px;">
          <div style="border:1px solid #29415e;border-radius:14px;background:rgba(13,25,42,.9);padding:14px;">
            <div style="color:#49e2df;font:11px Inter;letter-spacing:2px;font-weight:700;margin-bottom:10px">PLAYBACK</div>
            <div style="display:flex;gap:8px;margin-bottom:10px;">
              <button id="btn-play" style="flex:1;background:#49e2df;color:#061018;border:0;border-radius:8px;padding:10px;font-weight:700;cursor:pointer">▶ PLAY</button>
              <button id="btn-reset" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:8px;padding:10px 12px;cursor:pointer">↺</button>
            </div>
            <label style="font:11px Inter;color:#91a2bb">Speed</label>
            <input id="speed-slider" type="range" min="0.25" max="3" step="0.25" value="1" style="width:100%;margin:6px 0 10px"/>
            <label style="font:11px Inter;color:#91a2bb">Scrub frame</label>
            <input id="frame-slider" type="range" min="0" max="79" step="1" value="0" style="width:100%;margin:6px 0 4px"/>
            <div id="speed-label" style="font:11px Inter;color:#7fe8e1;margin-top:4px">1.0× · 10 fps</div>
          </div>
          <div style="border:1px solid #29415e;border-radius:14px;background:rgba(13,25,42,.9);padding:14px;flex:1;">
            <div style="color:#49e2df;font:11px Inter;letter-spacing:2px;font-weight:700;margin-bottom:10px">LIVE STATS</div>
            <div id="live-stats" style="font:12px Inter;line-height:1.55;color:#c9d8eb"></div>
          </div>
          <div style="border:1px solid #29415e;border-radius:14px;background:rgba(13,25,42,.9);padding:14px;">
            <div style="color:#49e2df;font:11px Inter;letter-spacing:2px;font-weight:700;margin-bottom:10px">CAMERA</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
              <button class="cam-btn" data-cam="iso" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:8px;padding:8px;cursor:pointer;font:11px Inter">Isometric</button>
              <button class="cam-btn" data-cam="sideline" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:8px;padding:8px;cursor:pointer;font:11px Inter">Sideline</button>
              <button class="cam-btn" data-cam="endzone" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:8px;padding:8px;cursor:pointer;font:11px Inter">End zone</button>
              <button class="cam-btn" data-cam="top" style="background:#1a2d44;color:#cfe0f5;border:1px solid #35506e;border-radius:8px;padding:8px;cursor:pointer;font:11px Inter">Top-down</button>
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
    scene.fog = new THREE.Fog(0x07111e, 110, 260);

    const camera = new THREE.PerspectiveCamera(48, root.clientWidth / root.clientHeight, 0.1, 500);
    camera.position.set(78, 78, 92);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(root.clientWidth, root.clientHeight);
    renderer.shadowMap.enabled = true;
    root.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(60, 0, 26.65);

    scene.add(new THREE.HemisphereLight(0xb9dcff, 0x14251b, 1.8));
    const key = new THREE.DirectionalLight(0xffffff, 2.0);
    key.position.set(40, 90, 20);
    key.castShadow = true;
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x6aa8ff, 0.55);
    fill.position.set(-30, 40, -20);
    scene.add(fill);

    // Field surface
    const fieldMat = new THREE.MeshStandardMaterial({ color: 0x0f3d32, roughness: 0.9, metalness: 0.05 });
    const field = new THREE.Mesh(new THREE.PlaneGeometry(120, 53.3), fieldMat);
    field.rotation.x = -Math.PI / 2;
    field.position.set(60, -0.12, 26.65);
    field.receiveShadow = true;
    scene.add(field);

    // End zones
    const ezMat = new THREE.MeshStandardMaterial({ color: 0x0a2f4a, roughness: 0.85 });
    for (const [cx] of [[5], [115]]) {
      const ez = new THREE.Mesh(new THREE.PlaneGeometry(10, 53.3), ezMat);
      ez.rotation.x = -Math.PI / 2;
      ez.position.set(cx, -0.11, 26.65);
      scene.add(ez);
    }

    // Yard lines + hashes
    const lineMat = new THREE.LineBasicMaterial({ color: 0xd8eadc, transparent: true, opacity: 0.7 });
    const hashMat = new THREE.LineBasicMaterial({ color: 0xc5d9c8, transparent: true, opacity: 0.55 });
    for (let x = 0; x <= 120; x += 5) {
      const g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x, 0.04, 0),
        new THREE.Vector3(x, 0.04, 53.3),
      ]);
      scene.add(new THREE.Line(g, lineMat));
      if (x > 0 && x < 120 && x % 10 === 0) {
        for (const zy of [18.5, 29.8]) {
          const h = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(x - 0.5, 0.05, zy),
            new THREE.Vector3(x + 0.5, 0.05, zy),
          ]);
          scene.add(new THREE.Line(h, hashMat));
        }
      }
    }
    for (const y of [0, 53.3]) {
      const g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0.05, y),
        new THREE.Vector3(120, 0.05, y),
      ]);
      scene.add(new THREE.Line(g, lineMat));
    }

    // Goal posts (simple)
    const postMat = new THREE.MeshStandardMaterial({ color: 0xf5d76e, metalness: 0.6, roughness: 0.3 });
    function addGoal(x) {
      const uprightL = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 10, 8), postMat);
      uprightL.position.set(x, 5, 18.5);
      const uprightR = uprightL.clone();
      uprightR.position.set(x, 5, 34.8);
      const cross = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 16.3, 8), postMat);
      cross.rotation.z = Math.PI / 2;
      cross.position.set(x, 10, 26.65);
      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 4, 8), postMat);
      stem.position.set(x, 2, 26.65);
      scene.add(uprightL, uprightR, cross, stem);
    }
    addGoal(0);
    addGoal(120);

    // Group tracking data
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

      const pathPts = points.map((p) => new THREE.Vector3(p.x, 0.5, p.y));
      const path = new THREE.BufferGeometry().setFromPoints(pathPts);
      const trail = new THREE.Line(path, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.45 }));
      scene.add(trail);

      const body = new THREE.Mesh(
        new THREE.CapsuleGeometry(0.55, 1.0, 4, 8),
        new THREE.MeshStandardMaterial({ color, metalness: 0.25, roughness: 0.35 })
      );
      body.castShadow = true;
      scene.add(body);

      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(1.05, 0.05, 8, 36),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85 })
      );
      ring.rotation.x = Math.PI / 2;
      scene.add(ring);

      // Simple label sprite
      const canvas = document.createElement('canvas');
      canvas.width = 256;
      canvas.height = 64;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = 'rgba(8,18,32,0.75)';
      ctx.roundRect(0, 8, 256, 48, 10);
      ctx.fill();
      ctx.fillStyle = '#eaf2ff';
      ctx.font = 'bold 28px Inter, Arial';
      ctx.textAlign = 'center';
      ctx.fillText(id, 128, 42);
      const tex = new THREE.CanvasTexture(canvas);
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true }));
      sprite.scale.set(6, 1.5, 1);
      scene.add(sprite);

      actors.push({ id, points, body, ring, sprite, color });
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
        camera.position.set(-15, 35, 26.65);
        controls.target.set(40, 0, 26.65);
      } else if (mode === 'top') {
        camera.position.set(60, 120, 26.66);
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
        a.body.position.set(p.x, 1.15, p.y);
        a.ring.position.set(p.x, 0.08, p.y);
        a.sprite.position.set(p.x, 3.2, p.y);

        // Orient body roughly by heading if available
        if (typeof p.heading_deg === 'number') {
          a.body.rotation.y = -THREE.MathUtils.degToRad(p.heading_deg);
        }

        const spd = (p.speed ?? 0).toFixed(2);
        const acc = (p.acceleration ?? 0).toFixed(2);
        const brk = (p.braking ?? 0).toFixed(2);
        stats.push(
          `<div style="margin-bottom:8px;padding-bottom:8px;border-bottom:1px solid #1e3350">` +
          `<span style="color:#${a.color.toString(16).padStart(6, '0')};font-weight:700">${a.id}</span><br/>` +
          `Speed <b>${spd}</b> yd/s · Accel <b>${acc}</b><br/>Braking <b>${brk}</b> yd/s²</div>`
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
      controls.update();
      renderer.render(scene, camera);
    }

    const resize = () => {
      camera.aspect = root.clientWidth / root.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(root.clientWidth, root.clientHeight);
    };
    new ResizeObserver(resize).observe(root);

    statusEl.textContent = 'Drag to orbit · Scroll to zoom · ' + actors.length + ' players · live playback';
    btnPlay.textContent = '⏸ PAUSE';
    animate();
    </script>
    """

    components.html(html.replace("__DATA__", payload), height=680, scrolling=False)

    st.caption(
        "Live dashboard: play/pause, scrub frames, change playback speed, switch camera presets. "
        "Player capsules, trails, and live kinematic stats update every frame."
    )

elif page == "Biomechanics Lab":
    st.markdown(
        '<div class="kicker">KINEMATIC FEATURE ANALYSIS</div><h1>BIOMECHANICS LAB</h1>',
        unsafe_allow_html=True,
    )
    st.warning("All values below are derived from synthetic demo coordinates.")
    player = features[features.player_id == selected_player]
    a, b, c = st.columns(3)
    a.metric("Mean speed", f"{player.speed.mean():.2f} yd/s")
    b.metric("Mean acceleration", f"{player.acceleration.mean():.2f} yd/s²")
    c.metric("Peak braking", f"{player.braking.max():.2f} yd/s²")
    metric = st.selectbox("Mechanic", ["speed", "acceleration", "braking", "turn_rate_deg_s"])
    fig = px.line(player, x="time_seconds", y=metric, template="plotly_dark", title=f"{selected_player} · {metric}")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        player[["frame", "time_seconds", "x", "y", "speed", "acceleration", "braking", "turn_rate_deg_s"]].round(3),
        use_container_width=True,
        hide_index=True,
    )

elif page == "Data Explorer":
    st.markdown(
        '<div class="kicker">TRANSPARENT DATA ACCESS</div><h1>DATA EXPLORER</h1>',
        unsafe_allow_html=True,
    )
    st.info("This page contains generated demonstration records. No real NFL dataset is bundled.")
    st.download_button(
        "Download synthetic tracking CSV", raw.to_csv(index=False), "kinetic_synthetic_tracking.csv", "text/csv"
    )
    st.download_button(
        "Download engineered features CSV",
        features.to_csv(index=False),
        "kinetic_synthetic_features.csv",
        "text/csv",
    )
    st.dataframe(features, use_container_width=True, hide_index=True)

elif page == "Model Studio":
    st.markdown(
        '<div class="kicker">RESEARCH-GRADE EVALUATION</div><h1>MODEL STUDIO</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Upload an observed dataset with a numeric outcome and a chronological column. "
        "KINET!C compares a median baseline, Random Forest and Gradient Boosting on a future-only holdout."
    )
    st.warning(
        "Do not upload synthetic demo rows for scientific claims. Results are only as valid as the provenance, "
        "labels and sampling design of your uploaded data."
    )
    uploaded = st.file_uploader("Upload your research dataset (CSV or Parquet)", type=["csv", "parquet"], key="model_upload")
    if uploaded is not None:
        try:
            uploaded_frame = (
                pd.read_parquet(uploaded)
                if uploaded.name.lower().endswith((".parquet", ".pq"))
                else pd.read_csv(uploaded)
            )
            quality = profile_dataset(uploaded_frame)
            st.caption(
                f"Loaded {quality.rows:,} rows · {quality.columns} columns · {quality.missing_cells:,} missing cells"
            )
            with st.expander("Data-quality report", expanded=True):
                st.json(quality.to_dict())
            columns = uploaded_frame.columns.tolist()
            if len(columns) >= 3:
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
                    "Predictor features (target and time are always excluded)", candidates, default=defaults
                )
                fraction = st.slider("Future holdout fraction", 0.10, 0.40, 0.20, 0.05)
                if st.button("RUN TEMPORAL MODEL EVALUATION", type="primary", use_container_width=True):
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
                        st.success("Temporal evaluation completed. Metrics below use future holdout rows only.")
                    except Exception as exc:
                        st.error(f"Evaluation could not run: {exc}")
            else:
                st.error("The uploaded dataset needs at least three columns.")
            result = st.session_state.get("kinetic_model_result")
            if result is not None and st.session_state.get("kinetic_model_signature", "").startswith(
                uploaded.name + ":"
            ):
                st.divider()
                st.subheader("Future holdout scorecard")
                st.caption(
                    f"Training rows: {result['train_rows']:,} · Future holdout rows: {result['holdout_rows']:,} · "
                    f"First holdout time: {result['cutoff']}"
                )
                st.dataframe(result["metrics"].round(4), use_container_width=True, hide_index=True)
                left, right = st.columns(2)
                with left:
                    importance_fig = px.bar(
                        result["importance"],
                        x="importance_mean",
                        y="feature",
                        orientation="h",
                        error_x="importance_std",
                        template="plotly_dark",
                        title="Permutation importance · future holdout",
                    )
                    importance_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(importance_fig, use_container_width=True)
                with right:
                    pred = result["predictions"].reset_index(drop=True)
                    pred_fig = px.scatter(
                        pred,
                        x="actual",
                        y="predicted_gradient_boosting",
                        color="residual",
                        color_continuous_scale="RdBu",
                        template="plotly_dark",
                        title="Actual vs predicted · Gradient Boosting",
                    )
                    pred_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(pred_fig, use_container_width=True)
                st.subheader("Holdout predictions and residuals")
                st.dataframe(result["predictions"].round(4), use_container_width=True)
                st.download_button(
                    "Download holdout predictions",
                    result["predictions"].to_csv().encode("utf-8"),
                    "kinetic_holdout_predictions.csv",
                    "text/csv",
                )
                st.download_button(
                    "Download model metrics",
                    result["metrics"].to_csv(index=False).encode("utf-8"),
                    "kinetic_model_metrics.csv",
                    "text/csv",
                )
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

else:
    st.markdown('<div class="kicker">PROJECT NOTES</div><h1>ABOUT KINET!C</h1>', unsafe_allow_html=True)
    st.markdown(
        """
    ### Mission
    Reveal movement mechanics that conventional box-score and combine summaries can miss.

    ### Current implementation
    - Synthetic tracking generator and kinematic feature pipeline.
    - Interactive Streamlit dashboard with **live 3D playback** (play/pause, scrub, speed, camera presets).
    - Automated tests for feature boundaries and summary behavior.

    ### Research integrity
    The separate KINET!C research notebook examines observational associations between Combine braking mechanics and receiving separation. Its results must not be presented as causal evidence or as model performance from this application.

    ### Next engineering milestones
    Real-data schema adapters, richer tactical overlays, uncertainty intervals, explainability, API persistence, and deployment.
    """
    )
