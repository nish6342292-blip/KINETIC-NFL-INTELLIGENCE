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
    return raw, build_features(raw), summarize_players(build_features(raw))

raw, features, summary = load_demo(6, 80, 17)

with st.sidebar:
    st.markdown("## 🏈 KINET!C")
    st.caption("NFL INTELLIGENCE ARENA · FOUNDATION")
    page = st.radio("COMMAND NAVIGATION", ["Command Center", "3D Field Arena", "Biomechanics Lab", "Model Studio", "Data Explorer", "About & Data"])
    st.divider()
    st.markdown("**DEMO CONTROLS**")
    selected_player = st.selectbox("Select player", summary["player_id"].tolist())
    st.caption("All displayed tracking records are synthetic demonstration data.")

if page == "Command Center":
    st.markdown('<div class="hero"><div class="kicker">THINK IN MOTION · DISCOVER THE MECHANICS</div><h1>KINET!C COMMAND CENTER</h1><p>Explore movement mechanics through a synthetic tracking-data demonstration.</p></div>', unsafe_allow_html=True)
    st.warning("SYNTHETIC DEMO MODE — these trajectories are generated for interface testing and are not real NFL tracking observations.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DEMO ATHLETES", f"{features.player_id.nunique():,}")
    c2.metric("TRACKING FRAMES", f"{len(features):,}")
    c3.metric("MEAN SPEED", f"{features.speed.mean():.2f}", "yards / second")
    c4.metric("PEAK BRAKING", f"{features.braking.max():.2f}", "yards / second²")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Movement signature")
        fig = px.line(features, x="time_seconds", y="speed", color="player_id", template="plotly_dark",
                      labels={"time_seconds":"Time (s)", "speed":"Speed (yd/s)", "player_id":"Demo player"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Player mechanics snapshot")
        st.dataframe(summary.round(3), use_container_width=True, hide_index=True)
    st.caption("Metrics above summarize generated demo coordinates only. They are not NFL benchmarks.")

elif page == "3D Field Arena":
    st.markdown('<div class="kicker">IMMERSIVE TRACKING ENVIRONMENT</div><h1>3D FIELD ARENA</h1>', unsafe_allow_html=True)
    st.warning("Synthetic demonstration trajectories. 3D visualization is a prototype and not an official NFL field model.")
    player_rows = features[["player_id", "frame", "x", "y", "speed"]].to_dict(orient="records")
    payload = json.dumps(player_rows)
    html = """
    <div id="kinetic3d" style="width:100%;height:620px;border:1px solid #29415e;border-radius:16px;overflow:hidden;background:#07111e;position:relative">
      <div style="position:absolute;z-index:2;top:14px;left:16px;color:#b8cce2;font:12px Inter,Arial;letter-spacing:2px">KINET!C / SYNTHETIC FIELD SIMULATION</div>
      <div id="status" style="position:absolute;z-index:2;bottom:12px;left:16px;color:#7fe8e1;font:12px Inter,Arial">Loading 3D arena…</div>
    </div>
    <script type="importmap">
    {"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}
    </script>
    <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
    const rows = __DATA__;
    const root = document.getElementById('kinetic3d');
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x07111e);
    scene.fog = new THREE.Fog(0x07111e, 100, 230);
    const camera = new THREE.PerspectiveCamera(48, root.clientWidth/root.clientHeight, .1, 500);
    camera.position.set(78, 78, 92);
    const renderer = new THREE.WebGLRenderer({antialias:true});
    renderer.setPixelRatio(Math.min(devicePixelRatio,2)); renderer.setSize(root.clientWidth,root.clientHeight);
    renderer.shadowMap.enabled = true; root.appendChild(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true; controls.target.set(60,0,26);
    scene.add(new THREE.HemisphereLight(0xb9dcff,0x14251b,2.1));
    const key = new THREE.DirectionalLight(0xffffff,2.2); key.position.set(40,80,20); key.castShadow=true; scene.add(key);
    const field = new THREE.Mesh(new THREE.PlaneGeometry(120,53.3),new THREE.MeshStandardMaterial({color:0x123c35,roughness:.88}));
    field.rotation.x=-Math.PI/2; field.position.set(60,-.15,26.65); field.receiveShadow=true; scene.add(field);
    const lineMat = new THREE.LineBasicMaterial({color:0xd4e9d9,transparent:true,opacity:.75});
    for(let x=0;x<=120;x+=5){const g=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x,.03,0),new THREE.Vector3(x,.03,53.3)]);scene.add(new THREE.Line(g,lineMat));}
    for(const y of [0,53.3]){const g=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0,.04,y),new THREE.Vector3(120,.04,y)]);scene.add(new THREE.Line(g,lineMat));}
    const groups = new Map();
    rows.forEach(r=>{if(!groups.has(r.player_id))groups.set(r.player_id,[]);groups.get(r.player_id).push(r)});
    const palette=[0x45e0df,0xffb454,0xa78bfa,0xf472b6,0x8bd17c,0x60a5fa];
    const actors=[];
    [...groups.entries()].forEach(([id,points],i)=>{
      points.sort((a,b)=>a.frame-b.frame);
      const color=palette[i%palette.length];
      const path=new THREE.BufferGeometry().setFromPoints(points.map(p=>new THREE.Vector3(p.x,.45,p.y)));
      const trail=new THREE.Line(path,new THREE.LineBasicMaterial({color,transparent:true,opacity:.62}));scene.add(trail);
      const body=new THREE.Mesh(new THREE.CapsuleGeometry(.65,1.1,4,8),new THREE.MeshStandardMaterial({color,metalness:.2,roughness:.35}));
      body.castShadow=true;scene.add(body);
      const ring=new THREE.Mesh(new THREE.TorusGeometry(1.1,.045,8,36),new THREE.MeshBasicMaterial({color,transparent:true,opacity:.8}));
      ring.rotation.x=Math.PI/2;scene.add(ring);
      actors.push({id,points,body,ring});
    });
    const clock=new THREE.Clock(); let elapsed=0;
    function animate(){requestAnimationFrame(animate);elapsed+=clock.getDelta();
      actors.forEach((a,i)=>{const k=Math.floor((elapsed*10+i*9)%a.points.length);const p=a.points[k];a.body.position.set(p.x,1.2,p.y);a.ring.position.set(p.x,.08,p.y);});
      controls.update();renderer.render(scene,camera);
    }
    const resize=()=>{camera.aspect=root.clientWidth/root.clientHeight;camera.updateProjectionMatrix();renderer.setSize(root.clientWidth,root.clientHeight)};
    new ResizeObserver(resize).observe(root);document.getElementById('status').textContent='Orbit: drag · Zoom: scroll · ' + actors.length + ' synthetic player paths';animate();
    </script>
    """
    components.html(html.replace("__DATA__", payload), height=635, scrolling=False)

elif page == "Biomechanics Lab":
    st.markdown('<div class="kicker">KINEMATIC FEATURE ANALYSIS</div><h1>BIOMECHANICS LAB</h1>', unsafe_allow_html=True)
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
    st.dataframe(player[["frame","time_seconds","x","y","speed","acceleration","braking","turn_rate_deg_s"]].round(3),
                 use_container_width=True, hide_index=True)

elif page == "Data Explorer":
    st.markdown('<div class="kicker">TRANSPARENT DATA ACCESS</div><h1>DATA EXPLORER</h1>', unsafe_allow_html=True)
    st.info("This page contains generated demonstration records. No real NFL dataset is bundled.")
    st.download_button("Download synthetic tracking CSV", raw.to_csv(index=False), "kinetic_synthetic_tracking.csv", "text/csv")
    st.download_button("Download engineered features CSV", features.to_csv(index=False), "kinetic_synthetic_features.csv", "text/csv")
    st.dataframe(features, use_container_width=True, hide_index=True)


elif page == "Model Studio":
    st.markdown('<div class="kicker">RESEARCH-GRADE EVALUATION</div><h1>MODEL STUDIO</h1>', unsafe_allow_html=True)
    st.markdown("Upload an observed dataset with a numeric outcome and a chronological column. KINET!C compares a median baseline, Random Forest and Gradient Boosting on a future-only holdout.")
    st.warning("Do not upload synthetic demo rows for scientific claims. Results are only as valid as the provenance, labels and sampling design of your uploaded data.")
    uploaded = st.file_uploader("Upload your research dataset (CSV or Parquet)", type=["csv", "parquet"], key="model_upload")
    if uploaded is not None:
        try:
            uploaded_frame = pd.read_parquet(uploaded) if uploaded.name.lower().endswith((".parquet", ".pq")) else pd.read_csv(uploaded)
            quality = profile_dataset(uploaded_frame)
            st.caption(f"Loaded {quality.rows:,} rows · {quality.columns} columns · {quality.missing_cells:,} missing cells")
            with st.expander("Data-quality report", expanded=True):
                st.json(quality.to_dict())
            columns = uploaded_frame.columns.tolist()
            if len(columns) >= 3:
                c1, c2 = st.columns(2)
                with c1:
                    target_col = st.selectbox("Numeric outcome / target", columns, index=len(columns)-1)
                with c2:
                    time_options = [c for c in columns if c != target_col]
                    time_col = st.selectbox("Chronological split column", time_options)
                candidates = [c for c in columns if c not in {target_col, time_col}]
                defaults = [c for c in candidates if pd.api.types.is_numeric_dtype(uploaded_frame[c]) and not any(token in c.lower() for token in ("id", "player", "game", "play"))]
                feature_cols = st.multiselect("Predictor features (target and time are always excluded)", candidates, default=defaults)
                fraction = st.slider("Future holdout fraction", 0.10, 0.40, 0.20, 0.05)
                if st.button("RUN TEMPORAL MODEL EVALUATION", type="primary", use_container_width=True):
                    try:
                        result = evaluate_regression(
                            uploaded_frame, target_col=target_col, time_col=time_col,
                            feature_cols=feature_cols, test_fraction=fraction,
                        )
                        st.session_state["kinetic_model_result"] = result
                        st.session_state["kinetic_model_signature"] = f"{uploaded.name}:{target_col}:{time_col}"
                        st.success("Temporal evaluation completed. Metrics below use future holdout rows only.")
                    except Exception as exc:
                        st.error(f"Evaluation could not run: {exc}")
            else:
                st.error("The uploaded dataset needs at least three columns.")
            result = st.session_state.get("kinetic_model_result")
            if result is not None and st.session_state.get("kinetic_model_signature", "").startswith(uploaded.name + ":"):
                st.divider()
                st.subheader("Future holdout scorecard")
                st.caption(f"Training rows: {result['train_rows']:,} · Future holdout rows: {result['holdout_rows']:,} · First holdout time: {result['cutoff']}")
                st.dataframe(result["metrics"].round(4), use_container_width=True, hide_index=True)
                left, right = st.columns(2)
                with left:
                    importance_fig = px.bar(result["importance"], x="importance_mean", y="feature", orientation="h",
                                            error_x="importance_std", template="plotly_dark",
                                            title="Permutation importance · future holdout")
                    importance_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(importance_fig, use_container_width=True)
                with right:
                    pred = result["predictions"].reset_index(drop=True)
                    pred_fig = px.scatter(pred, x="actual", y="predicted_gradient_boosting", color="residual",
                                          color_continuous_scale="RdBu", template="plotly_dark",
                                          title="Actual vs predicted · Gradient Boosting")
                    pred_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(pred_fig, use_container_width=True)
                st.subheader("Holdout predictions and residuals")
                st.dataframe(result["predictions"].round(4), use_container_width=True)
                st.download_button("Download holdout predictions", result["predictions"].to_csv().encode("utf-8"),
                                   "kinetic_holdout_predictions.csv", "text/csv")
                st.download_button("Download model metrics", result["metrics"].to_csv(index=False).encode("utf-8"),
                                   "kinetic_model_metrics.csv", "text/csv")
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

else:
    st.markdown('<div class="kicker">PROJECT NOTES</div><h1>ABOUT KINET!C</h1>', unsafe_allow_html=True)
    st.markdown("""
    ### Mission
    Reveal movement mechanics that conventional box-score and combine summaries can miss.

    ### Current implementation
    - Synthetic tracking generator and kinematic feature pipeline.
    - Interactive Streamlit dashboard and experimental Three.js field.
    - Automated tests for feature boundaries and summary behavior.

    ### Research integrity
    The separate KINET!C research notebook examines observational associations between Combine braking mechanics and receiving separation. Its results must not be presented as causal evidence or as model performance from this application.

    ### Next engineering milestones
    Real-data schema adapters, data-quality reports, temporal model evaluation, uncertainty intervals, explainability, API persistence, richer 3D playback and deployment.
    """)
