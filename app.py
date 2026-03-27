"""
Exercise Form AI — Streamlit App
Run: streamlit run app.py
Requires: ultralytics, opencv-python, streamlit, scikit-learn, pickle
"""

import streamlit as st
import cv2
import numpy as np
import pickle
import tempfile
import os
from ultralytics import YOLO

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Exercise Form AI",
    page_icon="🏋️",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0d0d;
    color: #f0f0f0;
}

h1, h2, h3 {
    font-family: 'Space Mono', monospace;
    letter-spacing: -1px;
}

.block-container {
    padding-top: 2rem;
    max-width: 760px;
}

.stButton > button {
    background: #c8ff00;
    color: #0d0d0d;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    border: none;
    border-radius: 4px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    cursor: pointer;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

.result-box {
    border-radius: 8px;
    padding: 1.5rem 2rem;
    margin: 1.2rem 0;
    font-family: 'Space Mono', monospace;
}
.correct-box   { background: #0f2b1a; border: 2px solid #22c55e; }
.incorrect-box { background: #2b0f0f; border: 2px solid #ef4444; }

.angle-row {
    display: flex;
    justify-content: space-between;
    padding: 6px 0;
    border-bottom: 1px solid #222;
    font-size: 0.85rem;
}
.angle-label { color: #aaa; }
.angle-val   { font-family: 'Space Mono', monospace; font-weight: 700; }
.angle-ok    { color: #22c55e; }
.angle-warn  { color: #ef4444; }

.error-chip {
    display: inline-block;
    background: #3b1010;
    border: 1px solid #ef4444;
    color: #ef4444;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    margin: 4px 4px 4px 0;
    font-family: 'Space Mono', monospace;
}

.stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 12px;
    margin: 1rem 0;
}
.stat-card {
    background: #181818;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
.stat-num  { font-size: 1.8rem; font-family: 'Space Mono', monospace; color: #c8ff00; }
.stat-label { font-size: 0.75rem; color: #888; margin-top: 4px; }

hr { border-color: #222; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
ANGLE_KEYS = [
    "left_knee", "right_knee", "left_hip", "right_hip",
    "left_elbow", "right_elbow", "left_shoulder", "right_shoulder", "spine"
]

EXERCISE_CLASSES = [
    "WallPushups", "PushUps", "PullUps", "BenchPress",
    "BodyWeightSquats", "Lunges", "Squats",
    "JumpRope", "JumpingJack", "Rowing", "Other"
]

# ── Helper functions ───────────────────────────────────────────────────────────
def get_joint_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

def extract_key_angles(kps):
    def pt(i): return kps[i][:2]
    def vis(i): return not (kps[i][0] < 1 and kps[i][1] < 1)
    a = {}
    if vis(11) and vis(13) and vis(15): a["left_knee"]      = get_joint_angle(pt(11), pt(13), pt(15))
    if vis(12) and vis(14) and vis(16): a["right_knee"]     = get_joint_angle(pt(12), pt(14), pt(16))
    if vis(5)  and vis(11) and vis(13): a["left_hip"]       = get_joint_angle(pt(5),  pt(11), pt(13))
    if vis(6)  and vis(12) and vis(14): a["right_hip"]      = get_joint_angle(pt(6),  pt(12), pt(14))
    if vis(5)  and vis(7)  and vis(9):  a["left_elbow"]     = get_joint_angle(pt(5),  pt(7),  pt(9))
    if vis(6)  and vis(8)  and vis(10): a["right_elbow"]    = get_joint_angle(pt(6),  pt(8),  pt(10))
    if vis(7)  and vis(5)  and vis(11): a["left_shoulder"]  = get_joint_angle(pt(7),  pt(5),  pt(11))
    if vis(8)  and vis(6)  and vis(12): a["right_shoulder"] = get_joint_angle(pt(8),  pt(6),  pt(12))
    if vis(5)  and vis(11) and vis(12): a["spine"]          = get_joint_angle(pt(5),  pt(11), pt(12))
    return a

def summarize_video_angles(frame_angles):
    if not frame_angles:
        return {}
    summary = {}
    for k in ANGLE_KEYS:
        vals = [f[k] for f in frame_angles if k in f]
        if vals:
            summary[f"{k}_mean"] = np.mean(vals)
            summary[f"{k}_min"]  = np.min(vals)
            summary[f"{k}_max"]  = np.max(vals)
            summary[f"{k}_std"]  = np.std(vals)
    return summary

def label_form(exercise_class, summary):
    def get(key, default=90): return summary.get(key, default)
    if exercise_class in ["PushUps", "WallPushups", "HandstandPushups", "BenchPress"]:
        errors = []
        if min(get("left_elbow_min", 180), get("right_elbow_min", 180)) > 140:
            errors.append("insufficient elbow flexion")
        if get("spine_min", 180) < 120:
            errors.append("back sag")
        if min(get("left_hip_min", 180), get("right_hip_min", 180)) < 130:
            errors.append("hip sag")
        return ("incorrect", errors) if errors else ("correct", [])
    elif exercise_class in ["BodyWeightSquats", "Squats", "Lunges"]:
        errors = []
        if min(get("left_knee_min", 180), get("right_knee_min", 180)) > 130:
            errors.append("insufficient depth")
        if get("spine_min", 180) < 110:
            errors.append("excessive forward lean")
        if abs(get("left_knee_mean") - get("right_knee_mean")) > 25:
            errors.append("asymmetric knee bend")
        return ("incorrect", errors) if errors else ("correct", [])
    elif exercise_class in ["PullUps"]:
        errors = []
        if min(get("left_elbow_min", 180), get("right_elbow_min", 180)) > 100:
            errors.append("incomplete pull-up range")
        if abs(get("left_shoulder_mean") - get("right_shoulder_mean")) > 20:
            errors.append("shoulder asymmetry")
        return ("incorrect", errors) if errors else ("correct", [])
    else:
        errors = []
        if get("spine_min", 180) < 100:
            errors.append("poor spine alignment")
        if abs(get("left_shoulder_mean", 90) - get("right_shoulder_mean", 90)) > 25:
            errors.append("shoulder asymmetry")
        return ("incorrect", errors) if errors else ("correct", [])

def get_angle_status(angle_name, value):
    """Return True if angle looks healthy, False if flagged."""
    checks = {
        "spine":          lambda v: v > 130,
        "left_knee":      lambda v: 60 < v < 175,
        "right_knee":     lambda v: 60 < v < 175,
        "left_hip":       lambda v: v > 60,
        "right_hip":      lambda v: v > 60,
        "left_elbow":     lambda v: v < 170,
        "right_elbow":    lambda v: v < 170,
        "left_shoulder":  lambda v: 30 < v < 160,
        "right_shoulder": lambda v: 30 < v < 160,
    }
    fn = checks.get(angle_name, lambda v: True)
    return fn(value)

@st.cache_resource
def load_model():
    model_path = os.path.abspath(os.path.join(os.getcwd(), "model", "exercise_model.pkl"))

    if not os.path.exists(model_path):
        st.error(f"Model not found at: {model_path}")
        return None, None

    with open(model_path, "rb") as f:
        data = pickle.load(f)

    return data["model"], data["features"]

@st.cache_resource
def load_yolo():
    yolo_path = os.path.abspath(os.path.join(os.getcwd(), "yolov8n-pose.pt"))

    if not os.path.exists(yolo_path):
        st.error(f"YOLO model not found at: {yolo_path}")

    return YOLO(yolo_path)

def process_video(video_path, yolo_model, max_frames=40):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return [], 0

    sample_indices = set(np.linspace(0, total - 1, min(max_frames, total), dtype=int))
    frame_angles = []
    frame_idx = 0
    annotated_frame = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in sample_indices:
            results = yolo_model(frame, verbose=False)
            for r in results:
                if r.keypoints is not None and len(r.keypoints.xy) > 0:
                    kps = r.keypoints.xy[0].cpu().numpy()
                    if kps.shape[0] == 17:
                        angles = extract_key_angles(kps)
                        if angles:
                            frame_angles.append(angles)
                            if annotated_frame is None:
                                annotated_frame = r.plot()
                        break
        frame_idx += 1

    cap.release()
    return frame_angles, annotated_frame

# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown("# 🏋️ Exercise Form AI")
st.markdown("Upload a short exercise video and get instant biomechanical feedback.")
st.markdown("---")

# Load models
clf, feature_cols = load_model()
yolo = load_yolo()

if clf is None:
    st.error("⚠️ Model not found. Make sure `model/exercise_model.pkl` exists.")
    st.stop()

# Exercise selector + upload
col1, col2 = st.columns([1, 2])
with col1:
    exercise = st.selectbox("Exercise type", EXERCISE_CLASSES)
with col2:
    uploaded = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])

if uploaded and st.button("▶ Analyse Form"):
    # Save to temp file
    suffix = os.path.splitext(uploaded.name)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    with st.spinner("Running pose estimation…"):
        frame_angles, annotated = process_video(tmp_path, yolo)
    os.unlink(tmp_path)

    if not frame_angles:
        st.error("No pose detected in this video. Try a clearer, well-lit clip.")
        st.stop()

    summary = summarize_video_angles(frame_angles)

    # ── ML prediction ──────────────────────────────────────────────────────────
    row = {fc: summary.get(fc, 0) for fc in feature_cols}
    X_input = np.array([list(row.values())])
    pred = clf.predict(X_input)[0]
    proba = clf.predict_proba(X_input)[0]
    confidence = round(float(max(proba)) * 100, 1)

    # ── Rule-based errors ──────────────────────────────────────────────────────
    _, errors = label_form(exercise, summary)
    label = "correct" if pred == 1 else "incorrect"

    # ── Stats ──────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-num">{len(frame_angles)}</div>
            <div class="stat-label">Frames analysed</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">{len(summary) // 4}</div>
            <div class="stat-label">Joints tracked</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">{confidence}%</div>
            <div class="stat-label">Confidence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Result banner ──────────────────────────────────────────────────────────
    if label == "correct":
        st.markdown(f"""
        <div class="result-box correct-box">
            <div style="font-size:1.6rem">✅ CORRECT FORM</div>
            <div style="color:#86efac; margin-top:6px; font-size:0.9rem">
                Good biomechanics detected for {exercise}.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        chips = "".join(f'<span class="error-chip">{e}</span>' for e in errors) if errors else '<span class="error-chip">general form issue</span>'
        st.markdown(f"""
        <div class="result-box incorrect-box">
            <div style="font-size:1.6rem">⚠️ FORM ISSUES DETECTED</div>
            <div style="margin-top:10px">{chips}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Annotated frame ────────────────────────────────────────────────────────
    if annotated is not None:
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption="Pose keypoints (sample frame)", use_container_width=True)

    # ── Joint angle breakdown ──────────────────────────────────────────────────
    st.markdown("### Joint Angle Breakdown")
    angle_html = ""
    for key in ANGLE_KEYS:
        mean_key = f"{key}_mean"
        if mean_key in summary:
            val = summary[mean_key]
            ok = get_angle_status(key, val)
            cls_val = "angle-ok" if ok else "angle-warn"
            icon = "●" if ok else "●"
            angle_html += f"""
            <div class="angle-row">
                <span class="angle-label">{key.replace('_', ' ').title()}</span>
                <span class="angle-val {cls_val}">{icon} {val:.1f}°</span>
            </div>"""

    st.markdown(f'<div style="background:#111; border-radius:8px; padding:1rem 1.5rem">{angle_html}</div>', unsafe_allow_html=True)

    # ── Raw summary expander ───────────────────────────────────────────────────
    with st.expander("📊 Full feature summary"):
        import pandas as pd
        df_summary = pd.DataFrame([summary]).T
        df_summary.columns = ["value"]
        df_summary["value"] = df_summary["value"].round(2)
        st.dataframe(df_summary, use_container_width=True)

else:
    # Landing state
    st.markdown("""
    <div style="background:#111; border:1px dashed #333; border-radius:12px; 
                padding:3rem; text-align:center; color:#555; margin-top:2rem">
        <div style="font-size:3rem">📹</div>
        <div style="font-family:'Space Mono',monospace; margin-top:1rem">
            Select exercise type and upload a video to begin
        </div>
        <div style="font-size:0.8rem; margin-top:0.5rem">
            Supports .mp4 · .avi · .mov — keep clips under 30 seconds for best speed
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    '<div style="text-align:center; color:#444; font-size:0.75rem; font-family:Space Mono,monospace">'
    'YOLOv8 Pose · Random Forest · NEXUS AESCODE Hackathon 2026</div>',
    unsafe_allow_html=True
)