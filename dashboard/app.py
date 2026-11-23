"""
AI-Based Smart Surveillance System
Live Multi-Modal Threat Detection & Security Dashboard.

Stage 1: Video Input (Webcam, RTSP, Video File)
Stage 2: Frame Processing (Zero-DCE Low-Light Enhancement)
Stage 3: AI Analysis (YOLOv10-N, YOLOv8-Pose, Edge Spatio-Temporal SSM)
Stage 4: Contextual Threat Analysis (Wrist-to-Weapon Validation & Decision Fusion)
Stage 5: Output (Live Annotated Stream, Automated Alerts, SQLite Evidence Vault)
"""

import os
import sys
import time
import datetime
import tempfile
import base64
from pathlib import Path
from typing import Dict, Any, Optional

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.pipeline_worker import get_surveillance_worker, SurveillancePipeline
from dashboard.ui_components import (
    apply_custom_css,
    render_dashboard_header,
    render_stat_box,
    render_threat_banner,
    render_model_status_pills,
)
from dashboard.db import (
    get_all_incidents,
    acknowledge_incident,
    get_incident_counts,
    init_db
)

# Initialize Streamlit Page Config
st.set_page_config(
    page_title="AI Smart Surveillance Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply Dark Security Theme CSS
apply_custom_css()

# Ensure Database is initialized
init_db()

# Get Worker Singleton
worker = get_surveillance_worker()


# ==========================================
# SIDEBAR CONTROLS & CAMERA SELECTION
# ==========================================
with st.sidebar:
    st.markdown("### 🎛️ Camera & Stream Controls")
    
    # Video Source Options
    sample_fight_path = str(PROJECT_ROOT / "datasets" / "surveillance_fights" / "fight" / "fi001.mp4")
    sample_normal_path = str(PROJECT_ROOT / "datasets" / "surveillance_fights" / "noFight" / "nofi001.mp4")
    sample_test_path = str(PROJECT_ROOT / "datasets" / "surveillance_166frames_test.mp4")

    source_options = [
        "Webcam (Device 0)",
        "Preloaded: Fight Video (fi001.mp4)",
        "Preloaded: Normal Video (nofi001.mp4)",
        "Preloaded: Integrated Test (166 frames)",
        "Upload Video File",
        "Custom RTSP / Local File Path"
    ]
    
    selected_source_label = st.selectbox(
        "Select Video Input Source",
        source_options,
        index=1,
        help="Choose live webcam, sample test videos, or upload a surveillance clip."
    )
    
    resolved_source: Any = None
    uploaded_file_path = None
    
    if selected_source_label == "Webcam (Device 0)":
        resolved_source = 0
        camera_display_name = "Webcam-0"
    elif selected_source_label == "Preloaded: Fight Video (fi001.mp4)":
        resolved_source = sample_fight_path
        camera_display_name = "Cam-01 [Fight Test]"
    elif selected_source_label == "Preloaded: Normal Video (nofi001.mp4)":
        resolved_source = sample_normal_path
        camera_display_name = "Cam-02 [Normal Test]"
    elif selected_source_label == "Preloaded: Integrated Test (166 frames)":
        resolved_source = sample_test_path
        camera_display_name = "Cam-03 [Test Clip]"
    elif selected_source_label == "Upload Video File":
        uploaded_video = st.file_uploader("Upload MP4 / AVI / MOV", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            tfile.close()
            resolved_source = tfile.name
            camera_display_name = f"Uploaded: {uploaded_video.name}"
        else:
            resolved_source = sample_fight_path
            camera_display_name = "Awaiting Upload (Default: fi001)"
    else:
        custom_input = st.text_input("Enter RTSP Stream URL or Absolute Path", value=sample_fight_path)
        resolved_source = custom_input
        camera_display_name = "Custom Source"

    st.markdown("---")
    
    # Stream Action Buttons
    col_start, col_pause, col_stop = st.columns(3)
    
    with col_start:
        if st.button("▶ START", use_container_width=True, type="primary"):
            if resolved_source is not None:
                worker.start(resolved_source, camera_name=camera_display_name)
                st.session_state["streaming"] = True
                st.rerun()

    with col_pause:
        btn_pause_label = "▶ RESUME" if worker.is_paused else "⏸ PAUSE"
        if st.button(btn_pause_label, use_container_width=True):
            if worker.is_paused:
                worker.resume()
            else:
                worker.pause()
            st.rerun()

    with col_stop:
        if st.button("⏹ STOP", use_container_width=True):
            worker.stop()
            st.session_state["streaming"] = False
            st.rerun()

    # Show any worker initialization or runtime errors in sidebar
    if worker.error_message:
        st.error(f"⚠️ {worker.error_message}")

    st.markdown("---")
    
    # AI Sensitivity Sliders
    st.markdown("### 🎚️ AI Threshold Calibration")
    
    pipe = worker.get_pipeline()
    
    w_conf = st.slider(
        "Weapon Confidence Threshold",
        min_value=0.10, max_value=0.90, value=float(pipe.conf_thresh), step=0.05,
        help="Minimum confidence for YOLOv10-N gun detection."
    )
    
    p_conf = st.slider(
        "Pose Keypoint Confidence",
        min_value=0.10, max_value=0.90, value=float(pipe.pose_conf), step=0.05,
        help="Minimum confidence for YOLOv8 wrist keypoints."
    )
    
    w_dist = st.slider(
        "Wrist Proximity Distance Ratio",
        min_value=0.10, max_value=0.70, value=float(pipe.wrist_dist_thresh), step=0.05,
        help="Normalized distance between wrist and gun center to confirm possession."
    )
    
    v_conf = st.slider(
        "Violence Trigger Threshold",
        min_value=0.30, max_value=0.90, value=float(pipe.violence_thresh), step=0.05,
        help="Edge Spatio-Temporal SSM probability required to trigger violence alert."
    )
    
    z_thresh = st.slider(
        "Zero-DCE Low-Light Threshold",
        min_value=10.0, max_value=120.0, value=float(pipe.low_light_thresh), step=5.0,
        help="Mean frame luminance below which Zero-DCE enhancement is applied."
    )
    
    # Update pipeline thresholds dynamically
    pipe.update_thresholds(
        conf_thresh=w_conf,
        pose_conf=p_conf,
        wrist_dist_thresh=w_dist,
        violence_thresh=v_conf,
        low_light_thresh=z_thresh
    )

    st.markdown("---")
    
    # Hardware Telemetry in Sidebar
    st.markdown("### 💻 Hardware Telemetry")
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU (Fallback)"
    st.markdown(f"**Compute Device:** `{device_name}`")
    if cuda_avail:
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        st.markdown(f"**Allocated VRAM:** `{vram_mb:.1f} MB` / `{total_vram_gb:.1f} GB`")
    st.markdown(f"**PyTorch Version:** `{torch.__version__}`")


# ==========================================
# MAIN DASHBOARD NAVIGATION
# ==========================================
cur_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
with worker.lock:
    telemetry = dict(worker.latest_telemetry)
    latest_frame = worker.latest_frame

is_active = worker.is_running
is_critical = telemetry.get("threat_status") in ("CONFIRMED_WEAPON_HELD", "VIOLENCE")
cam_label = worker.camera_name if is_active else "IDLE"

# Header Banner
render_dashboard_header(
    is_running=is_active,
    is_threat=is_critical,
    camera_name=cam_label,
    time_str=cur_time
)

# Tabs
tab_live, tab_history, tab_config = st.tabs([
    "🎥 Live Surveillance Feed",
    "📋 Incident Log & Evidence Vault",
    "⚙️ System Calibration & Architecture"
])


# ==============================================================================
# TAB 1: LIVE SURVEILLANCE FEED (STREAMLIT FRAGMENT AUTO-REFRESH)
# ==============================================================================
with tab_live:
    @st.fragment(run_every=0.1 if (worker.is_running or st.session_state.get("streaming", False)) else None)
    def render_live_surveillance():
        with worker.lock:
            telem = dict(worker.latest_telemetry)
            frame_rgb = worker.latest_frame
            frame_b64 = worker.latest_b64
            err_msg = worker.error_message

        # Worker Error Notification if any
        if err_msg:
            st.error(f"⚠️ Video Pipeline Alert: {err_msg}")

        # 6 KPI Telemetry Cards (Updating Live)
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        inc_counts = get_incident_counts()

        with c1:
            render_stat_box("Persons", telem.get("people_count", 0), "", "Active Tracking", False)
        with c2:
            w_cnt = telem.get("weapon_count", 0)
            render_stat_box("Weapons", w_cnt, "", "Detected in Zone", w_cnt > 0, sub_color="#ef4444" if w_cnt > 0 else "#10b981")
        with c3:
            v_score = telem.get("violence_score", 0.0)
            v_pct = int(v_score * 100)
            v_stat = telem.get("violence_status", "NORMAL")
            render_stat_box("Violence Score", f"{v_pct}%", "", v_stat, v_score >= pipe.violence_thresh, sub_color="#ef4444" if v_score >= pipe.violence_thresh else "#10b981")
        with c4:
            act_alerts = inc_counts.get("active_alerts", 0)
            render_stat_box("Active Alerts", act_alerts, "", "Pending Review", act_alerts > 0, sub_color="#f59e0b" if act_alerts > 0 else "#10b981")
        with c5:
            live_fps = telem.get("fps", 0.0)
            lat = telem.get("latency_ms", 0.0)
            render_stat_box("Pipeline FPS", live_fps, "fps", f"{lat:.1f} ms latency" if lat > 0 else "Ready", False)
        with c6:
            vram = telem.get("gpu_vram_mb", 0.0)
            enh_tag = "Zero-DCE Active" if telem.get("zero_dce_active", False) else "Zero-DCE Standby"
            render_stat_box("GPU VRAM", f"{vram:.1f}", "MB", enh_tag, False)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        col_video, col_panels = st.columns([8, 4])

        with col_video:
            if worker.is_running and (frame_b64 is not None or frame_rgb is not None):
                # 100% reliable zero-404 browser display via base64 data URI
                if frame_b64:
                    st.markdown(
                        f'<div style="background:#0e1117; border:1px solid #334155; border-radius:8px; overflow:hidden;">'
                        f'<img src="{frame_b64}" style="width:100%; display:block;" alt="Live Surveillance Stream" />'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.image(frame_rgb, channels="RGB")

                st.caption(
                    f"Status: ONLINE | Frames Processed: {telem.get('processed_frames', 0)} | "
                    f"FPS: {telem.get('fps', 0.0):.1f} | Latency: {telem.get('latency_ms', 0.0):.1f} ms | "
                    f"Zero-DCE: {'Active (Enhanced)' if telem.get('zero_dce_active') else 'Bypassed'}"
                )
            elif worker.is_running and frame_b64 is None:
                # Starting up / warming up models
                st.info("⏳ Initializing surveillance capture and warming up AI models on GPU...")
            else:
                # Standby Screen
                standby_img = np.zeros((480, 854, 3), dtype=np.uint8)
                standby_img[:] = (15, 20, 30)
                for y in range(0, 480, 40):
                    cv2.line(standby_img, (0, y), (854, y), (25, 33, 48), 1)
                for x in range(0, 854, 40):
                    cv2.line(standby_img, (x, 0), (x, 480), (25, 33, 48), 1)
                cv2.putText(standby_img, "AI SMART SURVEILLANCE - CAMERA STANDBY", (140, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 150, 200), 2)
                cv2.putText(standby_img, "Select Video Source in Sidebar & Click [START]", (190, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (70, 100, 140), 1)
                
                _, s_buf = cv2.imencode('.jpg', standby_img)
                s_b64 = f"data:image/jpeg;base64,{base64.b64encode(s_buf).decode('ascii')}"
                st.markdown(
                    f'<div style="background:#0e1117; border:1px solid #334155; border-radius:8px; overflow:hidden;">'
                    f'<img src="{s_b64}" style="width:100%; display:block;" alt="Camera Standby" />'
                    f'</div>',
                    unsafe_allow_html=True
                )
                st.caption(f"Status: {telem.get('status', 'STANDBY / OFFLINE')}")

        with col_panels:
            # Threat Banner
            render_threat_banner(
                threat_status=telem.get("threat_status", "NORMAL"),
                violence_score=telem.get("violence_score", 0.0),
                weapon_count=telem.get("weapon_count", 0)
            )

            # Model Status Badges
            render_model_status_pills(pipe.model_status)

            # Live Incident Feed (Latest 3)
            st.markdown("<div style='font-size:0.85rem; font-weight:700; color:#94a3b8; margin-top:12px; margin-bottom:8px; text-transform:uppercase;'>Recent Incident Feed</div>", unsafe_allow_html=True)
            recent_incidents = get_all_incidents(limit=3)
            if not recent_incidents:
                st.info("No threat incidents recorded yet. System zone is clear.")
            else:
                for inc in recent_incidents:
                    is_ack = inc.get("acknowledged", False)
                    card_border = "#10b981" if is_ack else "#ef4444"
                    badge_ack = '<span style="color:#10b981; font-size:0.75rem; font-weight:700;">[ACKNOWLEDGED]</span>' if is_ack else '<span style="color:#ef4444; font-size:0.75rem; font-weight:700;">[ACTIVE THREAT]</span>'
                    
                    st.markdown(f"""
                    <div style="background:#111827; border-left:4px solid {card_border}; border-radius:6px; padding:10px; margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-weight:700; font-size:0.85rem; color:#f8fafc;">{inc['threat_type']}</span>
                            {badge_ack}
                        </div>
                        <div style="font-size:0.75rem; color:#94a3b8; margin-top:2px;">
                            Time: {inc['timestamp']} | Conf: {inc['confidence']*100:.1f}% | Cam: {inc['camera_source']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if not is_ack:
                        if st.button(f"✓ Acknowledge {inc['incident_id'][-8:]}", key=f"ack_feed_{inc['incident_id']}"):
                            acknowledge_incident(inc["incident_id"])
                            st.rerun()

    render_live_surveillance()


# ==============================================================================
# TAB 2: INCIDENT LOG & EVIDENCE VAULT
# ==============================================================================
with tab_history:
    st.markdown("### 📋 Automated Incident Archive & Forensic Evidence")
    st.markdown("Search, review, acknowledge, and export verified security events captured by the AI surveillance pipeline.")
    
    # Filter Bar
    f_col1, f_col2, f_col3, f_col4 = st.columns([3, 2, 2, 2])
    
    with f_col1:
        search_query = st.text_input("🔍 Search Incident ID / Details", placeholder="e.g. INC-, WEAPON, Cam-01")
    with f_col2:
        threat_type_filter = st.selectbox(
            "Threat Type Filter",
            ["ALL", "CONFIRMED_WEAPON_HELD", "VIOLENCE_DETECTED", "WEAPON_UNATTENDED", "POSSIBLE_THREAT"]
        )
    with f_col3:
        status_filter = st.selectbox("Status Filter", ["ALL", "Unacknowledged Only", "Acknowledged Only"])
    with f_col4:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        # Incident CSV Export Button
        all_for_csv = get_all_incidents(limit=1000)
        if all_for_csv:
            df_csv = pd.DataFrame(all_for_csv)
            csv_data = df_csv.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export CSV Log",
                data=csv_data,
                file_name=f"surveillance_incidents_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

    st.markdown("---")
    
    # Query Incidents
    incidents = get_all_incidents(
        search_query=search_query,
        threat_filter=threat_type_filter,
        limit=100
    )
    
    # Apply status filter in memory
    if status_filter == "Unacknowledged Only":
        incidents = [i for i in incidents if not i["acknowledged"]]
    elif status_filter == "Acknowledged Only":
        incidents = [i for i in incidents if i["acknowledged"]]

    if not incidents:
        st.info("No incident records match the current filter criteria.")
    else:
        st.caption(f"Showing {len(incidents)} recorded incident(s):")
        
        for inc in incidents:
            with st.container():
                cols = st.columns([2, 2, 3, 2, 2])
                
                with cols[0]:
                    st.markdown(f"**ID:** `{inc['incident_id']}`")
                    st.markdown(f"**Time:** {inc['timestamp']}")
                
                with cols[1]:
                    threat_color = "#ef4444" if "WEAPON" in inc['threat_type'] or "VIOLENCE" in inc['threat_type'] else "#f59e0b"
                    st.markdown(f"<span style='color:{threat_color}; font-weight:700;'>{inc['threat_type']}</span>", unsafe_allow_html=True)
                    st.markdown(f"**Confidence:** `{inc['confidence']*100:.1f}%`")
                
                with cols[2]:
                    det = inc.get("details", {})
                    det_items = [f"{k}: {v}" for k, v in det.items() if k != "snapshot_path"]
                    det_str = ", ".join(det_items) if det_items else "Standard trigger event"
                    st.markdown(f"**Camera:** {inc['camera_source']}")
                    st.markdown(f"**Details:** <span style='font-size:0.8rem; color:#94a3b8;'>{det_str}</span>", unsafe_allow_html=True)
                
                with cols[3]:
                    # Snapshot preview
                    snap_path = inc.get("snapshot_path", "")
                    if snap_path and os.path.exists(snap_path):
                        st.image(snap_path, caption="Incident Snapshot", width=140)
                    else:
                        st.caption("No snapshot on disk")

                with cols[4]:
                    is_ack = inc.get("acknowledged", False)
                    if is_ack:
                        st.success(f"✓ Resolved\n\n{inc.get('acknowledged_at', '')}")
                    else:
                        if st.button("Acknowledge", key=f"btn_ack_{inc['incident_id']}", use_container_width=True):
                            acknowledge_incident(inc["incident_id"])
                            st.rerun()

                st.markdown("<hr style='margin: 8px 0; border-color: #1f2937;'>", unsafe_allow_html=True)


# ==============================================================================
# TAB 3: SYSTEM ARCHITECTURE & CALIBRATION
# ==============================================================================
with tab_config:
    st.markdown("### ⚙️ System Architecture & Model Calibration")
    st.markdown("Complete breakdown of the 5-Stage Multi-Modal AI Surveillance Pipeline running in this application.")

    # 5-Stage Architecture Overview
    st.markdown("""
    <div style="background:#111827; border:1px solid #1f2937; border-radius:10px; padding:18px; margin-bottom:20px;">
        <h4 style="color:#38bdf8; margin-top:0;">Five-Stage Modular Pipeline Architecture</h4>
        <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap:12px; font-size:0.82rem; margin-top:12px;">
            <div style="background:#1e293b; padding:12px; border-radius:8px; border-top:3px solid #38bdf8;">
                <b style="color:#38bdf8;">1. VIDEO INPUT</b><br>
                • CCTV Cameras (RTSP)<br>
                • Live Webcams (USB/V4L2)<br>
                • Pre-recorded Surveillance Video
            </div>
            <div style="background:#1e293b; padding:12px; border-radius:8px; border-top:3px solid #10b981;">
                <b style="color:#10b981;">2. FRAME PROCESSING</b><br>
                • Frame Extraction & Resize<br>
                • Luminance Analysis<br>
                • <b>Zero-DCE</b> Adaptive Enhancement
            </div>
            <div style="background:#1e293b; padding:12px; border-radius:8px; border-top:3px solid #f59e0b;">
                <b style="color:#f59e0b;">3. AI ANALYSIS</b><br>
                • <b>YOLOv10-N</b> (Weapons & Persons)<br>
                • <b>YOLOv8-Pose</b> (17 Keypoints)<br>
                • <b>Edge SSM</b> (Violence Dynamics)
            </div>
            <div style="background:#1e293b; padding:12px; border-radius:8px; border-top:3px solid #a855f7;">
                <b style="color:#a855f7;">4. THREAT ANALYSIS</b><br>
                • Wrist-to-Gun Proximity Gate<br>
                • Temporal Confirmation (5 Frames)<br>
                • Decision Fusion Matrix
            </div>
            <div style="background:#1e293b; padding:12px; border-radius:8px; border-top:3px solid #ef4444;">
                <b style="color:#ef4444;">5. OUTPUT & AUDIT</b><br>
                • Live Annotated Stream<br>
                • Automated Snapshot Logging<br>
                • SQLite ACID Incident Vault
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Verified Model Metrics & Weights Info
    st.markdown("#### 🔍 Model Checkpoints & Validated Benchmarks")
    
    col_m1, col_m2 = st.columns(2)
    
    with col_m1:
        st.markdown("""
        **1. Weapon Detector: YOLOv10-N**
        - **Checkpoint:** `training/yolov10n_youtube_gdd_100/weights/best.pt`
        - **Input Resolution:** $640 \\times 640$
        - **Precision:** `90.64%`
        - **Recall:** `78.17%`
        - **mAP@50:** `83.92%`
        - **mAP@50-95:** `69.83%`
        
        **2. Human Pose Estimator: YOLOv8-Pose**
        - **Checkpoint:** `yolov8n-pose.pt`
        - **Keypoints:** 17 COCO Keypoints
        - **Wrist Tracking:** Keypoints 9 (Left Wrist) and 10 (Right Wrist)
        - **Contextual Gate:** Normalized euclidean distance to gun bounding box center
        """)

    with col_m2:
        st.markdown("""
        **3. Violence Detector: Edge Spatio-Temporal SSM**
        - **Checkpoint:** `models/violence/spatiotemporal_ssm_best.pt`
        - **Architecture:** Multi-Modal Selective State Space Model (S6 Core)
        - **Accuracy:** `69.57%`
        - **Precision:** `65.52%`
        - **Recall:** `82.61%`
        - **F1-Score:** `73.08%`
        
        **4. Low-Light Enhancer: Zero-DCE**
        - **Checkpoint:** `models/zero_dce/zero_dce.pth`
        - **Architecture:** Zero-Reference Deep Curve Estimation (8 quadratic curves)
        - **Trigger:** Automatic when frame mean luminance drops below threshold
        """)

    st.markdown("---")
    
    # FuseMamba-VD Research Preservation Note
    st.markdown("""
    > [!NOTE]
    > **FuseMamba-VD Research Architecture Preservation:**
    > The official research architecture from Damith et al. (*IEEE AVSS 2026: FuseMamba-VD*) features a 147M parameter dual-branch VideoMamba with Gated Class Token Fusion. 
    > It is fully isolated under `third_party/FuseMamba-VD/`. During our Phase 1 hardware benchmarking on the NVIDIA GeForce GTX 1650 4GB, the full research model consumed 3.93 GB VRAM (95.8% capacity) and yielded ~0.15 FPS latency. 
    > Therefore, the lightweight **Edge Spatio-Temporal SSM** is deployed for real-time live surveillance (61.5 MB VRAM, 25+ FPS), ensuring responsive, crash-free operation while preserving the complete research model for offline scientific evaluation.
    """)

