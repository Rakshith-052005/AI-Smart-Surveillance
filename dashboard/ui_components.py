"""
UI Components and Styling for AI Smart Surveillance Dashboard.
Provides security command center styling, metric widgets, and status badges.
"""

from typing import Dict, Any, Optional
import streamlit as st


# Dark Security Command Center Custom CSS
CUSTOM_CSS = """
<style>
/* Main app dark theme overrides */
.stApp {
    background-color: #0b0f19;
    color: #e2e8f0;
    font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}

/* Header Container */
.cctv-header {
    background: linear-gradient(135deg, #111827 0%, #1e293b 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 24px;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
}

.cctv-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0;
    letter-spacing: 0.5px;
}

.cctv-subtitle {
    font-size: 0.85rem;
    color: #94a3b8;
    margin-top: 4px;
    margin-bottom: 0;
}

/* Pulsing Live Badge */
.live-badge-online {
    display: inline-flex;
    align-items: center;
    background-color: rgba(16, 185, 129, 0.15);
    border: 1px solid #10b981;
    color: #10b981;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 1px;
    animation: pulse-green 2s infinite;
}

.live-badge-threat {
    display: inline-flex;
    align-items: center;
    background-color: rgba(239, 68, 68, 0.2);
    border: 1px solid #ef4444;
    color: #ef4444;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 1px;
    animation: pulse-red 1s infinite;
}

.live-badge-offline {
    display: inline-flex;
    align-items: center;
    background-color: rgba(100, 116, 139, 0.2);
    border: 1px solid #64748b;
    color: #94a3b8;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
}

@keyframes pulse-green {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
    70% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

@keyframes pulse-red {
    0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.6); }
    70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
    100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
}

/* Stat Cards */
.stat-card {
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 10px;
    padding: 14px 18px;
    text-align: left;
    transition: transform 0.2s, border-color 0.2s;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
}

.stat-card:hover {
    border-color: #3b82f6;
    transform: translateY(-2px);
}

.stat-card-threat {
    background: #1e131d;
    border: 1px solid #ef4444;
    border-radius: 10px;
    padding: 14px 18px;
    animation: pulse-border 1.5s infinite;
}

.stat-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 4px;
}

.stat-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.2;
}

.stat-unit {
    font-size: 0.85rem;
    color: #64748b;
    font-weight: 500;
    margin-left: 4px;
}

.stat-sub {
    font-size: 0.75rem;
    margin-top: 4px;
}

/* Threat Status Banner */
.threat-banner-normal {
    background: linear-gradient(90deg, #064e3b 0%, #065f46 100%);
    border-left: 6px solid #10b981;
    border-radius: 8px;
    padding: 14px 18px;
    color: #ecfdf5;
    margin-bottom: 12px;
}

.threat-banner-warning {
    background: linear-gradient(90deg, #78350f 0%, #92400e 100%);
    border-left: 6px solid #f59e0b;
    border-radius: 8px;
    padding: 14px 18px;
    color: #fffbeb;
    margin-bottom: 12px;
}

.threat-banner-danger {
    background: linear-gradient(90deg, #7f1d1d 0%, #991b1b 100%);
    border-left: 6px solid #ef4444;
    border-radius: 8px;
    padding: 14px 18px;
    color: #fef2f2;
    margin-bottom: 12px;
    animation: pulse-red 1s infinite;
}

/* Model Card */
.model-pill {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.model-name {
    font-weight: 600;
    font-size: 0.85rem;
    color: #e2e8f0;
}

.model-badge-ok {
    background: rgba(16, 185, 129, 0.2);
    color: #10b981;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.72rem;
    font-weight: 700;
}

.model-badge-err {
    background: rgba(239, 68, 68, 0.2);
    color: #ef4444;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.72rem;
    font-weight: 700;
}

/* Incident Log Card */
.incident-card {
    background: #111827;
    border-left: 4px solid #ef4444;
    border-top: 1px solid #1f2937;
    border-right: 1px solid #1f2937;
    border-bottom: 1px solid #1f2937;
    border-radius: 6px;
    padding: 12px;
    margin-bottom: 8px;
}

.incident-card-ack {
    background: #111827;
    border-left: 4px solid #10b981;
    border-top: 1px solid #1f2937;
    border-right: 1px solid #1f2937;
    border-bottom: 1px solid #1f2937;
    border-radius: 6px;
    padding: 12px;
    margin-bottom: 8px;
    opacity: 0.75;
}
</style>
"""


def apply_custom_css():
    """Injects dark security theme CSS into the Streamlit session."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_dashboard_header(is_running: bool, is_threat: bool, camera_name: str, time_str: str):
    """Renders the top command center header."""
    badge_html = ""
    if not is_running:
        badge_html = '<span class="live-badge-offline">● SYSTEM IDLE</span>'
    elif is_threat:
        badge_html = '<span class="live-badge-threat">● CRITICAL THREAT DETECTED</span>'
    else:
        badge_html = '<span class="live-badge-online">● LIVE SURVEILLANCE ACTIVE</span>'

    html = f"""
    <div class="cctv-header">
        <div>
            <h1 class="cctv-title">🛡️ AI-Based Smart Surveillance System</h1>
            <p class="cctv-subtitle">Real-Time Threat Detection & Automated Alert Security Console | Source: <b style="color:#38bdf8;">{camera_name}</b></p>
        </div>
        <div style="text-align: right;">
            <div>{badge_html}</div>
            <div style="font-size: 0.78rem; color: #64748b; margin-top: 6px; font-family: monospace;">SYS TIME: {time_str}</div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_stat_box(title: str, value: Any, unit: str = "", subtitle: str = "", is_threat: bool = False, sub_color: str = "#10b981"):
    """Renders an individual KPI stat card."""
    card_class = "stat-card-threat" if is_threat else "stat-card"
    html = f"""
    <div class="{card_class}">
        <div class="stat-label">{title}</div>
        <div>
            <span class="stat-value">{value}</span>
            <span class="stat-unit">{unit}</span>
        </div>
        <div class="stat-sub" style="color: {sub_color};">{subtitle}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_threat_banner(threat_status: str, violence_score: float, weapon_count: int, wrist_dist: float = -1.0):
    """Renders the live threat decision banner."""
    if threat_status == "CONFIRMED_WEAPON_HELD":
        msg = f"CRITICAL ALERT: WEAPON HELD IN HAND! (Count: {weapon_count})"
        if wrist_dist >= 0:
            msg += f" | Wrist Proximity: {wrist_dist:.2f}"
        html = f"""
        <div class="threat-banner-danger">
            <div style="font-weight: 700; font-size: 1.05rem;">🚨 {msg}</div>
            <div style="font-size: 0.8rem; margin-top: 2px;">Contextual Pose-Gating: Wrist keypoint adjacent to weapon bounding box. Automated incident logged.</div>
        </div>
        """
    elif threat_status == "VIOLENCE":
        html = f"""
        <div class="threat-banner-danger">
            <div style="font-weight: 700; font-size: 1.05rem;">🚨 CRITICAL ALERT: PHYSICAL VIOLENCE DETECTED!</div>
            <div style="font-size: 0.8rem; margin-top: 2px;">Edge Spatio-Temporal SSM Confidence: {violence_score*100:.1f}%. High kinetic disturbance detected.</div>
        </div>
        """
    elif threat_status == "POSSIBLE_THREAT":
        html = f"""
        <div class="threat-banner-warning">
            <div style="font-weight: 700; font-size: 1.05rem;">⚠️ CAUTION: WEAPON IN PROXIMITY</div>
            <div style="font-size: 0.8rem; margin-top: 2px;">Weapon detected in frame. Monitoring subject movement and wrist alignment...</div>
        </div>
        """
    else:
        html = """
        <div class="threat-banner-normal">
            <div style="font-weight: 700; font-size: 1.05rem;">🟢 ALL CLEAR — NORMAL SURVEILLANCE</div>
            <div style="font-size: 0.8rem; margin-top: 2px;">No active weapon or violent disturbance detected in the camera zone.</div>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)


def render_model_status_pills(model_statuses: Dict[str, Dict[str, Any]]):
    """Renders status badges for all four pipeline AI models."""
    st.markdown("<div style='font-size:0.85rem; font-weight:700; color:#94a3b8; margin-bottom:8px; text-transform:uppercase;'>AI Engine Status</div>", unsafe_allow_html=True)

    items = [
        ("yolov10", "YOLOv10-N (Weapon Detector)"),
        ("yolov8_pose", "YOLOv8-Pose (Human Pose Estimator)"),
        ("violence_ssm", "Edge Spatio-Temporal SSM (Violence)"),
        ("zero_dce", "Zero-DCE (Low-Light Enhancer)"),
    ]

    for key, display_name in items:
        info = model_statuses.get(key, {})
        status = info.get("status", "Offline")
        is_loaded = status == "Loaded"
        badge = '<span class="model-badge-ok">ACTIVE</span>' if is_loaded else f'<span class="model-badge-err">{status[:12]}</span>'

        html = f"""
        <div class="model-pill">
            <span class="model-name">{display_name}</span>
            {badge}
        </div>
        """
        st.markdown(html, unsafe_allow_html=True)

