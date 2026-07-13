import os
import sys
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("data", exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.pipeline_manager import PipelineManager
from src.logger import get_logger
from src.report_generator import ReportGenerator

logger = get_logger("streamlit_app")

st.set_page_config(
    page_title="Titanic ML",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><circle cx='12' cy='12' r='10' fill='%236366F1'/></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "current_page" not in st.session_state:
    st.session_state.current_page = "home"
if "recent_preds" not in st.session_state:
    st.session_state.recent_preds = []

NAV_PAGES = [
    ("home",        "Overview",        "HOME"),
    ("analytics",   "Analytics",       "ANALYTICS"),
    ("predict",     "Predict",         "PREDICTION"),
    ("batch",       "Batch Upload",    "BATCH"),
    ("leaderboard", "Leaderboard",     "MODELS"),
    ("tuning",      "Tuning",          "TUNING"),
    ("evaluation",  "Evaluation",      "METRICS"),
    ("features",    "Features",        "FEATURES"),
    ("statistics",  "Statistics",      "STATS"),
    ("reports",     "Reports",         "REPORTS"),
]

PAGE_META = {
    "home":        ("Overview",              "Project summary, model status, and quick actions"),
    "analytics":   ("Analytics",             "Explore dataset distributions and correlations"),
    "predict":     ("Single Prediction",     "Predict survival for an individual passenger"),
    "batch":       ("Batch Prediction",      "Upload a CSV file and predict at scale"),
    "leaderboard": ("Model Leaderboard",     "Compare all trained algorithms side by side"),
    "tuning":      ("Hyperparameter Tuning", "GridSearchCV optimization for top models"),
    "evaluation":  ("Model Evaluation",      "Confusion matrix, ROC curve, and classification report"),
    "features":    ("Feature Importance",    "Understand which features drive predictions"),
    "statistics":  ("Project Statistics",    "Dataset dimensions, pipeline info, and metadata"),
    "reports":     ("Export Reports",        "Generate and download PDF reports and SHAP plots"),
}

ICONS = {
    "home": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
    "analytics": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/></svg>',
    "predict": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/></svg>',
    "batch": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>',
    "leaderboard": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/></svg>',
    "tuning": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="1" x2="7" y1="14" y2="14"/><line x1="9" x2="15" y1="8" y2="8"/><line x1="17" x2="23" y1="16" y2="16"/></svg>',
    "evaluation": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "features": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "statistics": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>',
    "reports": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/></svg>',
    "logo": '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#6366F1" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17h18M3 17l3-10h12l3 10M9 17V9m6 8V9"/><circle cx="12" cy="6" r="1.5" fill="#6366F1" stroke="none"/></svg>',
    "check": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "x": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" x2="6" y1="6" y2="18"/><line x1="6" x2="18" y1="6" y2="18"/></svg>',
    "check_lg": '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "x_lg": '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" x2="6" y1="6" y2="18"/><line x1="6" x2="18" y1="6" y2="18"/></svg>',
    "cpu": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2M9 2v2M2 15h2M2 9h2M15 22v-2M9 22v-2M22 15h-2M22 9h-2"/></svg>',
    "database": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>',
    "zap": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "file": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/></svg>',
    "clock": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "arrow_right": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>',
    "users": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "layers": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "accuracy": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "model": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83"/></svg>',
    "user": '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="5"/><path d="M20 21a8 8 0 1 0-16 0"/></svg>',
    "ticket": '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z"/></svg>',
    "plane": '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M17.8 19.2 16 11l3.5-3.5C21 6 21 4 19 4c-1 0-2 .5-2.5 1L13 9 4.8 6.2c-.5-.2-1 .1-1.2.6L3 8c-.1.5.1 1 .6 1.3l5.6 3.1L7 15H4l-1 2 3.5 1L8 22l2-1v-3l3.1-1.7 3.1 5.6c.3.5.8.7 1.3.6l1.2-.6c.5-.1.8-.7.6-1.2Z"/></svg>',
}


def _c():
    dm = st.session_state.dark_mode
    return {
        "bg":       "#09090B" if dm else "#FAFAFA",
        "surface":  "#111113" if dm else "#FFFFFF",
        "card":     "#18181B" if dm else "#FFFFFF",
        "card2":    "#1C1C1F" if dm else "#F4F4F5",
        "card3":    "#222226" if dm else "#EBEBED",
        "border":   "#27272A" if dm else "#E4E4E7",
        "border2":  "#3F3F46" if dm else "#D4D4D8",
        "text":     "#FAFAFA" if dm else "#09090B",
        "text2":    "#A1A1AA" if dm else "#52525B",
        "text3":    "#71717A" if dm else "#71717A",
        "accent":   "#6366F1",
        "accent_s": "rgba(99,102,241,0.10)" if dm else "rgba(99,102,241,0.08)",
        "accent_b": "rgba(99,102,241,0.22)" if dm else "rgba(99,102,241,0.18)",
        "green":    "#22C55E",
        "green_s":  "rgba(34,197,94,0.12)",
        "green_b":  "rgba(34,197,94,0.25)",
        "red":      "#EF4444",
        "red_s":    "rgba(239,68,68,0.10)",
        "red_b":    "rgba(239,68,68,0.22)",
        "amber":    "#F59E0B",
        "shadow":   "0 1px 3px rgba(0,0,0,0.35),0 1px 2px rgba(0,0,0,0.2)" if dm else "0 1px 3px rgba(0,0,0,0.07),0 1px 2px rgba(0,0,0,0.05)",
        "shadow_md":"0 4px 16px rgba(0,0,0,0.45)" if dm else "0 4px 16px rgba(0,0,0,0.09)",
    }


def inject_css():
    c = _c()
    dm = st.session_state.dark_mode
    topbar_bg = "rgba(9,9,11,0.88)" if dm else "rgba(250,250,250,0.88)"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    *, *::before, *::after {{ box-sizing: border-box; }}

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: {c['bg']} !important;
        color: {c['text']};
        -webkit-font-smoothing: antialiased;
    }}

    #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{
        display: none !important;
    }}

    header[data-testid="stHeader"] {{
        background: transparent !important;
        box-shadow: none !important;
        pointer-events: none !important;
        height: 48px !important;
    }}

    header[data-testid="stHeader"] button {{
        pointer-events: auto !important;
        color: {c['text']} !important;
    }}

    /* ─── Sidebar ─────────────────────────────────────────── */
    section[data-testid="stSidebar"] {{
        background: {c['surface']} !important;
        border-right: 1px solid {c['border']} !important;
        width: 220px !important;
        min-width: 220px !important;
    }}
    section[data-testid="stSidebar"] > div:first-child {{
        padding: 0 !important;
    }}
    [data-testid="stSidebarContent"] {{
        background: {c['surface']} !important;
        padding: 0 !important;
    }}

    /* Sidebar nav: ALL buttons reset first */
    [data-testid="stSidebarContent"] [data-testid="stButton"] {{
        margin: 0 !important;
        padding: 0 !important;
        width: 100% !important;
    }}
    [data-testid="stSidebarContent"] button {{
        width: 100% !important;
        border-radius: 8px !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        font-family: 'Inter', sans-serif !important;
        padding: 9px 14px !important;
        margin: 0 !important;
        text-align: left !important;
        transition: all 0.15s ease !important;
        border: none !important;
        cursor: pointer !important;
        letter-spacing: -0.01em !important;
    }}

    /* Active nav item */
    [data-testid="stSidebarContent"] button[kind="primary"],
    [data-testid="stSidebarContent"] button[data-testid="stBaseButton-primary"] {{
        background: {c['accent_s']} !important;
        color: {c['accent']} !important;
        font-weight: 600 !important;
        box-shadow: inset 2px 0 0 {c['accent']} !important;
        border-radius: 0 8px 8px 0 !important;
    }}
    [data-testid="stSidebarContent"] button[kind="primary"]:hover,
    [data-testid="stSidebarContent"] button[data-testid="stBaseButton-primary"]:hover {{
        background: {c['accent_b']} !important;
        transform: none !important;
    }}

    /* Inactive nav item */
    [data-testid="stSidebarContent"] button[kind="secondary"],
    [data-testid="stSidebarContent"] button[data-testid="stBaseButton-secondary"] {{
        background: transparent !important;
        color: {c['text2']} !important;
        box-shadow: none !important;
    }}
    [data-testid="stSidebarContent"] button[kind="secondary"]:hover,
    [data-testid="stSidebarContent"] button[data-testid="stBaseButton-secondary"]:hover {{
        background: {c['card2']} !important;
        color: {c['text']} !important;
        transform: none !important;
        box-shadow: none !important;
    }}

    /* ─── Topbar ──────────────────────────────────────────── */
    .topbar {{
        position: fixed;
        top: 0; left: 221px; right: 0; height: 49px;
        z-index: 999;
        background: {topbar_bg};
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-bottom: 1px solid {c['border']};
        display: flex;
        align-items: center;
        padding: 0 2rem;
        gap: 0;
        transition: left 0.15s ease-in-out !important;
    }}

    /* Shift topbar when sidebar is collapsed */
    section[data-collapsed="true"] ~ div .topbar {{
        left: 48px !important;
    }}
    section[data-collapsed="true"] ~ .main .topbar {{
        left: 48px !important;
    }}
    section[data-collapsed="true"] ~ div[data-testid="stAppViewBlockContainer"] .topbar {{
        left: 48px !important;
    }}
    .topbar-brand {{
        font-size: 13.5px; font-weight: 700;
        color: {c['text']}; letter-spacing: -0.02em;
    }}
    .topbar-sep {{
        font-size: 13px; color: {c['border2']}; margin: 0 8px;
    }}
    .topbar-page {{
        font-size: 13px; color: {c['text2']}; font-weight: 400;
    }}
    .topbar-spacer {{ flex: 1; }}
    .topbar-status {{
        display: flex; align-items: center; gap: 6px;
        font-size: 12px; color: {c['text2']}; font-weight: 500;
        background: {c['card2']}; border: 1px solid {c['border']};
        padding: 5px 11px; border-radius: 6px;
    }}
    .status-dot {{
        width: 7px; height: 7px; border-radius: 50%;
        display: inline-block;
    }}
    .topbar-model-tag {{
        font-size: 12px; color: {c['text3']};
        padding: 5px 11px; margin-left: 8px;
        border-left: 1px solid {c['border']};
    }}

    /* ─── Main content area ───────────────────────────────── */
    .main .block-container {{
        padding: 68px 2.25rem 3rem 2.25rem !important;
        max-width: 1400px !important;
    }}

    /* ─── Global buttons (outside sidebar) ───────────────── */
    button[kind="primary"]:not([data-testid="stSidebarContent"] button) {{
        background: {c['accent']} !important;
        color: #fff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s !important;
        box-shadow: 0 1px 4px rgba(99,102,241,0.35) !important;
    }}
    .stButton > button {{
        background: {c['accent']} !important;
        color: #fff !important;
        border: none !important;
        border-radius: 8px !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s !important;
        box-shadow: 0 1px 4px rgba(99,102,241,0.3) !important;
        letter-spacing: -0.01em !important;
    }}
    .stButton > button:hover {{
        background: #4F46E5 !important;
        box-shadow: 0 4px 18px rgba(99,102,241,0.45) !important;
        transform: translateY(-1px) !important;
    }}

    .stDownloadButton > button {{
        background: {c['card2']} !important;
        color: {c['text']} !important;
        border: 1px solid {c['border']} !important;
        border-radius: 8px !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        box-shadow: none !important;
    }}
    .stDownloadButton > button:hover {{
        border-color: {c['accent']} !important;
        color: {c['accent']} !important;
        background: {c['accent_s']} !important;
        transform: none !important;
        box-shadow: none !important;
    }}

    /* ─── Forms ───────────────────────────────────────────── */
    .stSelectbox label, .stNumberInput label, .stSlider label,
    .stTextInput label, .stFileUploader label {{
        font-size: 12px !important;
        font-weight: 500 !important;
        color: {c['text2']} !important;
        letter-spacing: 0.01em !important;
        text-transform: uppercase !important;
    }}
    .stSelectbox > div > div,
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {{
        background: {c['card2']} !important;
        border: 1px solid {c['border']} !important;
        border-radius: 8px !important;
        color: {c['text']} !important;
        font-size: 13.5px !important;
        font-family: 'Inter', sans-serif !important;
    }}
    .stSelectbox > div > div:focus-within,
    .stTextInput > div > div:focus-within,
    .stNumberInput > div > div:focus-within {{
        border-color: {c['accent']} !important;
        box-shadow: 0 0 0 3px {c['accent_s']} !important;
    }}

    /* ─── Tabs ────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {{
        background: {c['card2']} !important;
        border-radius: 10px !important;
        gap: 3px !important;
        padding: 4px !important;
        border: 1px solid {c['border']} !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 7px !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        color: {c['text2']} !important;
        background: transparent !important;
        padding: 6px 16px !important;
    }}
    .stTabs [aria-selected="true"] {{
        background: {c['accent']} !important;
        color: #fff !important;
    }}
    .stTabs [data-baseweb="tab-panel"] {{
        padding: 1.25rem 0 0 !important;
    }}

    /* ─── Toggle ──────────────────────────────────────────── */
    .stToggle label {{ font-size: 12.5px !important; color: {c['text2']} !important; }}
    .stToggle label p, .stToggle p, [data-testid="stSidebarContent"] .stToggle label p {{
        color: {c['text']} !important;
        font-weight: 500 !important;
    }}
    /* Style switch control track */
    .stToggle div[role="switch"], .stToggle button[role="switch"] {{
        background-color: {c['border2']} !important;
        border: 1px solid {c['border']} !important;
    }}
    /* When toggle is checked (active) */
    .stToggle div[role="switch"][aria-checked="true"], 
    .stToggle button[role="switch"][aria-checked="true"] {{
        background-color: {c['accent']} !important;
        border-color: {c['accent']} !important;
    }}
    /* Style switch handle */
    .stToggle div[role="switch"] > div, .stToggle button[role="switch"] > div {{
        background-color: {c['bg']} !important;
    }}

    /* ─── Dataframe ───────────────────────────────────────── */
    .stDataFrame {{
        border: 1px solid {c['border']} !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}

    /* ─── Expander ────────────────────────────────────────── */
    div[data-testid="stExpander"] {{
        background: {c['card']} !important;
        border: 1px solid {c['border']} !important;
        border-radius: 10px !important;
    }}
    div[data-testid="stExpander"] summary {{
        font-size: 13px !important;
        font-weight: 500 !important;
        color: {c['text']} !important;
    }}

    /* ─── Code ────────────────────────────────────────────── */
    .stCodeBlock {{ background: {c['card2']} !important; border: 1px solid {c['border']} !important; border-radius: 8px !important; }}

    /* ─── Alerts ──────────────────────────────────────────── */
    .stAlert {{ border-radius: 10px !important; font-size: 13px !important; }}

    hr {{ border: none !important; border-top: 1px solid {c['border']} !important; margin: 1.5rem 0 !important; }}

    /* ─── Reusable components ─────────────────────────────── */
    .page-header {{
        display: flex; align-items: flex-start; gap: 14px;
        padding: 1.25rem 0 1.5rem;
        animation: fadeIn 0.2s ease;
    }}
    .ph-icon {{
        width: 40px; height: 40px; border-radius: 10px;
        background: {c['accent_s']}; border: 1px solid {c['accent_b']};
        display: flex; align-items: center; justify-content: center;
        color: {c['accent']}; flex-shrink: 0;
    }}
    .ph-text {{ flex: 1; }}
    .ph-crumb {{
        font-size: 11px; color: {c['text3']};
        display: flex; align-items: center; gap: 5px;
        margin-bottom: 4px;
    }}
    .ph-crumb-sep {{ color: {c['border2']}; }}
    .ph-title {{
        font-size: 20px; font-weight: 700; color: {c['text']};
        letter-spacing: -0.025em; line-height: 1.2; margin-bottom: 3px;
    }}
    .ph-sub {{ font-size: 13px; color: {c['text2']}; }}

    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 10px; margin-bottom: 1.5rem;
    }}
    .kpi-card {{
        background: {c['card']}; border: 1px solid {c['border']};
        border-radius: 12px; padding: 1rem 1.1rem;
        box-shadow: {c['shadow']}; transition: transform 0.18s, box-shadow 0.18s;
        position: relative; overflow: hidden;
        animation: fadeIn 0.2s ease;
    }}
    .kpi-card::after {{
        content: ''; position: absolute; inset: 0 0 auto 0;
        height: 2px;
        background: linear-gradient(90deg, {c['accent']} 0%, transparent 70%);
    }}
    .kpi-card:hover {{ transform: translateY(-2px); box-shadow: {c['shadow_md']}; }}
    .kpi-icon {{
        width: 30px; height: 30px; border-radius: 7px;
        background: {c['accent_s']}; display: flex; align-items: center;
        justify-content: center; color: {c['accent']}; margin-bottom: 10px;
    }}
    .kpi-val {{
        font-size: 1.55rem; font-weight: 700; color: {c['text']};
        letter-spacing: -0.03em; line-height: 1.1; margin-bottom: 3px;
    }}
    .kpi-lbl {{
        font-size: 11px; font-weight: 500; color: {c['text3']};
        text-transform: uppercase; letter-spacing: 0.07em;
    }}

    .chart-wrap {{
        background: {c['card']}; border: 1px solid {c['border']};
        border-radius: 12px; padding: 1.1rem 1.2rem 0.4rem;
        box-shadow: {c['shadow']}; margin-bottom: 0.75rem;
        animation: fadeIn 0.25s ease;
    }}
    .cw-title {{
        font-size: 13px; font-weight: 600; color: {c['text']};
        letter-spacing: -0.01em;
    }}
    .cw-sub {{
        font-size: 11.5px; color: {c['text3']}; margin-bottom: 0.6rem;
    }}

    .section-head {{
        display: flex; align-items: center; gap: 10px;
        margin: 1.6rem 0 0.9rem;
    }}
    .sh-title {{
        font-size: 14px; font-weight: 600; color: {c['text']};
        letter-spacing: -0.015em; white-space: nowrap;
    }}
    .sh-line {{ flex: 1; height: 1px; background: {c['border']}; }}

    /* ─── Home page specific ──────────────────────────────── */
    .hero {{
        background: linear-gradient(135deg, {c['card2']} 0%, {c['card']} 100%);
        border: 1px solid {c['border']}; border-radius: 16px;
        padding: 2rem 2.25rem; margin-bottom: 1.25rem;
        position: relative; overflow: hidden;
        animation: fadeIn 0.3s ease;
    }}
    .hero::before {{
        content: ''; position: absolute;
        top: -60px; right: -60px;
        width: 220px; height: 220px; border-radius: 50%;
        background: radial-gradient(circle, {c['accent_s']} 0%, transparent 70%);
        pointer-events: none;
    }}
    .hero-label {{
        font-size: 10.5px; font-weight: 600; letter-spacing: 0.1em;
        text-transform: uppercase; color: {c['accent']};
        display: inline-flex; align-items: center; gap: 6px;
        background: {c['accent_s']}; border: 1px solid {c['accent_b']};
        padding: 4px 10px; border-radius: 5px; margin-bottom: 14px;
    }}
    .hero-title {{
        font-size: 26px; font-weight: 700; color: {c['text']};
        letter-spacing: -0.03em; line-height: 1.2; margin-bottom: 8px;
    }}
    .hero-sub {{
        font-size: 14px; color: {c['text2']}; line-height: 1.6;
        max-width: 560px; margin-bottom: 1.5rem;
    }}

    .metric-progress {{
        margin-bottom: 10px;
    }}
    .mp-header {{
        display: flex; justify-content: space-between;
        margin-bottom: 5px;
    }}
    .mp-label {{ font-size: 12.5px; color: {c['text2']}; font-weight: 500; }}
    .mp-value {{ font-size: 12.5px; color: {c['text']}; font-weight: 600; }}
    .mp-track {{
        height: 5px; background: {c['card3']}; border-radius: 3px; overflow: hidden;
    }}
    .mp-fill {{
        height: 100%; border-radius: 3px;
        transition: width 0.6s ease;
    }}

    .quick-action {{
        background: {c['card']}; border: 1px solid {c['border']};
        border-radius: 10px; padding: 0.9rem 1rem;
        cursor: pointer; transition: all 0.15s ease;
        display: flex; align-items: center; gap: 10px;
        margin-bottom: 7px;
        animation: fadeIn 0.2s ease;
    }}
    .quick-action:hover {{
        border-color: {c['accent']}; background: {c['accent_s']};
    }}
    .qa-icon {{
        width: 32px; height: 32px; border-radius: 8px;
        background: {c['accent_s']}; display: flex; align-items: center;
        justify-content: center; color: {c['accent']}; flex-shrink: 0;
    }}
    .qa-label {{
        font-size: 13px; font-weight: 600; color: {c['text']};
        flex: 1; letter-spacing: -0.01em;
    }}
    .qa-sub {{ font-size: 11.5px; color: {c['text3']}; margin-top: 1px; }}
    .qa-arrow {{ color: {c['text3']}; }}

    .status-item {{
        display: flex; align-items: center; gap: 10px;
        padding: 8px 0; border-bottom: 1px solid {c['border']};
    }}
    .status-item:last-child {{ border-bottom: none; }}
    .si-icon {{
        width: 26px; height: 26px; border-radius: 6px;
        display: flex; align-items: center; justify-content: center;
        flex-shrink: 0;
    }}
    .si-label {{ font-size: 13px; color: {c['text']}; font-weight: 500; flex: 1; }}
    .si-path {{ font-size: 11px; color: {c['text3']}; }}
    .si-badge-ok {{
        font-size: 10.5px; font-weight: 600; color: {c['green']};
        background: {c['green_s']}; border: 1px solid {c['green_b']};
        padding: 2px 8px; border-radius: 4px;
    }}
    .si-badge-err {{
        font-size: 10.5px; font-weight: 600; color: {c['red']};
        background: {c['red_s']}; border: 1px solid {c['red_b']};
        padding: 2px 8px; border-radius: 4px;
    }}

    .recent-pred-row {{
        display: flex; align-items: center; gap: 12px;
        padding: 9px 14px; border-radius: 9px; margin-bottom: 5px;
        background: {c['card2']}; border: 1px solid {c['border']};
    }}
    .rpr-survived {{
        width: 8px; height: 8px; border-radius: 50%;
        background: {c['green']}; flex-shrink: 0;
    }}
    .rpr-not {{
        width: 8px; height: 8px; border-radius: 50%;
        background: {c['red']}; flex-shrink: 0;
    }}
    .rpr-name {{ font-size: 13px; font-weight: 500; color: {c['text']}; flex: 1; }}
    .rpr-prob {{ font-size: 12px; color: {c['text2']}; min-width: 45px; text-align: right; }}
    .rpr-ts {{ font-size: 11px; color: {c['text3']}; min-width: 55px; text-align: right; }}
    .rpr-badge-s {{
        font-size: 10.5px; font-weight: 600;
        color: {c['green']}; background: {c['green_s']};
        border: 1px solid {c['green_b']}; padding: 2px 8px; border-radius: 4px;
    }}
    .rpr-badge-n {{
        font-size: 10.5px; font-weight: 600;
        color: {c['red']}; background: {c['red_s']};
        border: 1px solid {c['red_b']}; padding: 2px 8px; border-radius: 4px;
    }}

    /* ─── Prediction result cards ─────────────────────────── */
    .result-card-survived {{
        background: linear-gradient(140deg,#052E16 0%,#14532D 100%);
        border: 1px solid rgba(34,197,94,0.22);
        border-radius: 14px; padding: 2rem; text-align: center; color:#fff;
        box-shadow: 0 8px 32px rgba(34,197,94,0.18);
    }}
    .result-card-not {{
        background: linear-gradient(140deg,#450A0A 0%,#7F1D1D 100%);
        border: 1px solid rgba(239,68,68,0.22);
        border-radius: 14px; padding: 2rem; text-align: center; color:#fff;
        box-shadow: 0 8px 32px rgba(239,68,68,0.18);
    }}
    .rc-icon {{
        width: 48px; height: 48px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        margin: 0 auto 12px;
    }}
    .rc-label {{ font-size: 10.5px; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.72; margin-bottom: 5px; }}
    .rc-prob {{ font-size: 2.8rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1; margin: 8px 0; }}
    .rc-sub {{ font-size: 13px; opacity: 0.82; }}
    .rc-conf {{ margin-top: 10px; font-size: 11.5px; opacity: 0.6; }}

    .shap-row {{
        display: flex; align-items: center; gap: 10px;
        padding: 7px 12px; border-radius: 8px; margin-bottom: 4px;
        background: {c['card2']}; border: 1px solid {c['border']};
    }}
    .sr-dot-p {{ width: 7px; height: 7px; border-radius: 50%; background: {c['green']}; flex-shrink: 0; }}
    .sr-dot-n {{ width: 7px; height: 7px; border-radius: 50%; background: {c['red']}; flex-shrink: 0; }}
    .sr-feat {{ font-size: 12.5px; font-weight: 500; color: {c['text']}; flex: 1; }}
    .sr-val-p {{ font-size: 12px; font-weight: 600; color: {c['green']}; }}
    .sr-val-n {{ font-size: 12px; font-weight: 600; color: {c['red']}; }}

    .form-section {{
        background: {c['card']}; border: 1px solid {c['border']};
        border-radius: 12px; padding: 1.25rem 1.5rem; margin-bottom: 10px;
    }}
    .fs-header {{
        display: flex; align-items: center; gap: 8px;
        margin-bottom: 1rem; padding-bottom: 10px;
        border-bottom: 1px solid {c['border']};
    }}
    .fs-icon {{
        width: 26px; height: 26px; border-radius: 6px;
        background: {c['accent_s']}; display: flex; align-items: center;
        justify-content: center; color: {c['accent']};
    }}
    .fs-title {{ font-size: 13px; font-weight: 600; color: {c['text']}; }}

    .stat-block {{
        background: {c['card']}; border: 1px solid {c['border']};
        border-radius: 12px; padding: 0.25rem 1.25rem;
        margin-bottom: 0.75rem;
    }}
    .stat-item {{
        display: flex; align-items: baseline; justify-content: space-between;
        padding: 9px 0; border-bottom: 1px solid {c['border']};
    }}
    .stat-item:last-child {{ border-bottom: none; }}
    .si-key {{ font-size: 12.5px; color: {c['text2']}; }}
    .si-val {{ font-size: 13px; font-weight: 600; color: {c['text']}; text-align: right; max-width: 60%; word-break: break-word; }}

    .lb-row {{
        display: flex; align-items: center; gap: 12px;
        padding: 10px 16px; border-radius: 9px; margin-bottom: 5px;
        background: {c['card2']}; border: 1px solid {c['border']};
        transition: border-color 0.15s;
    }}
    .lb-row.best {{
        border-color: {c['accent_b']}; background: {c['accent_s']};
    }}
    .lb-rank {{ font-size: 12.5px; font-weight: 700; color: {c['text3']}; width: 28px; }}
    .lb-model {{ flex: 1; font-size: 13.5px; font-weight: 600; color: {c['text']}; }}
    .lb-badge {{
        display: inline-flex; align-items: center;
        background: {c['accent_s']}; color: {c['accent']};
        border: 1px solid {c['accent_b']}; border-radius: 5px;
        padding: 2px 8px; font-size: 10.5px; font-weight: 600;
    }}
    .lb-metric {{
        font-size: 12.5px; color: {c['text2']}; min-width: 80px; text-align: right;
    }}

    .report-card {{
        background: {c['card']}; border: 1px solid {c['border']};
        border-radius: 12px; padding: 1.35rem 1.5rem; margin-bottom: 10px;
    }}
    .rc2-title {{ font-size: 14px; font-weight: 600; color: {c['text']}; margin-bottom: 5px; }}
    .rc2-sub {{ font-size: 12.5px; color: {c['text2']}; margin-bottom: 1.25rem; line-height: 1.55; }}

    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(6px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}
    </style>
    """, unsafe_allow_html=True)


def _pl(height=330):
    c = _c()
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=c["text2"], size=11),
        margin=dict(t=14, b=12, l=8, r=8),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=11, color=c["text2"])),
        xaxis=dict(gridcolor=c["border"], linecolor=c["border"], tickfont=dict(size=10), showgrid=True, zeroline=False),
        yaxis=dict(gridcolor=c["border"], linecolor=c["border"], tickfont=dict(size=10), showgrid=True, zeroline=False),
        hoverlabel=dict(bgcolor=c["card"], bordercolor=c["border"], font=dict(family="Inter", size=12, color=c["text"])),
    )


def _chart(title, subtitle=""):
    sub = f'<div class="cw-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="chart-wrap"><div class="cw-title">{title}</div>{sub}', unsafe_allow_html=True)


def _chart_end():
    st.markdown("</div>", unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-head"><span class="sh-title">{title}</span><div class="sh-line"></div></div>', unsafe_allow_html=True)


def page_header(icon_key, title, subtitle, page_id=""):
    c = _c()
    icon = ICONS.get(icon_key, "")
    crumb_label = PAGE_META.get(page_id, (title,))[0]
    st.markdown(f"""
    <div class="page-header">
        <div class="ph-icon">{icon}</div>
        <div class="ph-text">
            <div class="ph-crumb">
                <span>Titanic ML</span>
                <span class="ph-crumb-sep">/</span>
                <span>{crumb_label}</span>
            </div>
            <div class="ph-title">{title}</div>
            <div class="ph-sub">{subtitle}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if page_id != "home":
        if st.button("← Back to Overview", key=f"back_btn_{page_id}", type="secondary"):
            nav_to("home")
        st.markdown("<div style='margin-bottom:1rem;'></div>", unsafe_allow_html=True)


def kpi_grid(cards):
    c = _c()
    html = '<div class="kpi-grid">'
    for card in cards:
        icon_html = ICONS.get(card.get("icon", ""), "")
        html += f"""
        <div class="kpi-card">
            <div class="kpi-icon">{icon_html}</div>
            <div class="kpi-val">{card['value']}</div>
            <div class="kpi-lbl">{card['label']}</div>
        </div>"""
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def nav_to(page_id):
    st.session_state.current_page = page_id
    st.rerun()


@st.cache_resource(show_spinner=False)
def load_pipeline():
    pm = PipelineManager()
    if pm.is_trained():
        logger.info("Loading saved pipeline.")
        try:
            return pm.load(), "ok"
        except Exception as e:
            logger.error(f"Pipeline load failed: {e}")
            return None, "load_error"
    if not os.path.isfile("data/train.csv") or not os.path.isfile("data/test.csv"):
        return None, "dataset_missing"
    logger.info("Training pipeline from scratch.")
    try:
        pm.train()
        return pm, "ok"
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return None, "train_error"


@st.cache_resource(show_spinner=False)
def build_shap_explainer(_pm):
    from src.explainability import ShapExplainer
    explainer = ShapExplainer(_pm.best_model, _pm.feature_cols)
    bg = _pm.X_train if _pm.X_train is not None else _pm.X_val
    explainer.fit(bg)
    return explainer


@st.cache_data(show_spinner=False)
def _train_df():
    if os.path.isfile("data/train.csv"):
        return pd.read_csv("data/train.csv")
    return None


def render_topbar(page_id, pm_status, pm=None):
    c = _c()
    page_label = PAGE_META.get(page_id, ("Overview",))[0]
    if pm_status == "ok":
        dot_color = c["green"]
        status_text = "Pipeline Ready"
    elif pm_status == "dataset_missing":
        dot_color = c["amber"]
        status_text = "Dataset Missing"
    else:
        dot_color = c["red"]
        status_text = "Error"

    model_tag = ""
    if pm is not None and pm.best_model_name:
        model_tag = f'<span class="topbar-model-tag">{pm.best_model_name}</span>'

    st.markdown(f"""
    <div class="topbar">
        <a href="./" target="_self" class="topbar-brand" style="text-decoration: none; color: inherit;">Titanic ML</a>
        <span class="topbar-sep">/</span>
        <span class="topbar-page">{page_label}</span>
        <div class="topbar-spacer"></div>
        {model_tag}
        <div class="topbar-status">
            <div class="status-dot" style="background:{dot_color};
                box-shadow:0 0 6px {dot_color}88;"></div>
            {status_text}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar(pm_status, pm=None):
    c = _c()
    with st.sidebar:
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:10px;
             padding:18px 16px 14px;border-bottom:1px solid {c['border']};">
            <div style="width:30px;height:30px;border-radius:8px;
                 background:{c['accent_s']};border:1px solid {c['accent_b']};
                 display:flex;align-items:center;justify-content:center;">
                {ICONS['logo']}
            </div>
            <div>
                <div style="font-size:14px;font-weight:700;color:{c['text']};letter-spacing:-0.02em;">Titanic ML</div>
                <div style="font-size:10.5px;color:{c['text3']};margin-top:1px;">Survival Prediction</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if pm_status == "ok" and pm:
            st.markdown(f"""
            <div style="margin:10px 10px 4px;padding:8px 12px;background:{c['card2']};
                 border:1px solid {c['border']};border-radius:8px;">
                <div style="font-size:10.5px;color:{c['text3']};font-weight:600;
                     letter-spacing:0.06em;text-transform:uppercase;margin-bottom:4px;">
                     Active Model</div>
                <div style="font-size:12.5px;font-weight:600;color:{c['text']};">
                     {pm.best_model_name}</div>
                <div style="font-size:11.5px;color:{c['accent']};font-weight:600;margin-top:2px;">
                     {pm.metrics.get('Accuracy', 0)*100:.1f}% accuracy</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="font-size:10px;font-weight:600;letter-spacing:0.08em;
             text-transform:uppercase;color:{c['text3']};
             padding:14px 16px 5px;">Workspace</div>
        """, unsafe_allow_html=True)

        current = st.session_state.current_page
        for page_id, label, _badge in NAV_PAGES:
            is_active = current == page_id
            btn_type = "primary" if is_active else "secondary"
            if st.button(label, key=f"nav_{page_id}", type=btn_type, use_container_width=True):
                st.session_state.current_page = page_id
                st.rerun()

        st.markdown(f"<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown("---")

        dark_val = st.toggle("Dark mode", value=st.session_state.dark_mode, key="theme_tog")
        if dark_val != st.session_state.dark_mode:
            st.session_state.dark_mode = dark_val
            st.rerun()

        st.markdown(f"""
        <div style="padding:14px 16px 10px;border-top:1px solid {c['border']};
             margin-top:8px;font-size:11px;color:{c['text3']};line-height:1.7;">
            <div style="font-weight:600;color:{c['text2']};margin-bottom:2px;">v2.0 · Titanic ML</div>
            <div>scikit-learn · shap · plotly</div>
        </div>
        """, unsafe_allow_html=True)

    return current


def page_home(pm):
    c = _c()

    def _go(page_id):
        return lambda: nav_to(page_id)

    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">
            {ICONS['predict']} &nbsp; Machine Learning Pipeline
        </div>
        <div class="hero-title">Titanic Survival Prediction System</div>
        <div class="hero-sub">
            Advanced machine learning pipeline trained on the Kaggle Titanic dataset.
            Predict passenger survival with {pm.best_model_name} — achieving
            {pm.metrics.get('Accuracy',0)*100:.1f}% accuracy with full SHAP explainability.
        </div>
    </div>
    """, unsafe_allow_html=True)

    kpi_grid([
        {"icon": "accuracy", "label": "Best Accuracy",    "value": f"{pm.metrics.get('Accuracy',0)*100:.1f}%"},
        {"icon": "model",    "label": "Best Model",       "value": pm.best_model_name},
        {"icon": "layers",   "label": "Features",         "value": str(len(pm.feature_cols))},
        {"icon": "users",    "label": "Training Rows",    "value": str(pm.train_shape[0]) if pm.train_shape else "—"},
        {"icon": "clock",    "label": "Train Time",       "value": f"{pm.execution_time or '—'}s"},
    ])

    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        section("Model Performance")
        metrics = [
            ("Accuracy",  pm.metrics.get("Accuracy",  0), c["accent"]),
            ("Precision", pm.metrics.get("Precision", 0), "#22C55E"),
            ("Recall",    pm.metrics.get("Recall",    0), "#F59E0B"),
            ("F1 Score",  pm.metrics.get("F1 Score",  0), "#EC4899"),
            ("ROC AUC",   pm.metrics.get("ROC AUC",   0), "#8B5CF6"),
        ]
        metric_html = '<div style="background:{};border:1px solid {};border-radius:12px;padding:1rem 1.25rem;">'.format(c["card"], c["border"])
        for label, val, color in metrics:
            pct = int(val * 100)
            metric_html += f"""
            <div class="metric-progress">
                <div class="mp-header">
                    <span class="mp-label">{label}</span>
                    <span class="mp-value">{val:.4f}</span>
                </div>
                <div class="mp-track">
                    <div class="mp-fill" style="width:{pct}%;background:{color};"></div>
                </div>
            </div>"""
        metric_html += "</div>"
        st.markdown(metric_html, unsafe_allow_html=True)

        df = _train_df()
        if df is not None:
            section("Dataset Summary")
            total = len(df)
            survived_count = int(df["Survived"].sum())
            female_count = int((df["Sex"] == "female").sum())
            avg_age = df["Age"].mean()
            miss_pct = df.isnull().mean().mean() * 100

            stats_html = f"""
            <div class="stat-block">
                <div class="stat-item">
                    <span class="si-key">Total passengers</span>
                    <span class="si-val">{total:,}</span>
                </div>
                <div class="stat-item">
                    <span class="si-key">Survived</span>
                    <span class="si-val">{survived_count} ({survived_count/total*100:.1f}%)</span>
                </div>
                <div class="stat-item">
                    <span class="si-key">Female passengers</span>
                    <span class="si-val">{female_count} ({female_count/total*100:.1f}%)</span>
                </div>
                <div class="stat-item">
                    <span class="si-key">Average age</span>
                    <span class="si-val">{avg_age:.1f} years</span>
                </div>
                <div class="stat-item">
                    <span class="si-key">Missing values (avg)</span>
                    <span class="si-val">{miss_pct:.1f}%</span>
                </div>
                <div class="stat-item">
                    <span class="si-key">Test set size</span>
                    <span class="si-val">{pm.test_shape[0] if pm.test_shape else '—'} passengers</span>
                </div>
            </div>"""
            st.markdown(stats_html, unsafe_allow_html=True)

    with right_col:
        section("Quick Actions")

        actions = [
            ("predict",     "predict",     "Predict Passenger",  "Run single survival prediction"),
            ("batch",       "batch",       "Batch Upload",       "Predict from a CSV file"),
            ("leaderboard", "leaderboard", "Model Leaderboard",  "Compare all algorithms"),
            ("analytics",   "analytics",  "View Analytics",     "Explore dataset charts"),
            ("reports",     "reports",    "Export Reports",     "Generate PDF reports"),
        ]

        for page_id, icon_key, label, sub in actions:
            qa_html = f"""
            <div class="quick-action">
                <div class="qa-icon">{ICONS[icon_key]}</div>
                <div>
                    <div class="qa-label">{label}</div>
                    <div class="qa-sub">{sub}</div>
                </div>
                <div class="qa-arrow">{ICONS['arrow_right']}</div>
            </div>"""
            st.markdown(qa_html, unsafe_allow_html=True)
            if st.button(f"Go to {label}", key=f"qa_{page_id}", use_container_width=True):
                nav_to(page_id)
            st.markdown('<style>.stButton:last-child{margin-top:-42px;opacity:0;}</style>', unsafe_allow_html=True)

        section("System Status")
        checks = [
            ("Training Data",    "data/train.csv",           "data/train.csv"),
            ("Test Data",        "data/test.csv",            "data/test.csv"),
            ("Trained Pipeline", "models/pipeline.pkl",      "models/pipeline.pkl"),
            ("Submission CSV",   "outputs/submission.csv",   "outputs/submission.csv"),
        ]
        status_html = f'<div style="background:{c["card"]};border:1px solid {c["border"]};border-radius:12px;padding:0.25rem 1.1rem;">'
        for label, path, display_path in checks:
            exists = os.path.isfile(path)
            icon_html = ICONS["check"] if exists else ICONS["x"]
            icon_bg = c["green_s"] if exists else c["red_s"]
            icon_color = c["green"] if exists else c["red"]
            badge_cls = "si-badge-ok" if exists else "si-badge-err"
            badge_text = "Found" if exists else "Missing"
            status_html += f"""
            <div class="status-item">
                <div class="si-icon" style="background:{icon_bg};color:{icon_color};">{icon_html}</div>
                <div style="flex:1;">
                    <div class="si-label">{label}</div>
                    <div class="si-path">{display_path}</div>
                </div>
                <span class="{badge_cls}">{badge_text}</span>
            </div>"""
        status_html += "</div>"
        st.markdown(status_html, unsafe_allow_html=True)

    section("Recent Predictions")
    if not st.session_state.recent_preds:
        st.markdown(f"""
        <div style="background:{c['card']};border:1.5px dashed {c['border2']};border-radius:12px;
             padding:2rem;text-align:center;">
            <div style="color:{c['text3']};font-size:13px;margin-bottom:5px;font-weight:500;">No predictions yet</div>
            <div style="color:{c['text3']};font-size:12px;">
                Use the <span style="color:{c['accent']};font-weight:600;">Predict</span> page to run your first prediction.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for rec in st.session_state.recent_preds[:8]:
            dot_cls = "rpr-survived" if rec["pred"] == 1 else "rpr-not"
            badge_cls = "rpr-badge-s" if rec["pred"] == 1 else "rpr-badge-n"
            badge_text = "Survived" if rec["pred"] == 1 else "Not Survived"
            st.markdown(f"""
            <div class="recent-pred-row">
                <div class="{dot_cls}"></div>
                <div class="rpr-name">{rec['name']}</div>
                <span style="font-size:11px;color:{c['text3']}">Class {rec['pclass']} · {rec['sex'].capitalize()} · Age {rec['age']}</span>
                <div class="rpr-prob">{rec['prob']*100:.1f}%</div>
                <span class="{badge_cls}">{badge_text}</span>
                <div class="rpr-ts">{rec['ts']}</div>
            </div>
            """, unsafe_allow_html=True)


def page_analytics(pm):
    page_header("analytics", "Analytics", "Dataset distributions, correlations, and survival analysis.", "analytics")

    df = _train_df()
    if df is None:
        st.info("Place data/train.csv in the data/ folder to view analytics.")
        return

    c = _c()
    kpi_grid([
        {"icon": "users",    "label": "Total Passengers", "value": str(len(df))},
        {"icon": "accuracy", "label": "Survival Rate",    "value": f"{df['Survived'].mean()*100:.1f}%"},
        {"icon": "clock",    "label": "Avg Age",          "value": f"{df['Age'].mean():.1f}y"},
        {"icon": "database", "label": "Missing Cells",    "value": f"{df.isnull().sum().sum():,}"},
    ])

    section("Survival Overview")
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        _chart("Survival Distribution", "Overall survival rate in training data")
        cnts = df["Survived"].value_counts().reset_index()
        cnts.columns = ["Survived", "Count"]
        cnts["Label"] = cnts["Survived"].map({0: "Not Survived", 1: "Survived"})
        fig = go.Figure(go.Pie(labels=cnts["Label"], values=cnts["Count"], hole=0.56,
                               marker_colors=[c["red"], c["accent"]], textinfo="percent",
                               textfont_size=12))
        fig.update_layout(**_pl(290))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    with col2:
        _chart("Gender vs Survival", "Breakdown of survival by gender")
        gdf = df.groupby(["Sex","Survived"]).size().reset_index(name="Count")
        gdf["Outcome"] = gdf["Survived"].map({0:"Not Survived", 1:"Survived"})
        fig2 = px.bar(gdf, x="Sex", y="Count", color="Outcome", barmode="group",
                      color_discrete_map={"Survived": c["accent"], "Not Survived": c["red"]})
        fig2.update_layout(**_pl(290))
        fig2.update_traces(marker_line_width=0)
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    section("Demographic Breakdown")
    col3, col4 = st.columns(2, gap="medium")
    with col3:
        _chart("Class vs Survival", "Survival by passenger class")
        pdf = df.groupby(["Pclass","Survived"]).size().reset_index(name="Count")
        pdf["Outcome"] = pdf["Survived"].map({0:"Not Survived",1:"Survived"})
        pdf["Class"] = "Class " + pdf["Pclass"].astype(str)
        fig3 = px.bar(pdf, x="Class", y="Count", color="Outcome", barmode="group",
                      color_discrete_map={"Survived":c["accent"],"Not Survived":c["red"]})
        fig3.update_layout(**_pl(290))
        fig3.update_traces(marker_line_width=0)
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    with col4:
        _chart("Age Distribution", "Age density by survival outcome")
        fig4 = go.Figure()
        for surv, label, color in [(0,"Not Survived",c["red"]),(1,"Survived",c["accent"])]:
            ages = df[df["Survived"]==surv]["Age"].dropna()
            fig4.add_trace(go.Histogram(x=ages, name=label, opacity=0.7,
                                        marker_color=color, nbinsx=28))
        fig4.update_layout(barmode="overlay", **_pl(290))
        fig4.update_traces(marker_line_width=0)
        st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    section("Statistical Analysis")
    col5, col6 = st.columns(2, gap="medium")
    with col5:
        _chart("Fare Distribution", "Fare range by survival outcome")
        fig5 = go.Figure()
        for surv, label, color in [(0,"Not Survived",c["red"]),(1,"Survived",c["accent"])]:
            fares = df[df["Survived"]==surv]["Fare"].dropna()
            fig5.add_trace(go.Box(y=fares, name=label, marker_color=color,
                                   boxmean=True, line_color=color))
        fig5.update_layout(**_pl(290))
        st.plotly_chart(fig5, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    with col6:
        _chart("Correlation Heatmap", "Feature correlation matrix")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        corr = df[num_cols].corr().round(2)
        fig6 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1, aspect="auto")
        layout6 = _pl(290)
        fig6.update_layout(**layout6)
        fig6.update_coloraxes(colorbar_tickfont_size=9)
        st.plotly_chart(fig6, use_container_width=True, config={"displayModeBar": False})
        _chart_end()


def page_predict(pm):
    c = _c()
    page_header("predict", "Single Prediction", "Enter passenger details to predict survival probability.", "predict")

    with st.form("pred_form", clear_on_submit=False):
        st.markdown(f'<div class="form-section"><div class="fs-header"><div class="fs-icon">{ICONS["user"]}</div><div class="fs-title">Passenger Information</div></div>', unsafe_allow_html=True)
        r1c1, r1c2, r1c3, r1c4 = st.columns(4, gap="medium")
        with r1c1:
            pclass = st.selectbox("Passenger Class", [1,2,3], index=2, format_func=lambda x: f"Class {x}")
        with r1c2:
            sex = st.selectbox("Gender", ["female","male"], format_func=str.capitalize)
        with r1c3:
            age = st.slider("Age", 1, 80, 30)
        with r1c4:
            name = st.text_input("Full Name", value="Smith, Mr. John", help="Used to extract title")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(f'<div class="form-section" style="margin-top:10px"><div class="fs-header"><div class="fs-icon">{ICONS["plane"]}</div><div class="fs-title">Travel Information</div></div>', unsafe_allow_html=True)
        r2c1, r2c2, r2c3, r2c4 = st.columns(4, gap="medium")
        with r2c1:
            fare = st.number_input("Fare (£)", min_value=0.0, max_value=600.0, value=32.0, step=0.5)
        with r2c2:
            embarked = st.selectbox("Port of Embarkation", ["S","C","Q"],
                                    format_func=lambda x: {"S":"Southampton","C":"Cherbourg","Q":"Queenstown"}[x])
        with r2c3:
            sibsp = st.number_input("Siblings / Spouses", min_value=0, max_value=8, value=0)
        with r2c4:
            parch = st.number_input("Parents / Children", min_value=0, max_value=6, value=0)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(f'<div class="form-section" style="margin-top:10px"><div class="fs-header"><div class="fs-icon">{ICONS["ticket"]}</div><div class="fs-title">Ticket Information</div></div>', unsafe_allow_html=True)
        tc1, _ = st.columns([2, 5], gap="medium")
        with tc1:
            ticket = st.text_input("Ticket Number", value="A12345")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        _, b1, _ = st.columns([3, 2, 3])
        with b1:
            submitted = st.form_submit_button("Predict Survival", use_container_width=True)

    if not submitted:
        return

    try:
        with st.spinner("Running prediction..."):
            pred, prob, X_input = pm.predict_single(pclass, name, sex, age, sibsp, parch, ticket, fare, embarked)
        confidence = max(prob, 1-prob) * 100

        rec = {
            "name": name, "pred": pred, "prob": prob,
            "pclass": pclass, "sex": sex, "age": age,
            "ts": datetime.now().strftime("%H:%M:%S"),
        }
        st.session_state.recent_preds.insert(0, rec)
        if len(st.session_state.recent_preds) > 10:
            st.session_state.recent_preds = st.session_state.recent_preds[:10]

        section("Prediction Result")
        col_res, col_gauge = st.columns([1,1], gap="large")

        with col_res:
            if pred == 1:
                st.markdown(f"""
                <div class="result-card-survived">
                    <div class="rc-icon" style="background:rgba(34,197,94,0.2);color:#4ADE80;">
                        {ICONS['check_lg']}
                    </div>
                    <div class="rc-label">Prediction</div>
                    <div class="rc-prob">{prob*100:.1f}%</div>
                    <div class="rc-sub">Survival Probability</div>
                    <div class="rc-conf">Confidence: {confidence:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card-not">
                    <div class="rc-icon" style="background:rgba(239,68,68,0.2);color:#F87171;">
                        {ICONS['x_lg']}
                    </div>
                    <div class="rc-label">Prediction</div>
                    <div class="rc-prob">{(1-prob)*100:.1f}%</div>
                    <div class="rc-sub">Non-Survival Probability</div>
                    <div class="rc-conf">Confidence: {confidence:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

        with col_gauge:
            bar_color = "#22C55E" if pred == 1 else "#EF4444"
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=prob*100,
                number={"suffix":"%","font":{"size":32,"family":"Inter","color":c["text"]}},
                gauge={
                    "axis":{"range":[0,100],"tickwidth":0,"tickcolor":"rgba(0,0,0,0)",
                            "tickfont":{"size":9,"color":c["text3"]}},
                    "bar":{"color":bar_color,"thickness":0.22},
                    "bgcolor":c["card2"], "borderwidth":0,
                    "steps":[
                        {"range":[0,40],"color":"rgba(239,68,68,0.07)"},
                        {"range":[40,60],"color":"rgba(234,179,8,0.07)"},
                        {"range":[60,100],"color":"rgba(34,197,94,0.07)"},
                    ],
                    "threshold":{"line":{"color":"rgba(255,255,255,0.35)","width":1.5},"value":50},
                },
            ))
            layout_g = _pl(255)
            layout_g["margin"] = dict(t=20, b=10, l=20, r=20)
            layout_g.pop("xaxis", None)
            layout_g.pop("yaxis", None)
            fig_g.update_layout(**layout_g)
            st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar": False})

        section("SHAP Explanation")
        try:
            explainer = build_shap_explainer(pm)
            contribs = explainer.explain_single(X_input)
            positive = [x for x in contribs if x["shap_value"] > 0]
            negative = [x for x in contribs if x["shap_value"] < 0]

            ca, cb = st.columns(2, gap="large")
            with ca:
                st.markdown(f"<p style='font-size:11.5px;font-weight:600;color:{c['text2']};margin-bottom:7px;text-transform:uppercase;letter-spacing:0.07em;'>Increasing Survival</p>", unsafe_allow_html=True)
                for item in positive[:5]:
                    st.markdown(f'<div class="shap-row"><div class="sr-dot-p"></div><div class="sr-feat">{item["feature"]}</div><div class="sr-val-p">+{item["shap_value"]:.3f}</div></div>', unsafe_allow_html=True)
            with cb:
                st.markdown(f"<p style='font-size:11.5px;font-weight:600;color:{c['text2']};margin-bottom:7px;text-transform:uppercase;letter-spacing:0.07em;'>Decreasing Survival</p>", unsafe_allow_html=True)
                for item in negative[:5]:
                    st.markdown(f'<div class="shap-row"><div class="sr-dot-n"></div><div class="sr-feat">{item["feature"]}</div><div class="sr-val-n">{item["shap_value"]:.3f}</div></div>', unsafe_allow_html=True)

            top10 = contribs[:10]
            feats = [x["feature"] for x in top10]
            vals = [x["shap_value"] for x in top10]
            bar_clrs = [c["green"] if v > 0 else c["red"] for v in vals]

            _chart("Feature Contributions", "SHAP values — impact of each feature on this prediction")
            fig_s = go.Figure(go.Bar(
                x=vals[::-1], y=feats[::-1], orientation="h",
                marker=dict(color=bar_clrs[::-1], line_width=0),
                text=[f"{v:+.3f}" for v in vals[::-1]], textposition="outside",
                textfont=dict(size=10, color=c["text2"]),
            ))
            fig_s.add_vline(x=0, line_color=c["border2"], line_width=1, line_dash="dot")
            ls = _pl(310)
            ls["margin"] = dict(t=10, b=10, l=10, r=65)
            fig_s.update_layout(**ls)
            st.plotly_chart(fig_s, use_container_width=True, config={"displayModeBar": False})
            _chart_end()

        except Exception as shap_err:
            st.info(f"SHAP explanation unavailable: {shap_err}")

        logger.info(f"Prediction | pred={pred} | prob={prob:.4f} | name={name}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        logger.error(f"Prediction error: {e}")


def page_batch(pm):
    c = _c()
    page_header("batch", "Batch Prediction", "Upload a CSV to predict survival for multiple passengers at scale.", "batch")

    st.markdown(f"""
    <div style="background:{c['card2']};border:1.5px dashed {c['border2']};border-radius:12px;
         padding:1rem 1.25rem;margin-bottom:1rem;">
        <p style="font-size:12.5px;color:{c['text2']};margin:0;line-height:1.7;">
            Upload a CSV matching the Kaggle Titanic <code>test.csv</code> format.
            Required: <strong>PassengerId, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Embarked</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV File", type=["csv"], label_visibility="collapsed")
    if uploaded is None:
        return

    try:
        df_raw = pd.read_csv(uploaded)
        st.markdown(f"<p style='font-size:12.5px;color:{c['text2']};margin-bottom:0.5rem'><strong>{len(df_raw)}</strong> passengers detected.</p>", unsafe_allow_html=True)
        st.dataframe(df_raw.head(5), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Could not parse file: {e}")
        return

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    if not st.button("Run Predictions", use_container_width=False):
        return

    try:
        with st.spinner("Predicting survival for all passengers..."):
            result_df = pm.predict_batch(df_raw)

        survived = int(result_df["Survived"].sum())
        total = len(result_df)

        section("Results Summary")
        kpi_grid([
            {"icon": "users",    "label": "Total Passengers",    "value": str(total)},
            {"icon": "check",    "label": "Predicted Survived",  "value": f"{survived} ({survived/total*100:.1f}%)"},
            {"icon": "x",        "label": "Not Survived",         "value": f"{total-survived} ({(total-survived)/total*100:.1f}%)"},
        ])

        section("Prediction Table")
        st.dataframe(result_df, use_container_width=True, height=360, hide_index=True)

        col_pie, col_dl = st.columns([2, 3], gap="large")
        with col_pie:
            _chart("Survival Distribution")
            fig = go.Figure(go.Pie(
                labels=["Not Survived","Survived"],
                values=[total-survived, survived], hole=0.55,
                marker_colors=[c["red"], c["accent"]],
                textinfo="percent", textfont_size=12,
            ))
            fig.update_layout(**_pl(250))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            _chart_end()

        with col_dl:
            section("Download")
            kaggle_csv = result_df[["PassengerId","Survived"]].to_csv(index=False).encode("utf-8")
            full_csv = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download Kaggle Submission", data=kaggle_csv,
                               file_name="predicted_output.csv", mime="text/csv",
                               use_container_width=True)
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            st.download_button("Download Full Results (with probabilities)", data=full_csv,
                               file_name="predicted_output_full.csv", mime="text/csv",
                               use_container_width=True)

        logger.info(f"Batch prediction | total={total} | survived={survived}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        logger.error(f"Batch prediction error: {e}")


def page_leaderboard(pm):
    c = _c()
    page_header("leaderboard", "Model Leaderboard", "Performance comparison across all trained algorithms.", "leaderboard")

    if not pm.all_model_metrics:
        if pm.comparison_table is not None:
            st.dataframe(pm.comparison_table, use_container_width=True)
        else:
            st.info("Retrain the pipeline to see leaderboard data.")
        return

    ranked = sorted(pm.all_model_metrics.items(), key=lambda x: x[1].get("Accuracy",0), reverse=True)
    ranks = {1:"1st",2:"2nd",3:"3rd",4:"4th",5:"5th"}

    section("Rankings")
    for rank, (name, m) in enumerate(ranked, start=1):
        is_best = name == pm.best_model_name
        badge = f'<span class="lb-badge">Best</span>' if is_best else ""
        cls = "lb-row best" if is_best else "lb-row"
        st.markdown(f"""
        <div class="{cls}">
            <div class="lb-rank">{ranks.get(rank,f'#{rank}')}</div>
            <div class="lb-model">{name} {badge}</div>
            <div class="lb-metric">Acc: <strong>{m.get('Accuracy',0)*100:.2f}%</strong></div>
            <div class="lb-metric">F1: <strong>{m.get('F1 Score',0):.4f}</strong></div>
            <div class="lb-metric">AUC: <strong>{m.get('ROC AUC',0):.4f}</strong></div>
            <div class="lb-metric">CV: <strong>{m.get('CV Mean',0):.4f}</strong></div>
        </div>
        """, unsafe_allow_html=True)

    section("Metrics Table")
    rows = []
    for name, m in ranked:
        rows.append({
            "Model":m if m != pm.best_model_name else f"{name} ★",
            "Accuracy":f"{m.get('Accuracy',0)*100:.2f}%",
            "Precision":f"{m.get('Precision',0):.4f}",
            "Recall":f"{m.get('Recall',0):.4f}",
            "F1":f"{m.get('F1 Score',0):.4f}",
            "ROC AUC":f"{m.get('ROC AUC',0):.4f}",
            "CV Mean":f"{m.get('CV Mean',0):.4f}",
            "Train (s)":m.get("Training Time (s)","—"),
            "Pred (ms)":m.get("Prediction Time (ms)","—"),
        })
    rows[0]["Model"] = f"{ranked[0][0]} ★"
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    section("Visual Comparison")
    model_names = [r[0] for r in ranked]
    accuracies = [r[1].get("Accuracy",0)*100 for r in ranked]
    bar_clrs = [c["accent"] if n == pm.best_model_name else c["border2"] for n in model_names]

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        _chart("Accuracy Comparison", "Validation accuracy across all models")
        fig_b = go.Figure(go.Bar(
            x=model_names, y=accuracies,
            marker=dict(color=bar_clrs, line_width=0),
            text=[f"{a:.1f}%" for a in accuracies], textposition="outside",
            textfont=dict(size=10),
        ))
        lb = _pl(300)
        lb["yaxis"]["range"] = [70, 100]
        fig_b.update_layout(**lb)
        st.plotly_chart(fig_b, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    with col2:
        _chart("Multi-Metric Radar", "Comparative view across key metrics")
        labels = ["Accuracy","Precision","Recall","F1 Score","ROC AUC"]
        palette = [c["accent"],"#22C55E","#F59E0B","#EC4899","#8B5CF6"]
        fig_r = go.Figure()
        for i, (name, m) in enumerate(ranked):
            vals = [m.get("Accuracy",0),m.get("Precision",0),m.get("Recall",0),m.get("F1 Score",0),m.get("ROC AUC",0)]
            cv = vals + [vals[0]]
            cl = labels + [labels[0]]
            fig_r.add_trace(go.Scatterpolar(r=cv, theta=cl, fill="toself", name=name,
                                             line_color=palette[i%len(palette)], opacity=0.55))
        lr = _pl(300)
        lr.pop("xaxis", None)
        lr.pop("yaxis", None)
        lr["polar"] = dict(
            radialaxis=dict(visible=True, range=[0,1], tickfont=dict(size=8,color=c["text3"]), gridcolor=c["border"], linecolor=c["border"]),
            angularaxis=dict(tickfont=dict(size=10,color=c["text2"]), gridcolor=c["border"]),
            bgcolor="rgba(0,0,0,0)",
        )
        fig_r.update_layout(**lr)
        st.plotly_chart(fig_r, use_container_width=True, config={"displayModeBar": False})
        _chart_end()


def page_tuning(pm):
    c = _c()
    page_header("tuning", "Hyperparameter Tuning", "GridSearchCV optimization for Random Forest, Decision Tree, and KNN.", "tuning")

    if pm.X_train is None:
        st.warning("Training data not saved. Run `python app.py` to retrain.")
        return

    st.markdown(f"""
    <div style="background:{c['card2']};border:1px solid {c['border']};border-radius:10px;
         padding:14px 18px;margin-bottom:1.25rem;">
        <p style="font-size:13px;color:{c['text2']};margin:0;line-height:1.65;">
            Performs exhaustive GridSearchCV using 5-fold cross-validation.
            Expected runtime: <strong style="color:{c['text']}">3–8 minutes</strong> depending on hardware.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if "tuning_results" not in st.session_state:
        _, bc, _ = st.columns([3,2,3])
        with bc:
            if st.button("Start Hyperparameter Tuning", use_container_width=True):
                from src.hyperparameter_tuning import HyperparameterTuner
                with st.spinner("Running GridSearchCV across Random Forest, Decision Tree, KNN..."):
                    tuner = HyperparameterTuner(random_state=42, cv=5)
                    tuner.tune_all(pm.X_train, pm.y_train)
                    st.session_state["tuning_results"] = tuner.results
                    st.session_state["tuning_df"] = tuner.get_results_df()
                    logger.info("Hyperparameter tuning completed.")
                st.rerun()
        return

    results = st.session_state["tuning_results"]
    df = st.session_state["tuning_df"]

    st.markdown(f"""
    <div style="background:{c['green_s']};border:1px solid {c['green_b']};border-radius:8px;
         padding:10px 16px;margin-bottom:1rem;font-size:13px;color:{c['green']};">
        Tuning complete. Results cached for this session.
    </div>
    """, unsafe_allow_html=True)

    section("Results Summary")
    st.dataframe(df[["Model","Best CV Score","Tuning Time (s)"]], use_container_width=True, hide_index=True)

    section("Best Hyperparameters")
    for _, row in df.iterrows():
        with st.expander(f"{row['Model']} — Best Parameters"):
            st.code(row["Best Params"], language="python")

    section("Tuned vs Default Performance")
    default_cv = {n: m.get("CV Mean",0) for n, m in pm.all_model_metrics.items()}
    tuned_cv = {name: info["best_score"] for name, info in results.items()}
    model_names = list(tuned_cv.keys())
    default_vals = [default_cv.get(n,0) for n in model_names]
    tuned_vals = [tuned_cv[n] for n in model_names]

    _chart("Default vs Tuned Accuracy", "Improvement from GridSearchCV optimization")
    fig = go.Figure(data=[
        go.Bar(name="Default", x=model_names, y=default_vals, marker=dict(color=c["border2"], line_width=0)),
        go.Bar(name="Tuned",   x=model_names, y=tuned_vals,   marker=dict(color=c["accent"],  line_width=0)),
    ])
    lt = _pl(310)
    lt["barmode"] = "group"
    lt["yaxis"]["range"] = [0.70, 0.95]
    fig.update_layout(**lt)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    _chart_end()

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    _, rb, _ = st.columns([4,2,4])
    with rb:
        if st.button("Re-run Tuning", use_container_width=True):
            for key in ["tuning_results","tuning_df"]:
                st.session_state.pop(key, None)
            st.rerun()


def page_evaluation(pm):
    c = _c()
    page_header("evaluation", "Model Evaluation", "Confusion matrix, ROC curve, and classification report.", "evaluation")

    from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, classification_report, roc_auc_score

    if pm.X_val is None or pm.y_val is None:
        st.warning("Validation data not available. Retrain the pipeline.")
        return

    y_pred = np.clip(np.round(pm.best_model.predict(pm.X_val)), 0, 1).astype(int)
    y_prob = pm.best_model.predict_proba(pm.X_val)[:,1] if hasattr(pm.best_model,"predict_proba") else np.clip(pm.best_model.predict(pm.X_val),0,1)
    cm = confusion_matrix(pm.y_val, y_pred)
    fpr, tpr, _ = roc_curve(pm.y_val, y_prob)
    auc_score = roc_auc_score(pm.y_val, y_prob)
    prec_c, rec_c, _ = precision_recall_curve(pm.y_val, y_prob)

    section("Confusion Matrix & ROC Curve")
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        _chart("Confusion Matrix", "Predicted vs actual outcomes on validation set")
        labels = ["Not Survived","Survived"]
        fig_cm = px.imshow(cm, text_auto=True, x=labels, y=labels,
                           color_continuous_scale=[[0,c["card2"]],[1,c["accent"]]], aspect="auto")
        lcm = _pl(300)
        lcm["xaxis"]["title"] = "Predicted"
        lcm["yaxis"]["title"] = "Actual"
        fig_cm.update_layout(**lcm)
        fig_cm.update_traces(textfont_size=14)
        st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    with col2:
        _chart("ROC Curve", f"AUC = {auc_score:.4f} — {pm.best_model_name}")
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines", name=f"AUC = {auc_score:.4f}",
            line=dict(color=c["accent"], width=2),
            fill="tozeroy", fillcolor=c["accent_s"],
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode="lines", name="Random",
            line=dict(color=c["border2"], width=1.2, dash="dash"),
        ))
        lroc = _pl(300)
        lroc["xaxis"]["title"] = "False Positive Rate"
        lroc["yaxis"]["title"] = "True Positive Rate"
        fig_roc.update_layout(**lroc)
        st.plotly_chart(fig_roc, use_container_width=True, config={"displayModeBar": False})
        _chart_end()

    section("Precision-Recall Curve")
    _chart("Precision vs Recall", "Tradeoff between precision and recall across decision thresholds")
    fig_pr = go.Figure(go.Scatter(
        x=rec_c, y=prec_c, mode="lines",
        line=dict(color=c["green"], width=2),
        fill="tozeroy", fillcolor=c["green_s"], name="Precision-Recall",
    ))
    lpr = _pl(270)
    lpr["xaxis"]["title"] = "Recall"
    lpr["yaxis"]["title"] = "Precision"
    fig_pr.update_layout(**lpr)
    st.plotly_chart(fig_pr, use_container_width=True, config={"displayModeBar": False})
    _chart_end()

    section("Classification Report")
    report = classification_report(pm.y_val, y_pred, target_names=["Not Survived","Survived"], zero_division=0)
    st.code(report, language="text")


def page_features(pm):
    c = _c()
    page_header("features", "Feature Importance", "Understand which features drive model predictions.", "features")

    model = pm.best_model
    feature_names = pm.feature_cols
    base_clf = model.named_steps.get("clf", model) if hasattr(model, "named_steps") else model

    tab1, tab2, tab3 = st.tabs(["Model Importance", "SHAP Importance", "Permutation Importance"])

    with tab1:
        if hasattr(base_clf, "feature_importances_"):
            imps = base_clf.feature_importances_
            order = np.argsort(imps)
            _chart(f"Feature Importance — {pm.best_model_name}", "Gini/entropy importance scores from the model")
            fig = go.Figure(go.Bar(
                x=imps[order], y=[feature_names[i] for i in order], orientation="h",
                marker=dict(color=imps[order], colorscale=[[0,c["border2"]],[1,c["accent"]]],
                            showscale=True, colorbar=dict(thickness=10,tickfont=dict(size=9)), line_width=0),
                text=[f"{v:.4f}" for v in imps[order]], textposition="outside",
                textfont=dict(size=9, color=c["text2"]),
            ))
            lfi = _pl(380)
            lfi["margin"]["r"] = 85
            fig.update_layout(**lfi)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            _chart_end()
        elif hasattr(base_clf, "coef_"):
            coefs = np.abs(base_clf.coef_[0])
            order = np.argsort(coefs)
            _chart("Feature Coefficients", "Absolute coefficient magnitudes (Logistic Regression)")
            fig = go.Figure(go.Bar(
                x=coefs[order], y=[feature_names[i] for i in order], orientation="h",
                marker=dict(color=c["accent"], line_width=0),
                text=[f"{v:.4f}" for v in coefs[order]], textposition="outside",
                textfont=dict(size=9, color=c["text2"]),
            ))
            fig.update_layout(**_pl(380))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            _chart_end()
        else:
            st.info("Feature importance not available for this model type.")

    with tab2:
        try:
            explainer = build_shap_explainer(pm)
            X_s = pm.X_val[:100] if pm.X_val is not None else pm.X_train[:100]
            mean_abs = explainer.get_mean_abs_shap(X_s)
            order = np.argsort(mean_abs)
            _chart("SHAP Feature Importance", "Mean absolute SHAP values across the validation set")
            fig = go.Figure(go.Bar(
                x=mean_abs[order], y=[feature_names[i] for i in order], orientation="h",
                marker=dict(color=mean_abs[order], colorscale=[[0,c["border2"]],[1,"#8B5CF6"]],
                            showscale=True, colorbar=dict(thickness=10,tickfont=dict(size=9)), line_width=0),
                text=[f"{v:.4f}" for v in mean_abs[order]], textposition="outside",
                textfont=dict(size=9, color=c["text2"]),
            ))
            lfs = _pl(380)
            lfs["margin"]["r"] = 85
            fig.update_layout(**lfs)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            _chart_end()
        except Exception as e:
            st.info(f"SHAP importance unavailable: {e}")

    with tab3:
        try:
            from sklearn.inspection import permutation_importance
            if pm.X_val is None:
                st.info("Validation data not available.")
            else:
                with st.spinner("Computing permutation importance (10 repeats)..."):
                    result = permutation_importance(pm.best_model, pm.X_val, pm.y_val, n_repeats=10, random_state=42)
                order = np.argsort(result.importances_mean)
                _chart("Permutation Importance", "Mean accuracy decrease when each feature is shuffled")
                fig = go.Figure(go.Bar(
                    x=result.importances_mean[order],
                    y=[feature_names[i] for i in order], orientation="h",
                    marker=dict(color=result.importances_mean[order],
                                colorscale=[[0,c["border2"]],[1,c["green"]]],
                                showscale=True, colorbar=dict(thickness=10,tickfont=dict(size=9)), line_width=0),
                    error_x=dict(type="data", array=result.importances_std[order], color=c["text3"], thickness=1.2),
                ))
                lpi = _pl(380)
                lpi["margin"]["r"] = 85
                fig.update_layout(**lpi)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                _chart_end()
        except Exception as e:
            st.info(f"Permutation importance error: {e}")


def page_statistics(pm):
    c = _c()
    page_header("statistics", "Project Statistics", "Dataset dimensions, pipeline metadata, and configuration.", "statistics")

    pipeline_kb = os.path.getsize("models/pipeline.pkl")/1024 if os.path.isfile("models/pipeline.pkl") else 0
    model_kb    = os.path.getsize("models/trained_model.pkl")/1024 if os.path.isfile("models/trained_model.pkl") else 0

    def stat_card(items):
        html = f'<div class="stat-block">'
        for k, v in items:
            html += f'<div class="stat-item"><span class="si-key">{k}</span><span class="si-val">{v}</span></div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

    section("Dataset Overview")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        stat_card([
            ("Training set",       f"{pm.train_shape[0]} rows × {pm.train_shape[1]} cols" if pm.train_shape else "—"),
            ("Test set",           f"{pm.test_shape[0]} rows × {pm.test_shape[1]} cols" if pm.test_shape else "—"),
            ("Training split",     f"{int(pm.train_shape[0]*0.8)} samples" if pm.train_shape else "—"),
            ("Validation split",   f"{int(pm.train_shape[0]*0.2)} samples" if pm.train_shape else "—"),
            ("Features engineered",str(len(pm.feature_cols))),
            ("Algorithms compared",str(len(pm.all_model_metrics))),
        ])
    with col2:
        stat_card([
            ("Best model",    pm.best_model_name),
            ("Accuracy",      f"{pm.metrics.get('Accuracy',0)*100:.2f}%"),
            ("Precision",     f"{pm.metrics.get('Precision',0):.4f}"),
            ("Recall",        f"{pm.metrics.get('Recall',0):.4f}"),
            ("F1 Score",      f"{pm.metrics.get('F1 Score',0):.4f}"),
            ("ROC AUC",       f"{pm.metrics.get('ROC AUC',0):.4f}"),
        ])

    section("Pipeline Info")
    col3, col4 = st.columns(2, gap="large")
    with col3:
        stat_card([
            ("Pipeline file",  f"{pipeline_kb:.1f} KB"),
            ("Model file",     f"{model_kb:.1f} KB"),
            ("Execution time", f"{pm.execution_time or '—'} seconds"),
        ])
    with col4:
        stat_card([("Feature names", ", ".join(pm.feature_cols))])

    df = _train_df()
    if df is not None:
        section("Missing Values in Raw Data")
        missing = df.isnull().sum()
        pct = (missing / len(df) * 100).round(1)
        mv_df = pd.DataFrame({"Column": missing.index, "Missing": missing.values, "Percentage (%)": pct.values})
        mv_df = mv_df[mv_df["Missing"] > 0].reset_index(drop=True)
        if len(mv_df) > 0:
            _chart("Missing Values by Column", "Percentage of null values before preprocessing")
            fig = go.Figure(go.Bar(
                x=mv_df["Column"], y=mv_df["Percentage (%)"],
                marker=dict(color=c["red"], line_width=0),
                text=[f"{p:.1f}%" for p in mv_df["Percentage (%)"]],
                textposition="outside", textfont=dict(size=10, color=c["text2"]),
            ))
            lmv = _pl(270)
            lmv["yaxis"]["title"] = "Missing (%)"
            fig.update_layout(**lmv)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            _chart_end()
        else:
            st.success("No missing values in dataset.")


def page_reports(pm):
    c = _c()
    page_header("reports", "Export Reports", "Generate PDF reports and save SHAP analysis plots.", "reports")

    section("PDF Reports")
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown(f"""
        <div class="report-card">
            <div class="rc2-title">Model Evaluation Report</div>
            <div class="rc2-sub">Includes best model metrics, accuracy scores, precision, recall, F1, ROC AUC,
            and the full model comparison table.</div>
        """, unsafe_allow_html=True)
        eval_path = "outputs/model_evaluation_report.pdf"
        if os.path.isfile(eval_path):
            with open(eval_path, "rb") as f:
                st.download_button("Download Evaluation PDF", data=f.read(),
                                   file_name="model_evaluation_report.pdf",
                                   mime="application/pdf", use_container_width=True)
            if st.button("Regenerate Report", key="btn_eval_regen", use_container_width=True):
                try:
                    reporter = ReportGenerator()
                    reporter.generate_evaluation_report(pm.best_model_name, pm.metrics, pm.comparison_table)
                    st.rerun()
                except Exception as e:
                    st.error(f"Generation failed: {e}")
        else:
            if st.button("Generate Evaluation Report", key="btn_eval_gen", use_container_width=True):
                try:
                    reporter = ReportGenerator()
                    reporter.generate_evaluation_report(pm.best_model_name, pm.metrics, pm.comparison_table)
                    st.rerun()
                except Exception as e:
                    st.error(f"Generation failed: {e}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="report-card">
            <div class="rc2-title">Prediction Summary Report</div>
            <div class="rc2-sub">Includes survival statistics and sample predictions from
            <code>outputs/submission.csv</code>. Run CLI or batch prediction first to generate the submission file.</div>
        """, unsafe_allow_html=True)
        pred_path = "outputs/prediction_report.pdf"
        if os.path.isfile(pred_path):
            with open(pred_path, "rb") as f:
                st.download_button("Download Prediction PDF", data=f.read(),
                                   file_name="prediction_report.pdf",
                                   mime="application/pdf", use_container_width=True)
            if st.button("Regenerate Report", key="btn_pred_regen", use_container_width=True):
                try:
                    sub_df = pd.read_csv("outputs/submission.csv")
                    reporter = ReportGenerator()
                    reporter.generate_prediction_report(sub_df, pm.best_model_name, pm.metrics)
                    st.rerun()
                except Exception as e:
                    st.error(f"Generation failed: {e}")
        else:
            if os.path.isfile("outputs/submission.csv"):
                if st.button("Generate Prediction Report", key="btn_pred_gen", use_container_width=True):
                    try:
                        sub_df = pd.read_csv("outputs/submission.csv")
                        reporter = ReportGenerator()
                        reporter.generate_prediction_report(sub_df, pm.best_model_name, pm.metrics)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Generation failed: {e}")
            else:
                st.info("submission.csv not found. Run CLI or batch prediction first.")
        st.markdown("</div>", unsafe_allow_html=True)

    section("SHAP Analysis Plots")
    st.markdown(f"<p style='font-size:13px;color:{c['text2']};margin-bottom:1rem;'>Generates summary, waterfall, and feature importance plots using SHAP values from the validation set.</p>", unsafe_allow_html=True)

    if pm.X_val is None:
        st.info("Validation data not available. Retrain the pipeline.")
        return

    _, sb, _ = st.columns([3,2,3])
    with sb:
        if st.button("Generate SHAP Plots", key="btn_shap", use_container_width=True):
            try:
                explainer = build_shap_explainer(pm)
                X_s = pm.X_val[:min(100,len(pm.X_val))]
                with st.spinner("Generating SHAP plots..."):
                    explainer.plot_summary(X_s)
                    explainer.plot_waterfall(X_s[:10])
                    explainer.plot_feature_importance(X_s)
                st.success("SHAP plots saved to outputs/")
                logger.info("SHAP plots generated.")
                for fname, label in [("summary_plot.png","Summary Plot"),
                                     ("waterfall_plot.png","Waterfall"),
                                     ("feature_importance_shap.png","SHAP Importance")]:
                    path = f"outputs/{fname}"
                    if os.path.isfile(path):
                        st.markdown(f"<p style='font-size:12px;color:{c['text2']};margin:1rem 0 4px;font-weight:600'>{label}</p>", unsafe_allow_html=True)
                        st.image(path, use_column_width=True)
            except Exception as e:
                st.error(f"SHAP plot generation failed: {e}")
                logger.error(f"SHAP error: {e}")


def show_dataset_error():
    c = _c()
    st.markdown(f"""
    <div style="max-width:560px;margin:5rem auto;padding:2.5rem;background:{c['card']};
         border:1px solid {c['border']};border-radius:16px;text-align:center;">
        <div style="width:50px;height:50px;border-radius:12px;background:{c['red_s']};
             border:1px solid {c['red_b']};display:flex;align-items:center;
             justify-content:center;margin:0 auto 1.25rem;color:{c['red']};">
            {ICONS['database']}
        </div>
        <div style="font-size:18px;font-weight:700;color:{c['text']};margin-bottom:6px;letter-spacing:-0.02em;">Dataset Not Found</div>
        <div style="font-size:13.5px;color:{c['text2']};margin-bottom:1.5rem;line-height:1.6;">
            Download the official Kaggle Titanic dataset and place both files in <code>data/</code>.
        </div>
        <div style="background:{c['card2']};border:1px solid {c['border']};border-radius:10px;
             padding:14px 18px;text-align:left;margin-bottom:1.25rem;">
            <div style="font-size:10.5px;color:{c['text3']};font-weight:600;letter-spacing:0.07em;text-transform:uppercase;margin-bottom:5px;">Download from</div>
            <div style="font-size:13px;color:{c['accent']};font-weight:500;margin-bottom:12px;">https://www.kaggle.com/competitions/titanic/data</div>
            <div style="font-size:10.5px;color:{c['text3']};font-weight:600;letter-spacing:0.07em;text-transform:uppercase;margin-bottom:5px;">Expected files</div>
            <code style="font-size:12px;color:{c['text2']};">data/train.csv &nbsp; data/test.csv</code>
        </div>
        <div style="font-size:12px;color:{c['text3']};margin-bottom:5px;">Then train the model:</div>
        <code style="font-size:13px;color:{c['text2']};">python app.py</code>
    </div>
    """, unsafe_allow_html=True)


def main():
    inject_css()

    with st.spinner("Initializing system and loading machine learning model..."):
        pm, pm_status = load_pipeline()

    current_page = render_sidebar(pm_status, pm)
    render_topbar(current_page, pm_status, pm)

    if pm_status == "dataset_missing":
        show_dataset_error()
        return

    if pm is None:
        st.error("Pipeline unavailable. Check the terminal for error details.")
        return

    dispatch = {
        "home":        page_home,
        "analytics":   page_analytics,
        "predict":     page_predict,
        "batch":       page_batch,
        "leaderboard": page_leaderboard,
        "tuning":      page_tuning,
        "evaluation":  page_evaluation,
        "features":    page_features,
        "statistics":  page_statistics,
        "reports":     page_reports,
    }

    handler = dispatch.get(current_page)
    if handler:
        handler(pm)


if __name__ == "__main__":
    main()
