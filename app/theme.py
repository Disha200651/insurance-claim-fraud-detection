"""ClaimGuard SIU light theme and reusable UI primitives."""
from __future__ import annotations

import streamlit as st

APP_NAME = "ClaimGuard SIU"
APP_TAGLINE = "Insurance Claim Fraud Review"

PALETTE = {
    "canvas": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#1E293B",
    "muted": "#64748B",
    "amber": "#D97706",
    "teal": "#0D9488",
    "coral": "#DC2626",
    "navy": "#0F172A",
}

_CSS = """
<style>
:root {
  --cs-canvas: #F8FAFC;
  --cs-card: #FFFFFF;
  --cs-border: #E2E8F0;
  --cs-text: #1E293B;
  --cs-muted: #64748B;
  --cs-amber: #D97706;
  --cs-teal: #0D9488;
  --cs-coral: #DC2626;
  --cs-navy: #0F172A;
}
html, body, .stApp { background-color: #F8FAFC; color: #1E293B; }
.stApp { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
.block-container { padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1400px; }
header[data-testid="stHeader"] { background: transparent; }
div[data-testid="stDecoration"], footer { display: none !important; }

/* Keep the sidebar open/close control prominent and always usable */
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"] {
  background: #FFFFFF !important; border: 1px solid #E2E8F0 !important;
  border-radius: 10px !important; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
  margin: 6px; z-index: 999990;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button,
[data-testid="stExpandSidebarButton"] button {
  color: #0F766E !important;
}
[data-testid="stSidebarHeader"] button { color: #475569 !important; }
.cs-menu-hint {
  display: inline-flex; align-items: center; gap: 7px;
  margin-top: 12px; font-size: 0.80rem; font-weight: 600; color: #0F766E;
  background: #FFFFFF; border: 1px solid #CCFBF1; border-radius: 999px;
  padding: 5px 12px;
}

/* ---------- Sidebar (app shell) ---------- */
section[data-testid="stSidebar"] {
  background: #FFFFFF;
  border-right: 1px solid #E2E8F0;
  box-shadow: 6px 0 28px rgba(15, 23, 42, 0.06);
}
section[data-testid="stSidebar"] > div { padding-top: 0.4rem; }
section[data-testid="stSidebar"] .block-container { padding-top: 0.4rem; }

.cs-side-brand {
  display: flex; align-items: center; gap: 13px;
  padding: 16px 6px 18px 6px; margin-bottom: 4px;
  border-bottom: 1px solid #E2E8F0;
}
.cs-side-logo {
  width: 46px; height: 46px; border-radius: 12px; flex: 0 0 46px;
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #0F766E 0%, #0D9488 55%, #14B8A6 100%);
  box-shadow: 0 6px 14px rgba(13, 148, 136, 0.28);
}
.cs-side-logo svg { width: 26px; height: 26px; display: block; }
.cs-side-name { font-size: 1.16rem; font-weight: 800; color: #0F172A; line-height: 1.15; letter-spacing: -0.01em; }
.cs-side-tag { font-size: 0.76rem; color: #64748B; margin-top: 3px; letter-spacing: 0.01em; }

.cs-nav-label {
  font-size: 0.68rem; font-weight: 800; letter-spacing: 0.11em;
  text-transform: uppercase; color: #94A3B8;
  margin: 18px 4px 8px 4px;
}

/* Sidebar navigation (Streamlit 1.68 radio DOM) */
.st-key-cs_nav [data-testid="stRadioGroup"] { gap: 4px; }
.st-key-cs_nav [data-testid="stRadioOption"] {
  display: flex; align-items: center; width: 100%;
  padding: 11px 14px; margin: 0;
  border-radius: 10px; border: 1px solid transparent;
  background: transparent; cursor: pointer; position: relative;
  transition: background 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}
.st-key-cs_nav [data-testid="stRadioOption"] > div {
  display: flex; align-items: center; width: 100%;
}
.st-key-cs_nav [data-testid="stRadioOption"] > div > div:first-child {
  display: none !important;
}
.st-key-cs_nav [data-testid="stRadioOption"] p {
  font-size: 0.95rem !important; font-weight: 600 !important;
  color: #334155 !important; margin: 0 !important; letter-spacing: 0.005em;
}
.st-key-cs_nav [data-testid="stRadioOption"]:hover {
  background: #F1F5F9;
}
.st-key-cs_nav [data-testid="stRadioOption"]:has(input:checked),
.st-key-cs_nav [data-testid="stRadioOption"][aria-checked="true"] {
  background: #F0FDFA; border-color: #99F6E4;
  box-shadow: inset 3px 0 0 #0D9488;
}
.st-key-cs_nav [data-testid="stRadioOption"]:has(input:checked) p,
.st-key-cs_nav [data-testid="stRadioOption"][aria-checked="true"] p {
  color: #0F766E !important; font-weight: 700 !important;
}

.cs-side-foot {
  background: #FFFBEB; border: 1px solid #FDE68A; border-left: 3px solid #D97706;
  border-radius: 10px; padding: 12px 14px; font-size: 0.81rem; color: #78350F;
  line-height: 1.5; margin-top: 10px;
}
.cs-side-meta { font-size: 0.74rem; color: #94A3B8; margin-top: 10px; line-height: 1.55; }

/* Sidebar settings widgets */
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p {
  font-size: 0.88rem !important; font-weight: 500 !important; color: #334155 !important;
}
section[data-testid="stSidebar"] .st-key-cs_nav [data-testid="stRadioOption"] p {
  font-size: 0.95rem !important; font-weight: 600 !important; color: #334155 !important;
}
section[data-testid="stSidebar"] .st-key-cs_nav [data-testid="stRadioOption"]:has(input:checked) p,
section[data-testid="stSidebar"] .st-key-cs_nav [data-testid="stRadioOption"][data-selected="true"] p {
  color: #0F766E !important; font-weight: 700 !important;
}
.st-key-cs_nav [data-testid="stRadioOption"][data-selected="true"] {
  background: #F0FDFA; border-color: #99F6E4;
  box-shadow: inset 3px 0 0 #0D9488;
}
section[data-testid="stSidebar"] .stSelectbox label p,
section[data-testid="stSidebar"] .stSlider label p {
  font-size: 0.82rem !important; font-weight: 600 !important; color: #334155 !important;
}
section[data-testid="stSidebar"] .stSlider { padding-bottom: 4px; }
section[data-testid="stSidebar"] hr { margin: 14px 0 6px 0; border-color: #E2E8F0; }

/* ---------- Top bar / page header ---------- */
.cs-header {
  display: flex; align-items: center; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px;
  padding: 14px 18px; margin-bottom: 14px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.cs-header > div:last-child { margin-left: auto; justify-content: flex-end; }
.cs-brand { display: flex; align-items: center; gap: 13px; min-width: 0; }
.cs-brand > div { min-width: 0; }
.cs-logo {
  width: 42px; height: 42px; border-radius: 12px; display: flex;
  align-items: center; justify-content: center; font-size: 21px;
  background: linear-gradient(135deg, #0D9488 0%, #14B8A6 100%);
  color: #FFFFFF; box-shadow: 0 4px 10px rgba(13, 148, 136, 0.25);
}
.cs-eyebrow {
  font-size: 0.66rem; font-weight: 800; letter-spacing: 0.08em;
  text-transform: uppercase; color: #0D9488; margin-bottom: 2px;
}
.cs-title { font-size: 1.3rem; font-weight: 800; color: #0F172A; margin: 0; line-height: 1.2; }
.cs-subtitle { font-size: 0.85rem; color: #64748B; margin: 3px 0 0 0; }
.cs-pill {
  display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
  font-size: 0.70rem; font-weight: 600; padding: 5px 9px; border-radius: 999px;
  border: 1px solid #E2E8F0; background: #F8FAFC; color: #334155;
}
.cs-pill.amber { background: #FEF3C7; border-color: #FDE68A; color: #92400E; }
.cs-pill.teal { background: #CCFBF1; border-color: #99F6E4; color: #115E59; }
.cs-pill.coral { background: #FEE2E2; border-color: #FECACA; color: #991B1B; }

/* ---------- Advisory banner ---------- */
.advisory-banner {
  display: flex; align-items: flex-start; gap: 10px;
  background: #FFFBEB; border: 1px solid #FDE68A; border-left: 4px solid #D97706;
  color: #78350F; padding: 10px 14px; border-radius: 10px;
  margin-bottom: 14px; font-size: 0.86rem; line-height: 1.45;
}
.cs-warn-mark {
  flex: 0 0 20px; width: 20px; height: 20px; border-radius: 999px;
  display: inline-flex; align-items: center; justify-content: center;
  background: #D97706; color: #FFFFFF; font-weight: 800; font-size: 0.78rem;
  margin-top: 1px;
}
.cs-dot {
  display: inline-block; width: 8px; height: 8px; border-radius: 999px;
  margin-right: 4px; flex: 0 0 8px; background: #94A3B8;
}
.cs-dot.high { background: #DC2626; }
.cs-dot.moderate { background: #D97706; }
.cs-dot.routine { background: #0D9488; }

/* ---------- Cards / metrics ---------- */
div[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
  padding: 13px 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  border-top: 3px solid #0D9488;
}
div[data-testid="stMetric"] label p { color: #64748B !important; font-size: 0.76rem !important; font-weight: 700; }
div[data-testid="stMetricValue"] { color: #0F172A; font-weight: 800; font-size: 1.55rem; }

.cs-card {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
  padding: 16px 18px; margin-bottom: 12px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.cs-card-title {
  display: flex; align-items: center; gap: 8px;
  font-size: 0.95rem; font-weight: 700; color: #0F172A; margin-bottom: 10px;
}
.cs-section-title { font-size: 1.0rem; font-weight: 800; color: #0F172A; margin: 6px 0 6px 0; }
.cs-muted { color: #64748B; font-size: 0.84rem; }

/* ---------- Overview hero & workflow ---------- */
.cs-hero {
  background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
  border: 1px solid #CCFBF1; border-radius: 16px;
  padding: 20px 22px; margin-bottom: 14px;
}
.cs-hero-kicker {
  font-size: 0.70rem; font-weight: 800; letter-spacing: 0.09em;
  text-transform: uppercase; color: #0D9488; margin-bottom: 4px;
}
.cs-hero-title { font-size: 1.45rem; font-weight: 800; color: #0F172A; margin: 0 0 4px 0; line-height: 1.25; }
.cs-hero-text { font-size: 0.90rem; color: #475569; margin: 0; max-width: 780px; line-height: 1.5; }

.cs-steps {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px; margin-top: 16px;
}
.cs-step {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
  padding: 12px 13px; display: flex; gap: 10px; align-items: flex-start;
}
.cs-step-num {
  width: 24px; height: 24px; flex: 0 0 24px; border-radius: 8px;
  background: #CCFBF1; color: #0F766E; font-weight: 800; font-size: 0.78rem;
  display: flex; align-items: center; justify-content: center;
}
.cs-step-title { font-size: 0.86rem; font-weight: 700; color: #0F172A; line-height: 1.2; }
.cs-step-desc { font-size: 0.76rem; color: #64748B; margin-top: 3px; line-height: 1.35; }

.cs-guide-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
  gap: 10px;
}
.cs-guide-card {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
  padding: 12px 14px; min-height: 82px;
}
.cs-guide-head { display: flex; align-items: center; gap: 8px; font-weight: 700; color: #0F172A; font-size: 0.88rem; }
.cs-guide-desc { font-size: 0.77rem; color: #64748B; margin-top: 4px; line-height: 1.4; }

.cs-band-row {
  display: grid; grid-template-columns: 150px 1fr 74px; align-items: center;
  gap: 10px; margin-bottom: 10px; font-size: 0.82rem;
}
.cs-band-track { background: #F1F5F9; border-radius: 999px; height: 10px; overflow: hidden; }
.cs-band-fill { height: 10px; border-radius: 999px; }
.cs-band-name { font-weight: 600; color: #334155; }
.cs-band-count { text-align: right; color: #64748B; font-variant-numeric: tabular-nums; }

/* ---------- Badges ---------- */
.cs-badge {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: 0.74rem; font-weight: 700; padding: 3px 9px; border-radius: 999px;
  letter-spacing: 0.01em; white-space: nowrap;
}
.cs-badge.high, .cs-badge.alert { background: #FEE2E2; color: #991B1B; }
.cs-badge.moderate, .cs-badge.warn { background: #FEF3C7; color: #92400E; }
.cs-badge.routine, .cs-badge.ok { background: #CCFBF1; color: #115E59; }
.cs-badge.info { background: #E0F2FE; color: #075985; }
.cs-badge.neutral { background: #F1F5F9; color: #334155; }

/* ---------- Dossier grid ---------- */
.cs-dossier-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 10px;
}
.cs-dossier-item {
  background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
  padding: 9px 11px; min-height: 58px;
}
.cs-dossier-label {
  font-size: 0.70rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.04em; color: #64748B; margin-bottom: 3px;
}
.cs-dossier-value { font-size: 0.90rem; font-weight: 600; color: #0F172A; word-break: break-word; }
.cs-dossier-group {
  font-size: 0.78rem; font-weight: 700; color: #0D9488;
  text-transform: uppercase; letter-spacing: 0.05em;
  margin: 12px 0 6px 0; padding-bottom: 4px; border-bottom: 1px dashed #E2E8F0;
}
.cs-finding {
  display: flex; align-items: flex-start; gap: 10px;
  padding: 9px 12px; border: 1px solid #E2E8F0; border-radius: 10px;
  margin-bottom: 7px; background: #FFFFFF;
}
.cs-finding .detail { color: #334155; font-size: 0.86rem; flex: 1; }
.cs-finding .name { font-weight: 700; color: #0F172A; }

/* ---------- Tabs (nested only) ---------- */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px; background: #FFFFFF; border: 1px solid #E2E8F0;
  border-radius: 12px; padding: 5px 6px; flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
  height: 34px; padding: 0 12px; border-radius: 8px;
  color: #475569; font-weight: 600; font-size: 0.84rem;
}
.stTabs [aria-selected="true"] { background: #F0FDFA !important; color: #0F766E !important; }
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ---------- Sidebar settings widgets ---------- */
section[data-testid="stSidebar"] .stSelectbox label p,
section[data-testid="stSidebar"] .stSlider label p,
section[data-testid="stSidebar"] .stRadio label p { color: #334155; font-weight: 600; font-size: 0.80rem; }

/* ---------- Inputs ---------- */
.stTextInput input, .stNumberInput input, .stTextArea textarea, .stSelectbox > div > div {
  border-radius: 9px !important;
}
div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
  border-radius: 9px; font-weight: 600; border: 1px solid #E2E8F0;
}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primaryFormSubmit"] {
  background: #0D9488; border-color: #0D9488; color: #FFFFFF;
}
div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {
  background: #0F766E; border-color: #0F766E;
}

/* ---------- Triage Queue cards ---------- */
.cs-legend {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px; margin-bottom: 12px;
}
.cs-legend-item {
  background: #FFFFFF; border: 1px solid #E2E8F0;
  border-left: 4px solid #94A3B8; border-radius: 10px;
  padding: 10px 12px;
}
.cs-legend-item.high { background: #FEF2F2; border-left-color: #DC2626; }
.cs-legend-item.moderate { background: #FFFBEB; border-left-color: #D97706; }
.cs-legend-item.routine { background: #F0FDFA; border-left-color: #0D9488; }
.cs-legend-head { display: flex; align-items: center; gap: 7px; font-size: 0.84rem; font-weight: 700; color: #0F172A; }
.cs-legend-name { flex: 1; }
.cs-legend-count { font-size: 0.84rem; font-weight: 800; color: #334155; font-variant-numeric: tabular-nums; }
.cs-legend-desc { font-size: 0.75rem; color: #64748B; margin-top: 4px; line-height: 1.35; }

[class*="st-key-qcard_"] {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 5px solid #CBD5E1;
  border-radius: 14px; padding: 14px 16px 12px 16px; margin-bottom: 10px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
[class*="st-key-qcard_"]:has(.cs-badge.high) { border-left-color: #DC2626; }
[class*="st-key-qcard_"]:has(.cs-badge.moderate) { border-left-color: #D97706; }
[class*="st-key-qcard_"]:has(.cs-badge.routine) { border-left-color: #0D9488; }
.cs-qhead { display: flex; align-items: baseline; gap: 8px; }
.cs-qrank { font-size: 0.72rem; font-weight: 800; color: #94A3B8; }
.cs-qid { font-size: 1.0rem; font-weight: 800; color: #0F172A; letter-spacing: 0.01em; }
.cs-qscore-row { display: flex; align-items: baseline; gap: 6px; margin-top: 4px; }
.cs-qscore { font-size: 1.7rem; font-weight: 800; color: #0F172A; line-height: 1.1; }
.cs-qscore-den { font-size: 0.70rem; color: #64748B; }
.cs-meter { position: relative; height: 10px; background: #F1F5F9; border-radius: 999px; margin-top: 8px; }
.cs-meter-fill { height: 10px; border-radius: 999px; }
.cs-meter-fill.high { background: linear-gradient(90deg, #F87171, #DC2626); }
.cs-meter-fill.moderate { background: linear-gradient(90deg, #FBBF24, #D97706); }
.cs-meter-fill.routine { background: linear-gradient(90deg, #2DD4BF, #0D9488); }
.cs-meter-thresh {
  position: absolute; top: -4px; width: 2px; height: 18px;
  background: #0F172A; border-radius: 1px;
}
.cs-meter-note { font-size: 0.68rem; color: #64748B; margin-top: 6px; line-height: 1.35; }
.cs-qwhy-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
.cs-qstate { font-size: 0.78rem; font-weight: 600; color: #475569; }
.cs-qwhy-title {
  font-size: 0.68rem; font-weight: 800; letter-spacing: 0.07em;
  text-transform: uppercase; color: #64748B; margin-bottom: 6px;
}
.cs-reason {
  display: grid; grid-template-columns: minmax(0, 1fr) 96px;
  gap: 10px; align-items: center; margin-bottom: 5px;
}
.cs-reason-text { font-size: 0.87rem; font-weight: 600; color: #0F172A; }
.cs-reason-bar { background: #F1F5F9; border-radius: 999px; height: 6px; overflow: hidden; }
.cs-reason-bar > span { display: block; height: 6px; background: #DC2626; border-radius: 999px; }
.cs-qnone { font-size: 0.84rem; color: #64748B; margin-bottom: 6px; }
.cs-facts { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.cs-fact {
  font-size: 0.72rem; color: #334155; background: #F8FAFC;
  border: 1px solid #E2E8F0; border-radius: 999px; padding: 3px 9px;
}
.cs-fact b { color: #64748B; font-weight: 700; margin-right: 5px; }

/* ---------- Dataframes / expanders ---------- */
div[data-testid="stDataFrame"] { border: 1px solid #E2E8F0; border-radius: 12px; overflow: hidden; }
div[data-testid="stExpander"] {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
}

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .cs-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 760px) {
  .cs-header { padding: 14px 16px; }
  .cs-title { font-size: 1.1rem; }
  .cs-steps { grid-template-columns: 1fr; }
  .cs-dossier-grid { grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); }
}
</style>
"""


def inject_theme() -> None:
    """Apply the ClaimGuard SIU light theme CSS."""
    st.markdown(_CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Render the branded sidebar header block."""
    st.sidebar.markdown(
        """
        <div class="cs-side-brand">
          <div class="cs-side-logo">
            <svg viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M12 3l7 3v6c0 4.4-3 7.7-7 9-4-1.3-7-4.6-7-9V6l7-3z"/>
              <path d="M9 12l2 2 4-4"/>
            </svg>
          </div>
          <div>
            <div class="cs-side-name">ClaimGuard SIU</div>
            <div class="cs-side-tag">Insurance Claim Fraud Review</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(
    title: str,
    subtitle: str,
    pills: list[tuple[str, str]] | None = None,
    eyebrow: str = "ClaimGuard SIU · Insurance Claim Fraud Review",
) -> None:
    """Render the top page header card."""
    pill_html = ""
    for text, kind in pills or []:
        cls = f"cs-pill {kind}" if kind else "cs-pill"
        pill_html += f'<span class="{cls}">{text}</span>'
    st.markdown(
        f"""
        <div class="cs-header">
          <div class="cs-brand">
            <div>
              <div class="cs-eyebrow">{eyebrow}</div>
              <h1 class="cs-title">{title}</h1>
              <p class="cs-subtitle">{subtitle}</p>
            </div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">{pill_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def advisory_banner(text: str) -> None:
    """Render the amber human-in-the-loop advisory banner."""
    st.markdown(
        f'<div class="advisory-banner"><span class="cs-warn-mark">!</span><span>{text}</span></div>',
        unsafe_allow_html=True,
    )


def badge(text: str, kind: str = "neutral") -> str:
    """Return an HTML badge span; kind in high|moderate|routine|warn|ok|alert|info|neutral."""
    return f'<span class="cs-badge {kind}">{text}</span>'


def band_badge(band: str) -> str:
    """Badge for a triage priority band."""
    kind = {
        "High Priority Review": "high",
        "Moderate": "moderate",
        "Routine": "routine",
    }.get(band, "neutral")
    dot = {"High Priority Review": "high", "Moderate": "moderate", "Routine": "routine"}.get(band, "neutral")
    return badge(f'<span class="cs-dot {dot}"></span>{band}', kind)


def section_title(text: str) -> None:
    st.markdown(f'<div class="cs-section-title">{text}</div>', unsafe_allow_html=True)
