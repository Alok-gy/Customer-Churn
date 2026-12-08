"""Streamlit UI: Customer Retention Analytics Hub (ML + TensorFlow ANN)."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import ENSEMBLE_NAME, METRICS_CSV_PATH, MODELS_DIR, PREPROCESSOR_PATH, RAW_DATA_PATH, REPORTS_DIR
from src.ensemble import combine_probabilities, load_ensemble_config
from src.explain import compute_customer_shap
from src.inference import load_all_models, predict_positive_proba
from src.preprocess import prepare_inference_frame
from src.retention import (
    add_revenue_at_risk_columns,
    calculate_revenue_at_risk,
    simulate_what_if_offers,
)

st.set_page_config(
    page_title="Customer Retention Analytics Hub",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTES = {
    "Dark": {
        "app_bg": (
            "radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.14), transparent 35%), "
            "radial-gradient(circle at 85% 15%, rgba(168, 85, 247, 0.14), transparent 35%), "
            "linear-gradient(180deg, #070b14 0%, #0b1120 55%, #090d16 100%)"
        ),
        "sidebar_bg": "#0b1120",
        "hero_bg": "linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.72))",
        "hero_border": "rgba(56, 189, 248, 0.28)",
        "card_bg": "rgba(15, 23, 42, 0.78)",
        "model_card_bg": "rgba(17, 24, 39, 0.85)",
        "subcard_bg": "rgba(30, 41, 59, 0.55)",
        "border": "rgba(148, 163, 184, 0.18)",
        "text_primary": "#f8fafc",
        "text_body": "#e2e8f0",
        "text_muted": "#94a3b8",
        "accent": "#38bdf8",
        "accent_risk": "#fda4af",
        "action_bg": "rgba(56, 189, 248, 0.10)",
        "gauge_track": "rgba(148, 163, 184, 0.22)",
        "bar_track": "rgba(148, 163, 184, 0.18)",
        "widget_bg": "#111827",
        "widget_border": "rgba(148, 163, 184, 0.26)",
        "shadow": "0 18px 40px rgba(0, 0, 0, 0.35)",
        "pill_high_bg": "rgba(244, 63, 94, 0.18)",
        "pill_high_fg": "#fda4af",
        "pill_high_bd": "rgba(244, 63, 94, 0.45)",
        "pill_med_bg": "rgba(245, 158, 11, 0.18)",
        "pill_med_fg": "#fcd34d",
        "pill_med_bd": "rgba(245, 158, 11, 0.45)",
        "pill_low_bg": "rgba(16, 185, 129, 0.18)",
        "pill_low_fg": "#6ee7b7",
        "pill_low_bd": "rgba(16, 185, 129, 0.45)",
    },
    "Light": {
        "app_bg": (
            "radial-gradient(circle at 12% 8%, rgba(14, 165, 233, 0.10), transparent 36%), "
            "radial-gradient(circle at 88% 12%, rgba(99, 102, 241, 0.08), transparent 36%), "
            "linear-gradient(180deg, #f8fafc 0%, #f1f5f9 60%, #e2e8f0 100%)"
        ),
        "sidebar_bg": "#ffffff",
        "hero_bg": "linear-gradient(135deg, #ffffff 0%, #eff6ff 100%)",
        "hero_border": "rgba(2, 132, 199, 0.26)",
        "card_bg": "rgba(255, 255, 255, 0.94)",
        "model_card_bg": "#ffffff",
        "subcard_bg": "#f8fafc",
        "border": "rgba(15, 23, 42, 0.12)",
        "text_primary": "#0f172a",
        "text_body": "#1e293b",
        "text_muted": "#475569",
        "accent": "#0284c7",
        "accent_risk": "#be123c",
        "action_bg": "rgba(2, 132, 199, 0.08)",
        "gauge_track": "rgba(15, 23, 42, 0.12)",
        "bar_track": "rgba(15, 23, 42, 0.10)",
        "widget_bg": "#ffffff",
        "widget_border": "rgba(15, 23, 42, 0.18)",
        "shadow": "0 12px 28px rgba(15, 23, 42, 0.08)",
        "pill_high_bg": "rgba(225, 29, 72, 0.12)",
        "pill_high_fg": "#be123c",
        "pill_high_bd": "rgba(225, 29, 72, 0.35)",
        "pill_med_bg": "rgba(217, 119, 6, 0.12)",
        "pill_med_fg": "#b45309",
        "pill_med_bd": "rgba(217, 119, 6, 0.35)",
        "pill_low_bg": "rgba(5, 150, 105, 0.12)",
        "pill_low_fg": "#047857",
        "pill_low_bd": "rgba(5, 150, 105, 0.35)",
    },
}


def build_theme_css(pal: dict[str, str]) -> str:
    """Build full Light/Dark CSS overriding both custom cards and native widgets."""
    return f"""
<style>
html, body {{
    font-family: 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
}}

span[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-icons {{
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
}}

.stApp {{
    background: {pal['app_bg']} !important;
    color: {pal['text_primary']} !important;
}}

.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p {{
    color: {pal['text_primary']};
}}

[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"] p {{
    color: {pal['text_muted']} !important;
}}

[data-testid="stMetricValue"] {{
    color: {pal['text_primary']} !important;
}}

section[data-testid="stSidebar"] {{
    background: {pal['sidebar_bg']} !important;
    border-right: 1px solid {pal['border']} !important;
}}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h2 {{
    color: {pal['text_body']} !important;
}}

div[data-testid="stExpander"] {{
    background: {pal['card_bg']};
    border: 1px solid {pal['border']};
    border-radius: 12px;
}}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li,
input[type="number"],
input[type="text"] {{
    background-color: {pal['widget_bg']} !important;
    color: {pal['text_primary']} !important;
    border-color: {pal['widget_border']} !important;
}}

.hero-banner {{
    background: {pal['hero_bg']};
    border: 1px solid {pal['hero_border']};
    border-radius: 18px;
    padding: 1.4rem 1.75rem;
    margin-bottom: 1.25rem;
    box-shadow: {pal['shadow']};
}}

.hero-kicker {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {pal['accent']};
    margin-bottom: 0.35rem;
}}

.hero-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    color: {pal['text_primary']};
    margin: 0;
}}

.hero-sub {{
    color: {pal['text_muted']};
    font-size: 0.95rem;
    margin-top: 0.35rem;
}}

.glass-card {{
    background: {pal['card_bg']};
    border: 1px solid {pal['border']};
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: {pal['shadow']};
}}

.model-card {{
    background: {pal['model_card_bg']};
    border: 1px solid {pal['border']};
    border-radius: 14px;
    padding: 1rem 1.1rem;
    height: 100%;
    box-shadow: {pal['shadow']};
}}

.model-name {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {pal['text_muted']};
}}

.model-prob {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    margin: 0.2rem 0 0.45rem 0;
}}

.pill {{
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}}

.pill-high {{
    background: {pal['pill_high_bg']};
    color: {pal['pill_high_fg']};
    border: 1px solid {pal['pill_high_bd']};
}}

.pill-med {{
    background: {pal['pill_med_bg']};
    color: {pal['pill_med_fg']};
    border: 1px solid {pal['pill_med_bd']};
}}

.pill-low {{
    background: {pal['pill_low_bg']};
    color: {pal['pill_low_fg']};
    border: 1px solid {pal['pill_low_bd']};
}}

.bar-track {{
    width: 100%;
    height: 8px;
    background: {pal['bar_track']};
    border-radius: 999px;
    overflow: hidden;
    margin: 0.55rem 0 0.35rem 0;
}}

.bar-fill {{
    height: 100%;
    border-radius: 999px;
}}

.action-item {{
    border-left: 3px solid {pal['accent']};
    background: {pal['action_bg']};
    padding: 0.65rem 0.9rem;
    border-radius: 0 10px 10px 0;
    margin-bottom: 0.55rem;
    font-size: 0.9rem;
    color: {pal['text_body']};
}}
</style>
"""

PRESETS = {
    "High-Risk New Fiber Customer": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0,
    },
    "Mid-Tenure At-Risk Customer": {
        "gender": "Male",
        "SeniorCitizen": 1,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 18,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 64.0,
        "TotalCharges": 1152.0,
    },
    "Loyal Two-Year Customer": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 58,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 72.5,
        "TotalCharges": 4205.0,
    },
}


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    models = load_all_models()
    thresholds_path = MODELS_DIR / "optimal_thresholds.json"
    thresholds = {}
    if thresholds_path.exists():
        with open(thresholds_path, encoding="utf-8") as f:
            thresholds = json.load(f)
    ensemble_cfg = load_ensemble_config()
    tuning_path = MODELS_DIR / "tuning_summary.json"
    f2_thresholds = {}
    if tuning_path.exists():
        with open(tuning_path, encoding="utf-8") as f:
            f2_thresholds = json.load(f).get("high_recall_f2_thresholds", {})
    return preprocessor, models, thresholds, f2_thresholds, ensemble_cfg


def classify_risk(prob: float, threshold: float) -> tuple[str, str, str]:
    if prob >= max(threshold, 0.65):
        return "High Risk", "pill-high", "#f43f5e"
    if prob >= threshold:
        return "Elevated Risk", "pill-med", "#f59e0b"
    return "Low Risk", "pill-low", "#10b981"


def _render_html(html: str) -> None:
    """Render clean HTML via st.markdown without Markdown code-block indentation bugs."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def build_svg_gauge(prob: float, accent_color: str, tier: str, pal: dict[str, str]) -> str:
    """Render a semi-circular SVG risk gauge for the hero telemetry card."""
    pct = min(max(prob * 100.0, 0.0), 100.0)
    arc_len = 251.2  # pi * 80
    dash_offset = arc_len * (1.0 - pct / 100.0)
    return (
        '<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0.4rem 0;">'
        '<svg width="210" height="126" viewBox="0 0 200 120">'
        f'<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{pal["gauge_track"]}" stroke-width="16" stroke-linecap="round"/>'
        f'<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{accent_color}" stroke-width="16" '
        f'stroke-linecap="round" stroke-dasharray="{arc_len}" stroke-dashoffset="{dash_offset:.1f}"/>'
        f'<text x="100" y="84" text-anchor="middle" fill="{pal["text_primary"]}" font-size="30" font-weight="700" font-family="Space Grotesk, sans-serif">{pct:.1f}%</text>'
        f'<text x="100" y="106" text-anchor="middle" fill="{pal["text_muted"]}" font-size="11" letter-spacing="1.5" font-family="Inter, sans-serif">{tier.upper()}</text>'
        "</svg>"
        "</div>"
    )


def recommend_actions(profile: dict, avg_prob: float) -> list[str]:
    actions: list[str] = []
    if profile["Contract"] == "Month-to-month":
        actions.append("Offer a 12-month or 24-month contract migration incentive (10–15% loyalty discount).")
    if profile["PaymentMethod"] == "Electronic check":
        actions.append("Encourage switching to automatic bank transfer or credit card billing with a one-time bill credit.")
    if profile["InternetService"] == "Fiber optic" and profile["TechSupport"] == "No":
        actions.append("Bundle complimentary Tech Support & Online Security trial for 90 days to reduce early friction.")
    if profile["tenure"] < 12:
        actions.append("Enroll customer in early-lifecycle onboarding check-ins during months 1–12.")
    if not actions and avg_prob >= 0.5:
        actions.append("Schedule proactive retention outreach with personalized plan review.")
    if not actions:
        actions.append("Customer profile is stable — maintain standard loyalty engagement and periodic upsell offers.")
    return actions


def _sync_total_charges(tenure_key: str, monthly_key: str, total_key: str) -> None:
    """Keep Total Charges aligned with Tenure * Monthly Charges when sliders change."""
    tenure_val = st.session_state.get(tenure_key, 0)
    monthly_val = st.session_state.get(monthly_key, 0.0)
    st.session_state[total_key] = float(round(monthly_val * tenure_val, 2))


def sidebar_profile_editor() -> dict:
    """Collect customer profile parameters in the left sidebar with instant presets."""
    st.sidebar.markdown("## Customer Simulator")
    preset_name = st.sidebar.selectbox("Load Quick Profile", list(PRESETS.keys()))
    p = PRESETS[preset_name]

    tenure_key = f"{preset_name}_tenure"
    monthly_key = f"{preset_name}_monthly"
    total_key = f"{preset_name}_total"
    st.session_state.setdefault(total_key, float(p["TotalCharges"]))

    with st.sidebar.expander("Account & Billing", expanded=True):
        tenure = st.slider(
            "Tenure (Months)",
            0,
            72,
            int(p["tenure"]),
            key=tenure_key,
            on_change=_sync_total_charges,
            args=(tenure_key, monthly_key, total_key),
        )
        contract_opts = ["Month-to-month", "One year", "Two year"]
        contract = st.selectbox("Contract", contract_opts, index=contract_opts.index(p["Contract"]), key=f"{preset_name}_contract")
        pay_opts = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        payment_method = st.selectbox("Payment Method", pay_opts, index=pay_opts.index(p["PaymentMethod"]), key=f"{preset_name}_payment")
        paperless = st.radio("Paperless Billing", ["Yes", "No"], index=0 if p["PaperlessBilling"] == "Yes" else 1, horizontal=True, key=f"{preset_name}_paperless")
        monthly_charges = st.slider(
            "Monthly Charges ($)",
            18.0,
            130.0,
            float(p["MonthlyCharges"]),
            step=0.5,
            key=monthly_key,
            on_change=_sync_total_charges,
            args=(tenure_key, monthly_key, total_key),
        )
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=15000.0,
            step=25.0,
            key=total_key,
        )

    with st.sidebar.expander("Internet & Add-On Services", expanded=False):
        inet_opts = ["Fiber optic", "DSL", "No"]
        internet_service = st.selectbox("Internet Service", inet_opts, index=inet_opts.index(p["InternetService"]), key=f"{preset_name}_internet")
        phone_service = st.radio("Phone Service", ["Yes", "No"], index=0 if p["PhoneService"] == "Yes" else 1, horizontal=True, key=f"{preset_name}_phone")
        mult_opts = ["No", "Yes", "No phone service"]
        multiple_lines = st.selectbox("Multiple Lines", mult_opts, index=mult_opts.index(p["MultipleLines"]), key=f"{preset_name}_mult")
        addon_opts = ["No", "Yes", "No internet service"]
        online_security = st.selectbox("Online Security", addon_opts, index=addon_opts.index(p["OnlineSecurity"]), key=f"{preset_name}_sec")
        online_backup = st.selectbox("Online Backup", addon_opts, index=addon_opts.index(p["OnlineBackup"]), key=f"{preset_name}_bkp")
        device_protection = st.selectbox("Device Protection", addon_opts, index=addon_opts.index(p["DeviceProtection"]), key=f"{preset_name}_dev")
        tech_support = st.selectbox("Tech Support", addon_opts, index=addon_opts.index(p["TechSupport"]), key=f"{preset_name}_tech")
        streaming_tv = st.selectbox("Streaming TV", addon_opts, index=addon_opts.index(p["StreamingTV"]), key=f"{preset_name}_tv")
        streaming_movies = st.selectbox("Streaming Movies", addon_opts, index=addon_opts.index(p["StreamingMovies"]), key=f"{preset_name}_mov")

    with st.sidebar.expander("Demographics", expanded=False):
        gender = st.radio("Gender", ["Female", "Male"], index=0 if p["gender"] == "Female" else 1, horizontal=True, key=f"{preset_name}_gender")
        senior = st.toggle("Senior Citizen", value=bool(p["SeniorCitizen"]), key=f"{preset_name}_senior")
        partner = st.radio("Has Partner", ["Yes", "No"], index=0 if p["Partner"] == "Yes" else 1, horizontal=True, key=f"{preset_name}_partner")
        dependents = st.radio("Has Dependents", ["No", "Yes"], index=0 if p["Dependents"] == "No" else 1, horizontal=True, key=f"{preset_name}_dependents")

    return {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }


@st.cache_data(max_entries=128)
def _cached_live_analysis(
    profile_items: tuple,
    weights_items: tuple,
    _preprocessor,
    _models: dict,
) -> dict:
    """Cache scoring, What-If offers, and TreeSHAP so theme/threshold switches are instant."""
    profile = dict(profile_items)
    weights = dict(weights_items)
    input_df = pd.DataFrame([profile])
    engineered = prepare_inference_frame(input_df)
    X_input = _preprocessor.transform(engineered).astype("float32")

    scores_vec = {name: predict_positive_proba(model, X_input) for name, model in _models.items()}
    scores = {name: float(vec[0]) for name, vec in scores_vec.items()}
    ensemble_prob = float(combine_probabilities(scores_vec, weights)[0])
    offers = simulate_what_if_offers(profile, ensemble_prob, _preprocessor, _models, weights)

    shap_explanation = None
    if "XGBoost" in _models:
        feature_names = list(_preprocessor.get_feature_names_out())
        shap_explanation = compute_customer_shap(_models["XGBoost"], X_input[0], feature_names, top_k=8)

    return {
        "scores": scores,
        "ensemble_prob": ensemble_prob,
        "num_addons": int(engineered["NumAddOnServices"].iloc[0]),
        "offers": offers,
        "shap_explanation": shap_explanation,
    }


def render_shap_panel(explanation: dict | None, pal: dict[str, str]) -> None:
    """Render per-customer TreeSHAP drivers inside a glassmorphic card."""
    if not explanation:
        return
    drivers = explanation["drivers"]
    max_abs = max((abs(d["shap_value"]) for d in drivers), default=1.0) or 1.0

    rows_html = []
    for d in drivers:
        val = float(d["shap_value"])
        width_pct = min(max(abs(val) / max_abs * 100.0, 4.0), 100.0)
        color = "#f43f5e" if val >= 0 else "#10b981"
        sign = "+" if val >= 0 else ""
        rows_html.append(
            f"""
            <div style="margin-bottom:0.55rem;">
              <div style="display:flex;justify-content:space-between;font-size:0.84rem;margin-bottom:0.2rem;">
                <span style="color:{pal['text_body']};">{d['feature']}</span>
                <span style="color:{color};font-weight:600;">{sign}{val:.3f} ({d['direction']})</span>
              </div>
              <div class="bar-track" style="height:6px;margin:0;">
                <div class="bar-fill" style="width:{width_pct:.1f}%;background:{color};"></div>
              </div>
            </div>
            """
        )

    _render_html(
        f"""
        <div class="glass-card" style="margin-top:1rem;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
            <span class="model-name">Per-Customer Explainability (Top 8 TreeSHAP Drivers)</span>
            <span style="color:{pal['text_muted']};font-size:0.78rem;">Log-odds impact • Base: {explanation['base_margin']:.2f} → Net: {explanation['total_margin']:.2f}</span>
          </div>
          {''.join(rows_html)}
        </div>
        """
    )


def render_what_if_panel(offers: list[dict], base_prob: float, pal: dict[str, str]) -> None:
    """Render What-If Retention Simulator counterfactual offers and dollar savings."""
    if not offers:
        _render_html(
            f"""
            <div class="glass-card" style="margin-top:1rem;">
              <div class="model-name" style="margin-bottom:0.45rem;">What-If Retention Simulator</div>
              <div style="color:{pal['text_muted']};font-size:0.88rem;">Customer already uses maximum retention levers (long-term contract, auto-pay, and add-on protection).</div>
            </div>
            """
        )
        return

    rows_html = []
    for item in offers[:6]:
        new_pct = item["new_probability"] * 100.0
        delta_pts = item["delta_probability"] * 100.0
        saved = item["protected_revenue_12mo"]
        improved = delta_pts < 0
        delta_color = "#10b981" if improved else "#f59e0b"
        sign = "" if delta_pts < 0 else "+"
        saved_label = f"+${saved:,.0f}/yr protected" if saved >= 0 else f"-${abs(saved):,.0f}/yr"
        rows_html.append(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0.7rem;border-radius:10px;background:{pal['subcard_bg']};border:1px solid {pal['border']};margin-bottom:0.45rem;">
              <div>
                <div style="color:{pal['text_primary']};font-size:0.86rem;font-weight:600;">{item['offer']}</div>
                <div style="color:{pal['text_muted']};font-size:0.76rem;">New risk: {new_pct:.1f}% • {saved_label}</div>
              </div>
              <span style="color:{delta_color};font-family:'Segoe UI',sans-serif;font-weight:700;font-size:0.95rem;">{sign}{delta_pts:.1f} pts</span>
            </div>
            """
        )

    _render_html(
        f"""
        <div class="glass-card" style="margin-top:1rem;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
            <span class="model-name">What-If Retention Simulator</span>
            <span style="color:{pal['accent']};font-size:0.78rem;">Baseline: {base_prob * 100:.1f}%</span>
          </div>
          {''.join(rows_html)}
        </div>
        """
    )


def render_live_predictor(preprocessor, models: dict, thresholds: dict, ensemble_cfg: dict, pal: dict[str, str]) -> None:
    profile = sidebar_profile_editor()
    weights = ensemble_cfg.get("weights", {})
    analysis = _cached_live_analysis(
        profile_items=tuple(sorted(profile.items())),
        weights_items=tuple(sorted(weights.items())),
        _preprocessor=preprocessor,
        _models=models,
    )

    scores = analysis["scores"]
    ensemble_prob = analysis["ensemble_prob"]
    num_addons = analysis["num_addons"]
    ensemble_thresh = float(thresholds.get(ENSEMBLE_NAME, ensemble_cfg.get("threshold", 0.5)))
    tier, pill_cls, accent = classify_risk(ensemble_prob, ensemble_thresh)
    rev_info = calculate_revenue_at_risk(profile["MonthlyCharges"], ensemble_prob, horizon_months=12)

    churn_votes = sum(1 for name, prob in scores.items() if prob >= float(thresholds.get(name, 0.5)))

    top_left, top_right = st.columns([1.05, 1.45], gap="large")

    with top_left:
        _render_html(
            f"""
            <div class="glass-card">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="model-name">{ENSEMBLE_NAME}</span>
                <span class="pill {pill_cls}">{tier}</span>
              </div>
              {build_svg_gauge(ensemble_prob, accent, tier, pal)}
              <div style="display:flex;justify-content:space-between;color:{pal['text_muted']};font-size:0.84rem;border-top:1px solid {pal['border']};padding-top:0.65rem;">
                <span>Model Votes: <strong style="color:{pal['text_primary']};">{churn_votes}/{len(scores)} Churn</strong></span>
                <span>Ensemble Cutoff: <strong style="color:{pal['text_primary']};">{ensemble_thresh * 100:.1f}%</strong></span>
              </div>
              <div style="display:flex;justify-content:space-between;color:{pal['text_muted']};font-size:0.84rem;margin-top:0.45rem;">
                <span>12-Mo Revenue at Risk: <strong style="color:{pal['accent_risk']};">${rev_info['revenue_at_risk']:,.2f}</strong></span>
                <span>Annual Value: <strong style="color:{pal['text_body']};">${rev_info['annual_value']:,.2f}</strong></span>
              </div>
            </div>
            """
        )

    with top_right:
        actions_html = "".join(f'<div class="action-item">{rec}</div>' for rec in recommend_actions(profile, ensemble_prob))
        _render_html(
            f"""
            <div class="glass-card">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
                <span class="model-name">Retention Playbook &amp; Risk Drivers</span>
                <span style="color:{pal['accent']};font-size:0.78rem;font-weight:600;">{rev_info['priority_tier']}</span>
              </div>
              {actions_html}
              <div style="display:flex;gap:1rem;flex-wrap:wrap;margin-top:0.65rem;color:{pal['text_muted']};font-size:0.83rem;border-top:1px solid {pal['border']};padding-top:0.65rem;">
                <span>Contract: <strong style="color:{pal['text_body']};">{profile['Contract']}</strong></span>
                <span>Tenure: <strong style="color:{pal['text_body']};">{profile['tenure']} mo</strong></span>
                <span>Monthly: <strong style="color:{pal['text_body']};">${profile['MonthlyCharges']:.2f}</strong></span>
                <span>Total: <strong style="color:{pal['text_body']};">${profile['TotalCharges']:.2f}</strong></span>
                <span>Add-ons: <strong style="color:{pal['text_body']};">{num_addons}/6</strong></span>
              </div>
            </div>
            """
        )

    st.markdown("#### Individual Model Contributions to Combined Score")
    card_cols = st.columns(len(scores))
    total_w = sum(float(weights.get(n, 0.0)) for n in scores) or float(len(scores))
    for idx, (name, prob) in enumerate(scores.items()):
        thresh = float(thresholds.get(name, 0.5))
        weight_pct = (float(weights.get(name, 1.0)) / total_w) * 100.0
        m_tier, m_pill, m_color = classify_risk(prob, thresh)
        flag = "CHURN" if prob >= thresh else "RETAIN"
        with card_cols[idx]:
            _render_html(
                f"""
                <div class="model-card">
                  <div class="model-name">{name}</div>
                  <div class="model-prob" style="color:{m_color};">{prob * 100:.1f}%</div>
                  <span class="pill {m_pill}">{m_tier} • {flag}</span>
                  <div class="bar-track">
                    <div class="bar-fill" style="width:{min(max(prob * 100, 2), 100):.1f}%;background:{m_color};"></div>
                  </div>
                  <div style="color:{pal['text_muted']};font-size:0.78rem;">Weight: {weight_pct:.1f}% • Cutoff: {thresh:.2f}</div>
                </div>
                """
            )

    bottom_left, bottom_right = st.columns(2, gap="large")
    with bottom_left:
        render_what_if_panel(analysis["offers"], ensemble_prob, pal)
    with bottom_right:
        render_shap_panel(analysis["shap_explanation"], pal)


def render_benchmarks() -> None:
    with st.container(border=True):
        st.subheader("Held-Out Test Set Leaderboard")
        if METRICS_CSV_PATH.exists():
            df = pd.read_csv(METRICS_CSV_PATH)
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.warning("Metrics CSV not found. Run `python train_all.py` first.")

    c1, c2 = st.columns(2)
    for col, fname, caption in [
        (c1, "roc_comparison.png", "ROC & Precision-Recall Curves"),
        (c2, "confusion_matrices.png", "Confusion Matrices at Tuned Thresholds"),
    ]:
        path = REPORTS_DIR / fname
        if path.exists():
            col.image(str(path), caption=caption, width="stretch")

    c3, c4 = st.columns(2)
    for col, fname, caption in [
        (c3, "ann_training_history.png", "TensorFlow ANN Loss & ROC-AUC History"),
        (c4, "feature_importance.png", "Top 12 Feature Importances"),
    ]:
        path = REPORTS_DIR / fname
        if path.exists():
            col.image(str(path), caption=caption, width="stretch")


def render_batch_scoring(preprocessor, models: dict, thresholds: dict, ensemble_cfg: dict) -> None:
    with st.container(border=True):
        st.subheader("Batch Customer Scoring & Revenue-at-Risk Prioritization")
        st.caption("Score a CSV or sample customers using the Combined ML + ANN Ensemble and rank by 12-month dollar impact.")

        col_a, col_b, col_c = st.columns([1.2, 1, 0.9])
        uploaded = col_a.file_uploader("Upload Customer CSV", type=["csv"])
        scoring_options = [ENSEMBLE_NAME] + list(models.keys())
        model_choice = col_b.selectbox("Scoring Model", scoring_options, index=0)
        sort_by = col_c.selectbox("Prioritize By", ["Revenue_At_Risk_12Mo", "Churn_Probability"], index=0)

        df_batch = None
        if uploaded is not None:
            df_batch = pd.read_csv(uploaded)
        elif RAW_DATA_PATH.exists() and st.button("Load 25 Sample Customers from Dataset"):
            df_batch = pd.read_csv(RAW_DATA_PATH).sample(25, random_state=42)

        if df_batch is not None:
            engineered = prepare_inference_frame(df_batch)
            X_batch = preprocessor.transform(engineered).astype("float32")
            out_df = df_batch.copy()

            if model_choice == ENSEMBLE_NAME:
                probs_map = {name: predict_positive_proba(mdl, X_batch) for name, mdl in models.items()}
                weights = ensemble_cfg.get("weights", {})
                probs = combine_probabilities(probs_map, weights)
                thresh = float(thresholds.get(ENSEMBLE_NAME, ensemble_cfg.get("threshold", 0.5)))
                for name, p_vec in probs_map.items():
                    col_key = "Prob_" + name.replace(" ", "_")
                    out_df[col_key] = np.round(p_vec, 4)
            else:
                probs = predict_positive_proba(models[model_choice], X_batch)
                thresh = float(thresholds.get(model_choice, 0.5))

            out_df["Churn_Probability"] = np.round(probs, 4)
            out_df["Predicted_Churn"] = np.where(probs >= thresh, "Yes", "No")
            out_df = add_revenue_at_risk_columns(out_df)
            out_df = out_df.sort_values(sort_by, ascending=False)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Customers Scored", f"{len(out_df)}")
            k2.metric("Predicted Churners", f"{int((out_df['Predicted_Churn'] == 'Yes').sum())}")
            k3.metric("12-Mo Revenue at Risk", f"${out_df['Revenue_At_Risk_12Mo'].sum():,.0f}")
            k4.metric("Avg Churn Probability", f"{out_df['Churn_Probability'].mean() * 100:.1f}%")

            st.dataframe(out_df.head(50), width="stretch", hide_index=True)
            st.download_button(
                "Download Scored CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )


def _resolve_active_theme(selection: str) -> str:
    """Resolve Auto / Dark / Light selection into 'Dark' or 'Light'."""
    if selection in ("Dark", "Light"):
        return selection
    detected = getattr(getattr(st.context, "theme", None), "type", None)
    return "Light" if detected == "light" else "Dark"


def main() -> None:
    if not PREPROCESSOR_PATH.exists():
        st.error("Trained artifacts not found. Run `python train_all.py` first.")
        st.stop()

    preprocessor, models, f1_thresholds, f2_thresholds, ensemble_cfg = load_artifacts()

    nav_col, thresh_col, theme_col = st.columns([1.9, 1.1, 0.9])
    with nav_col:
        view = st.radio(
            "Workspace View",
            ["Live Predictor", "Model Benchmarks", "Batch CSV Scoring"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with thresh_col:
        mode_options = ["Balanced (F1)"] + (["High-Recall (F2)"] if f2_thresholds else [])
        threshold_mode = st.radio(
            "Threshold Strategy",
            mode_options,
            horizontal=True,
            label_visibility="collapsed",
        )
    with theme_col:
        theme_choice = st.radio(
            "Theme Mode",
            ["Auto", "Dark", "Light"],
            horizontal=True,
            label_visibility="collapsed",
            key="ui_theme_mode",
        )

    active_theme = _resolve_active_theme(theme_choice)
    pal = PALETTES[active_theme]
    st.markdown(build_theme_css(pal), unsafe_allow_html=True)

    _render_html(
        """
        <div class="hero-banner">
          <div class="hero-kicker">Customer Retention Analytics Hub • ML &amp; TensorFlow ANN</div>
          <h1 class="hero-title">Customer Retention Analytics Hub</h1>
          <div class="hero-sub">Combined ML + TensorFlow ANN scoring across XGBoost, Random Forest, Logistic Regression, and Neural Network models.</div>
        </div>
        """
    )

    active_thresholds = f2_thresholds if (threshold_mode == "High-Recall (F2)" and f2_thresholds) else f1_thresholds

    if view == "Live Predictor":
        render_live_predictor(preprocessor, models, active_thresholds, ensemble_cfg, pal)
    elif view == "Model Benchmarks":
        render_benchmarks()
    else:
        render_batch_scoring(preprocessor, models, active_thresholds, ensemble_cfg)


if __name__ == "__main__":
    main()
