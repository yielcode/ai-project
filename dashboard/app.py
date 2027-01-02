"""Interactive Streamlit dashboard for satellite land-cover segmentation."""
from __future__ import annotations

import base64
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path("D:/data/python-packages")
if PACKAGE_DIR.is_dir() and str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from models.unet import load_unet, predict_mask
from utils.coverage import calculate_coverage
from utils.segmentation import CLASS_COLORS as MASK_COLORS, colorize_mask

CLASS_NAMES = ["Vegetation", "Water", "Roads", "Buildings", "Bare soil"]
CLASS_COLORS = {name: "#%02x%02x%02x" % MASK_COLORS[i] for i, name in enumerate(CLASS_NAMES)}
DEFAULT_CHECKPOINT = ROOT / "results" / "unet_resnet34" / "best_model.pth"
MODEL_HISTORY_FILE = ROOT / "results" / "unet_resnet34" / "history.csv"
HERO_IMAGE = ROOT / "dashboard" / "assets" / "urban-green-hero.jpg"
TRAINED_AREA_FILES = {
    "Area 1": ROOT / "results" / "final_model_bs4" / "rural",
    "Area 2": ROOT / "results" / "final_model_bs4" / "urban",
}

st.set_page_config(page_title="GreenScan | Land Cover Dashboard", page_icon="🌿", layout="wide",
                   initial_sidebar_state="collapsed")


def theme_colors(dark: bool) -> dict[str, str]:
    if dark:
        return {"page": "#0f1117", "panel": "#1a1d26", "input": "#242835", "text": "#f4f5f8",
                "muted": "#b9bfcc", "border": "#363b4a", "accent": "#5b5cf0"}
    return {"page": "#f9f9f9", "panel": "#ffffff", "input": "#ffffff", "text": "#14123a",
            "muted": "#55566a", "border": "#dedfe6", "accent": "#3f3fe8"}


def apply_theme(dark: bool) -> None:
    c = theme_colors(dark)
    if HERO_IMAGE.is_file():
        image_data = base64.b64encode(HERO_IMAGE.read_bytes()).decode("ascii")
        background_image = f"url('data:image/jpeg;base64,{image_data}')"
    else:
        background_image = "linear-gradient(135deg,#1f6f50,#2a6f97 55%,#3f3fe8)"
    st.markdown(f"""<style>
    :root {{ color-scheme: {'dark' if dark else 'light'}; }}
    .stApp {{ position:relative; background:{c['page']}; color:{c['text']}; }}
    .stApp::before {{ content:""; position:fixed; inset:-12px; z-index:0; pointer-events:none;
        background-image:{background_image}; background-size:cover; background-position:center;
        filter:blur(8px); opacity:.22; }}
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background:transparent; color:{c['text']}; }}
    .stApp > * {{ position:relative; z-index:1; }}
    [data-testid="stHeader"] {{ background:transparent; }}
    .block-container {{ padding-top:3.5rem; max-width:1400px; }}
    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{ background:{c['panel']}; }}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
    .stApp summary, [data-testid="stMetricValue"], [data-testid="stSidebar"] * {{ color:{c['text']}; }}
    [data-testid="stCaptionContainer"] p, [data-testid="stMetricLabel"] p {{ color:{c['muted']}; }}

    .brand-title {{ font-size:clamp(2.4rem,5vw,3.6rem); font-weight:800; line-height:1.15; color:{c['text']}; }}
    .brand-sub {{ font-size:1.2rem; color:{c['muted']}; margin-top:4px; }}

    [data-testid="stForm"], [data-testid="stExpander"], [data-testid="stMetric"] {{
        background:{c['panel']}; border:1px solid {c['border']}; border-radius:14px; }}
    [data-testid="stMetric"] {{ padding:16px; }}
    [data-testid="stExpander"] details, [data-testid="stExpander"] summary {{ background:{c['panel']}; }}

    [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
    .stApp input, [data-testid="stNumberInput"] button {{
        background:{c['input']} !important; color:{c['text']} !important;
        -webkit-text-fill-color:{c['text']}; border-color:{c['border']} !important; }}
    .stApp input::placeholder {{ color:{c['muted']}; -webkit-text-fill-color:{c['muted']}; }}
    [data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-testid="stTooltipContent"] {{
        background:{c['input']} !important; color:{c['text']} !important; }}
    [data-testid="stFileUploader"] section {{ background:{c['input']}; border:1px dashed {c['border']}; }}
    [data-testid="stFileUploader"] * {{ color:{c['text']}; }}
    [data-testid="stFileUploader"] button {{ background:{c['panel']}; border:1px solid {c['border']}; }}

    div.stButton > button {{ background:{c['panel']}; border:1px solid {c['border']}; border-radius:10px; }}
    div.stFormSubmitButton > button {{ background:{c['accent']}; border:0; border-radius:10px; min-height:44px; }}
    div.stFormSubmitButton > button p {{ color:#fff; font-weight:700; }}

    .banner {{ min-height:520px; border-radius:14px; display:flex; align-items:center; justify-content:center;
        padding:48px 20px; margin:12px 0 40px; background-size:cover; background-position:center; }}
    .banner-card {{ max-width:750px; background:rgba(35,20,120,.82); backdrop-filter:blur(5px);
        border-radius:10px; padding:48px 56px; text-align:center; }}
    .stApp .banner-card h1 {{ color:#fff; font-size:clamp(1.8rem,3.5vw,2.8rem); }}
    .stApp .banner-card p {{ color:#fff; font-size:1.15rem; line-height:1.65; }}

    .table-wrap {{ overflow-x:auto; }}
    .table-wrap table {{ width:100%; border-collapse:collapse; background:{c['panel']}; color:{c['text']}; }}
    .table-wrap th, .table-wrap td {{ border:1px solid {c['border']}; padding:8px 12px; text-align:left; }}
    [data-testid="stPlotlyChart"] {{ max-width:100%; }}
    .footer {{ border-top:1px solid {c['border']}; margin-top:56px; padding:28px 0; font-size:.9rem; }}
    @media (max-width:900px) {{
        .block-container {{ padding-left:1rem; padding-right:1rem; }}
        div[data-testid="stHorizontalBlock"] {{ flex-wrap:wrap; gap:1rem; }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
            flex:1 1 100% !important; width:100% !important; min-width:100% !important;
        }}
    }}
    @media (max-width:768px) {{ .banner {{ min-height:360px; }} .banner-card {{ padding:28px 20px; }} }}
    </style>""", unsafe_allow_html=True)


def show_banner() -> None:
    if HERO_IMAGE.is_file():
        data = base64.b64encode(HERO_IMAGE.read_bytes()).decode("ascii")
        background = f"url('data:image/jpeg;base64,{data}')"
    else:
        background = "linear-gradient(135deg,#1f6f50,#2a6f97 55%,#3f3fe8)"
    st.markdown(
        f'<div class="banner" style="background-image:{background}"><div class="banner-card">'
        "<h1>See your city in new colors</h1>"
        "<p>Map satellite images, measure green space, and compare places with AI.</p>"
        "<p><strong>Upload clear satellite or aerial images below to start your analysis.</strong></p>"
        "</div></div>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading the segmentation model…")
def get_model(checkpoint: str, modified: float):
    del modified  # part of the cache key, so a replaced file is reloaded
    return load_unet(checkpoint, device="cuda" if _cuda_available() else "cpu")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def colorize(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(colorize_mask(mask))


def summarize(mask: np.ndarray) -> dict[str, float]:
    coverage = calculate_coverage(mask)
    display_names = {"vegetation": "Vegetation", "water": "Water", "roads": "Roads",
                     "buildings": "Buildings", "bare_soil": "Bare soil"}
    return {
        **{display_names[name]: float(value) for name, value in coverage["class_percentages"].items()},
        "Impervious surface": float(coverage["impervious_surface_percentage"]),
        "Valid pixels": int(coverage["total_valid_pixels"]),
    }


def load_trained_area_profiles() -> pd.DataFrame:
    """Load saved sample coverage profiles used for the area comparison."""
    rows = []
    for label, folder in TRAINED_AREA_FILES.items():
        path = folder / "coverage.json"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as file:
            coverage = json.load(file)
        class_percentages = coverage.get("class_percentages", {})
        if all(name.lower().replace(" ", "_") in class_percentages for name in CLASS_NAMES):
            row = {name: float(class_percentages[name.lower().replace(" ", "_")]) for name in CLASS_NAMES}
            row.update({"Location": label, "Image count": 1})
            rows.append(row)
    return pd.DataFrame(rows, columns=[*CLASS_NAMES, "Location", "Image count"])


def load_model_validation_metrics() -> tuple[pd.Series | None, str | None]:
    """Return the best validation epoch from the model's saved training history."""
    if not MODEL_HISTORY_FILE.is_file():
        return None, None
    try:
        history = pd.read_csv(MODEL_HISTORY_FILE)
        required = {"epoch", "val_miou", "val_pixel_acc", "val_loss"}
        if history.empty or not required.issubset(history.columns):
            return None, "The saved training history is missing required validation metrics."
        row = history.loc[pd.to_numeric(history["val_miou"], errors="coerce").idxmax()]
        return row, None
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return None, str(exc)


def save_uploads(uploads, location: str, lat: float | None, lon: float | None, checkpoint: str):
    model_path = Path(checkpoint)
    model = get_model(str(model_path), model_path.stat().st_mtime)
    rows, results = [], []
    progress = st.progress(0, text="Segmenting images…")
    analyzed_at = datetime.now().astimezone().isoformat(timespec="seconds")
    for index, upload in enumerate(uploads, start=1):
        original = Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
        mask = predict_mask(model, original)
        coverage = summarize(mask)
        result_id = str(uuid4())
        rows.append({"Result ID": result_id, "Location": location.strip(), "Image": upload.name,
                     "Analyzed at": analyzed_at,
                     "Latitude": lat, "Longitude": lon, **coverage})
        results.append({"name": upload.name, "original": original.copy(), "mask": mask,
                        "coverage": coverage, "analyzed_at": analyzed_at})
        st.session_state.uploaded_result_assets[result_id] = {
            "original": original.copy(), "mask": mask.copy()
        }
        progress.progress(index / len(uploads), text=f"Segmented {index} of {len(uploads)} images")
    progress.empty()
    st.session_state.history.extend(rows)
    st.session_state.latest_results = results
    st.session_state.latest_location = location.strip()


def style_chart(fig, dark: bool) -> None:
    c = theme_colors(dark)
    fig.update_layout(template="plotly_dark" if dark else "plotly_white", font_color=c["text"],
                      paper_bgcolor=c["panel"], plot_bgcolor=c["panel"],
                      legend_font_color=c["text"])
    fig.update_xaxes(tickfont_color=c["text"], title_font_color=c["text"], gridcolor=c["border"])
    fig.update_yaxes(tickfont_color=c["text"], title_font_color=c["text"], gridcolor=c["border"])


st.session_state.setdefault("history", [])
st.session_state.setdefault("latest_results", [])
st.session_state.setdefault("latest_location", "")
st.session_state.setdefault("uploaded_result_assets", {})

with st.container(key="topbar"):
    brand_col, toggle_col = st.columns([5, 1], vertical_alignment="center")
    brand_col.markdown("<div class='brand-title'>GreenScan</div><div class='brand-sub'>Satellite land-cover assessment</div>", unsafe_allow_html=True)
    dark_mode = toggle_col.toggle("🌙 Dark mode", key="dark_mode")

apply_theme(dark_mode)

with st.sidebar:
    with st.expander("Model settings"):
        checkpoint = st.text_input("Model checkpoint", value=str(DEFAULT_CHECKPOINT),
                                   help="Path to a trained U-Net .pth checkpoint.")
        if checkpoint and Path(checkpoint).is_file():
            st.success(f"Ready: {Path(checkpoint).name}")
        else:
            st.warning("Select a valid checkpoint to analyze images.")
    st.markdown("### Map legend")
    for name, color in CLASS_COLORS.items():
        st.markdown(f"<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
                    f"background:{color};margin-right:9px'></span>{name}", unsafe_allow_html=True)
    st.caption("Results and comparisons last for this app session.")
    st.markdown("### Planning alerts")
    green_alert = st.slider("Alert when green space is below (%)", 0, 100, 20)
    hard_alert = st.slider("Alert when impervious surface is above (%)", 0, 100, 70)

show_banner()
tab_analyze, tab_compare = st.tabs(["🛰️  Analyze images", "📊  Compare locations"])

with tab_analyze:
    st.subheader("Start an analysis")
    st.caption("You can process several images for one location.")
    with st.form("analysis_form", clear_on_submit=False):
        uploads = st.file_uploader("Drop images here or browse files",
                                   type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                                   accept_multiple_files=True)
        location = st.text_input("Location name", placeholder="e.g. Shah Alam, Selangor")
        with st.expander("Add map coordinates (optional)"):
            coord_col1, coord_col2 = st.columns(2)
            latitude = coord_col1.number_input("Latitude", -90.0, 90.0, 0.0, format="%.6f")
            longitude = coord_col2.number_input("Longitude", -180.0, 180.0, 0.0, format="%.6f")
            coordinates_provided = st.checkbox("Include this location on the comparison map")
        submitted = st.form_submit_button("Analyze images", type="primary", use_container_width=True)

    if submitted:
        if not uploads:
            st.error("Choose at least one image to get started.")
        elif not location.strip():
            st.error("Add a location name so you can find this analysis later.")
        elif not Path(checkpoint).is_file():
            st.error("The model checkpoint could not be found. Check Model settings in the sidebar.")
        else:
            try:
                save_uploads(uploads, location, latitude if coordinates_provided else None,
                             longitude if coordinates_provided else None, checkpoint)
                st.success(f"Analysis complete: {len(uploads)} image(s) for {location.strip()}")
            except Exception as exc:
                st.error("The analysis could not be completed.")
                with st.expander("See error details"):
                    st.exception(exc)

    if st.session_state.latest_results:
        st.subheader(f"Latest results: {st.session_state.latest_location}")
        for result in st.session_state.latest_results:
            with st.expander(f"🖼️  {result['name']}", expanded=True):
                st.caption(f"Analysis time: {result['analyzed_at']}")
                image_col, map_col = st.columns(2, gap="medium")
                image_col.image(result["original"], caption="Uploaded image", use_container_width=True)
                map_col.image(colorize(result["mask"]), caption="Predicted land-cover map", use_container_width=True)
                st.markdown("#### Coverage summary")
                metrics = st.columns(3)
                metrics[0].metric("Green space", f"{result['coverage']['Vegetation']:.1f}%")
                metrics[1].metric("Impervious surface", f"{result['coverage']['Impervious surface']:.1f}%")
                metrics[2].metric("Water", f"{result['coverage']['Water']:.1f}%")
                alerts = []
                if result["coverage"]["Vegetation"] < green_alert:
                    alerts.append(f"Green space is below your {green_alert}% planning threshold.")
                if result["coverage"]["Impervious surface"] > hard_alert:
                    alerts.append(f"Impervious surface is above your {hard_alert}% planning threshold.")
                if alerts:
                    for alert in alerts:
                        st.warning(alert + " Review this location for greening or stormwater interventions.")
                else:
                    st.success("No planning threshold alerts for this image.")
                chart_data = pd.DataFrame({"Class": CLASS_NAMES,
                                           "Coverage (%)": [result["coverage"][name] for name in CLASS_NAMES]})
                fig = px.bar(chart_data, x="Coverage (%)", y="Class", orientation="h", color="Class",
                             color_discrete_map=CLASS_COLORS, hover_data={"Coverage (%)": ":.2f"})
                style_chart(fig, dark_mode)
                fig.update_layout(showlegend=False, height=300, margin=dict(l=0, r=12, t=12, b=4),
                                  xaxis_range=[0, 100], yaxis_title=None)
                st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})
                st.caption(f"Coverage calculated from {result['coverage']['Valid pixels']:,} valid pixels.")

with tab_compare:
    st.subheader("Compare areas")
    st.markdown("### Model performance on validation data")
    st.caption("Scores are from the full validation split at the epoch with the highest validation mIoU; they are not training-set scores.")
    metric_row, metric_error = load_model_validation_metrics()
    if metric_row is not None:
        class_iou_columns = {
            "iou_vegetation": "Vegetation", "iou_water": "Water", "iou_roads": "Roads",
            "iou_buildings": "Buildings", "iou_bare_soil": "Bare soil",
        }
        f1_values = [2 * float(metric_row[column]) / (1 + float(metric_row[column]))
                     for column in class_iou_columns
                     if column in metric_row.index and pd.notna(metric_row[column])]
        macro_f1 = float(np.mean(f1_values)) if f1_values else None
        performance_cols = st.columns(5)
        performance_cols[0].metric("Mean IoU (mIoU)", f"{float(metric_row['val_miou']):.1%}")
        performance_cols[1].metric("Pixel accuracy", f"{float(metric_row['val_pixel_acc']):.1%}")
        performance_cols[2].metric("Macro F1 (derived)", f"{macro_f1:.1%}" if macro_f1 is not None else "N/A")
        performance_cols[3].metric("Validation loss", f"{float(metric_row['val_loss']):.4f}")
        performance_cols[4].metric("Best epoch", f"{int(metric_row['epoch'])}")
        iou_values = [{"Class": label, "IoU (%)": float(metric_row[column]) * 100}
                      for column, label in class_iou_columns.items()
                      if column in metric_row.index and pd.notna(metric_row[column])]
        if iou_values:
            class_scores = pd.DataFrame(iou_values)
            class_scores["F1 (%)"] = 2 * class_scores["IoU (%)"] / (100 + class_scores["IoU (%)"]) * 100
            score_col_iou, score_col_f1 = st.columns(2, gap="medium")
            iou_fig = px.bar(class_scores, x="IoU (%)", y="Class", orientation="h",
                             color="Class", color_discrete_map=CLASS_COLORS,
                             hover_data={"IoU (%)": ":.1f"})
            style_chart(iou_fig, dark_mode)
            iou_fig.update_layout(showlegend=False, xaxis_range=[0, 100], xaxis_title="IoU (%)",
                                  yaxis_title=None, height=300, margin=dict(l=0, r=12, t=8, b=4))
            score_col_iou.plotly_chart(iou_fig, use_container_width=True, theme=None,
                                       config={"displayModeBar": False})
            f1_fig = px.bar(class_scores, x="F1 (%)", y="Class", orientation="h",
                            color="Class", color_discrete_map=CLASS_COLORS,
                            hover_data={"F1 (%)": ":.1f"})
            style_chart(f1_fig, dark_mode)
            f1_fig.update_layout(showlegend=False, xaxis_range=[0, 100], xaxis_title="F1 (%)",
                                 yaxis_title=None, height=300, margin=dict(l=0, r=12, t=8, b=4))
            score_col_f1.plotly_chart(f1_fig, use_container_width=True, theme=None,
                                      config={"displayModeBar": False})
        st.caption("Per-class F1 is derived from per-class IoU using F1 = 2 × IoU / (1 + IoU); macro F1 is the mean across classes. Precision and recall are not separately stored.")
    elif metric_error:
        st.warning(f"Could not load model validation metrics: {metric_error}")
    else:
        st.info("No model validation history was found.")

    st.markdown("### Land-cover composition by sample area")
    st.caption("Class coverage percentages are calculated from predicted land-cover pixels in each saved sample.")
    trained_profiles = load_trained_area_profiles()
    history = pd.DataFrame(st.session_state.history)
    trained_col, uploaded_col = st.columns(2, gap="large")
    with trained_col:
        st.markdown("#### Trained sample comparison")
        st.caption("Saved samples with source image, ground truth, and model prediction.")
        if not trained_profiles.empty:
            for sample_name, folder in TRAINED_AREA_FILES.items():
                with st.expander(sample_name, expanded=True):
                    source_path = folder / "original.png"
                    ground_truth_path = folder / "ground_truth.png"
                    prediction_path = folder / "prediction.png"
                    if source_path.is_file() and ground_truth_path.is_file() and prediction_path.is_file():
                        source_col, truth_col, prediction_col = st.columns(3, gap="small")
                        source_col.image(Image.open(source_path), caption="Source", use_container_width=True)
                        truth_col.image(Image.open(ground_truth_path), caption="Ground truth",
                                        use_container_width=True)
                        prediction_col.image(Image.open(prediction_path), caption="Prediction",
                                             use_container_width=True)
                    else:
                        st.info("One or more saved comparison images are missing.")
            selected_classes = st.multiselect("Classes to compare", CLASS_NAMES, default=CLASS_NAMES,
                                              key="trained_classes")
            if selected_classes:
                long = trained_profiles.melt(id_vars=["Location", "Image count"],
                                             value_vars=selected_classes,
                                             var_name="Class", value_name="Coverage (%)")
                fig = px.bar(long, x="Location", y="Coverage (%)", color="Class", barmode="group",
                             color_discrete_map=CLASS_COLORS,
                             hover_data={"Image count": True, "Coverage (%)": ":.2f"})
                style_chart(fig, dark_mode)
                fig.update_layout(yaxis_range=[0, 100], legend_title_text="Land cover",
                                  height=320, margin=dict(l=0, r=0, t=18, b=0))
                st.plotly_chart(fig, use_container_width=True, theme=None)
            table = trained_profiles[["Location", "Image count", *CLASS_NAMES]].to_html(
                index=False, border=0, float_format=lambda value: f"{value:.2f}%")
            st.markdown(f"<div class='table-wrap'>{table}</div>", unsafe_allow_html=True)
        else:
            st.info("No saved trained-area coverage profiles were found.")

    with uploaded_col:
        st.markdown("#### User-uploaded assessments")
        st.caption("Results from images analyzed during this app session.")
        if not history.empty:
            st.dataframe(history[["Analyzed at", "Location", "Image", "Vegetation",
                                  "Impervious surface", "Water"]],
                         use_container_width=True, hide_index=True)
            st.markdown("##### Uploaded images and predictions")
            for _, assessment in history.iterrows():
                result_id = assessment.get("Result ID")
                assets = st.session_state.uploaded_result_assets.get(result_id)
                if assets is None:
                    continue
                title = f"{assessment['Location']} · {assessment['Image']} · {assessment['Analyzed at']}"
                with st.expander(title):
                    source_col, prediction_col = st.columns(2, gap="small")
                    source_col.image(assets["original"], caption="Uploaded image",
                                     use_container_width=True)
                    prediction_col.image(colorize(assets["mask"]), caption="Predicted segmentation",
                                         use_container_width=True)
            st.markdown("##### Uploaded locations")
            mapped = history.dropna(subset=["Latitude", "Longitude"]).drop_duplicates(
                "Location", keep="last")
            if not mapped.empty:
                st.map(mapped.rename(columns={"Latitude": "lat", "Longitude": "lon"}),
                       latitude="lat", longitude="lon")
            else:
                st.info("Add coordinates during image analysis to map uploaded assessments.")
            if history["Analyzed at"].nunique() > 1:
                trend = history.copy()
                trend["Analyzed at"] = pd.to_datetime(trend["Analyzed at"], errors="coerce")
                trend = trend.dropna(subset=["Analyzed at"])
                trend = (trend.groupby(["Analyzed at", "Location"], as_index=False)
                         [["Vegetation", "Impervious surface"]].mean().sort_values("Analyzed at"))
                if not trend.empty:
                    st.markdown("##### Uploaded assessment trends")
                    st.caption("Images analyzed together are averaged into one point per location and time.")
                    trend_fig = px.line(trend, x="Analyzed at",
                                        y=["Vegetation", "Impervious surface"],
                                        color_discrete_sequence=[CLASS_COLORS["Vegetation"], "#e76f51"],
                                        markers=True, hover_data=["Location"])
                    style_chart(trend_fig, dark_mode)
                    trend_fig.update_layout(yaxis_title="Coverage (%)", legend_title_text="Measure",
                                            height=320, margin=dict(l=0, r=0, t=12, b=0))
                    st.plotly_chart(trend_fig, use_container_width=True, theme=None)
            if st.button("Clear uploaded assessments", key="clear_uploaded_assessments"):
                st.session_state.history = []
                st.session_state.latest_results = []
                st.session_state.latest_location = ""
                st.session_state.uploaded_result_assets = {}
                st.rerun()
        else:
            st.info("No user-uploaded assessments yet. Analyze an image to see it here.")

st.markdown("<div class='footer'>GreenScan: satellite land-cover assessment. "
            "Results are model estimates and should be checked before use.</div>", unsafe_allow_html=True)
