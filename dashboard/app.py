"""Streamlit dashboard for satellite land-cover segmentation."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.unet import load_unet, predict_mask

CLASS_NAMES = ["Vegetation", "Water", "Roads", "Buildings", "Bare soil"]
CLASS_COLORS = {
    "Vegetation": "#22a06b",
    "Water": "#2589bd",
    "Roads": "#e8a838",
    "Buildings": "#d95d5d",
    "Bare soil": "#a7835c",
}
DEFAULT_CHECKPOINT = ROOT / "results" / "unet_resnet34" / "best_model.pth"

st.set_page_config(page_title="Sponge City | Land Cover Dashboard", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Loading the segmentation model…")
def get_model(checkpoint: str, modified: float):
    # modified participates in Streamlit's cache key so replacing the file reloads it.
    del modified
    return load_unet(checkpoint, device="cuda" if _cuda_available() else "cpu")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def colorize(mask: np.ndarray) -> Image.Image:
    palette = np.array(
        [[34, 160, 107], [37, 137, 189], [232, 168, 56], [217, 93, 93], [167, 131, 92]],
        dtype=np.uint8,
    )
    return Image.fromarray(palette[np.clip(mask, 0, len(palette) - 1)])


def summarize(mask: np.ndarray) -> dict[str, float]:
    pixels = mask.size
    return {name: float(np.count_nonzero(mask == i) * 100 / pixels) for i, name in enumerate(CLASS_NAMES)}


def save_uploads(uploads, location: str, lat: float | None, lon: float | None, checkpoint: str):
    model_path = Path(checkpoint)
    model = get_model(str(model_path), model_path.stat().st_mtime)
    rows = []
    results = []
    progress = st.progress(0, text="Segmenting images…")
    for index, upload in enumerate(uploads, start=1):
        original = Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
        mask = predict_mask(model, original)
        coverage = summarize(mask)
        rows.append({
            "Location": location.strip(),
            "Image": upload.name,
            "Latitude": lat,
            "Longitude": lon,
            **coverage,
        })
        results.append({"name": upload.name, "original": original.copy(), "mask": mask, "coverage": coverage})
        progress.progress(index / len(uploads), text=f"Segmented {index} of {len(uploads)} images")
    progress.empty()
    st.session_state.history.extend(rows)
    st.session_state.latest_results = results
    st.session_state.latest_location = location.strip()


st.title("🌿 Sponge City Land Cover Dashboard")
st.caption("Upload satellite imagery to map land cover, estimate green-space coverage, and compare locations.")

with st.sidebar:
    st.header("Model")
    checkpoint = st.text_input("Trained checkpoint", value=str(DEFAULT_CHECKPOINT), help="Path to a trained U-Net .pth checkpoint.")
    if checkpoint and Path(checkpoint).is_file():
        st.success(f"Checkpoint found · {Path(checkpoint).name}")
    else:
        st.warning("Choose a valid trained checkpoint before running segmentation.")
    st.divider()
    st.markdown("**Class legend**")
    for name, color in CLASS_COLORS.items():
        st.markdown(f"<span style='color:{color};font-size:18px'>■</span> {name}", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "latest_results" not in st.session_state:
    st.session_state.latest_results = []

st.subheader("Analyze satellite images")
with st.form("analysis_form", clear_on_submit=False):
    uploads = st.file_uploader(
        "Upload one or more satellite images",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
    )
    location_col, lat_col, lon_col = st.columns([2, 1, 1])
    with location_col:
        location = st.text_input("Location name", placeholder="e.g. Putrajaya Lake District")
    with lat_col:
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=0.0, format="%.6f")
    with lon_col:
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=0.0, format="%.6f")
    coordinates_provided = st.checkbox("Save these coordinates for the comparison map")
    submitted = st.form_submit_button("Run segmentation", type="primary", use_container_width=True)

if submitted:
    if not uploads:
        st.error("Upload at least one satellite image.")
    elif not location.strip():
        st.error("Enter a location name so the result can be compared later.")
    elif not Path(checkpoint).is_file():
        st.error("The selected model checkpoint does not exist. Check the path in the sidebar.")
    else:
        try:
            save_uploads(uploads, location, latitude if coordinates_provided else None,
                         longitude if coordinates_provided else None, checkpoint)
            st.success(f"Finished segmenting {len(uploads)} image(s) for {location.strip()}.")
        except Exception as exc:
            st.exception(exc)

if st.session_state.latest_results:
    st.subheader(f"Latest analysis · {st.session_state.latest_location}")
    for result in st.session_state.latest_results:
        st.markdown(f"**{result['name']}**")
        original_col, mask_col, coverage_col = st.columns([1, 1, 1.05])
        with original_col:
            st.image(result["original"], caption="Original image", use_container_width=True)
        with mask_col:
            st.image(colorize(result["mask"]), caption="Predicted segmentation map", use_container_width=True)
        with coverage_col:
            st.metric("Green space coverage", f"{result['coverage']['Vegetation']:.2f}%")
            st.markdown("**Land-cover breakdown**")
            chart_data = pd.DataFrame({"Class": list(result["coverage"]), "Coverage (%)": list(result["coverage"].values())})
            fig = px.bar(chart_data, x="Coverage (%)", y="Class", orientation="h", color="Class", color_discrete_map=CLASS_COLORS)
            fig.update_layout(showlegend=False, height=270, margin=dict(l=0, r=0, t=8, b=8), xaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.divider()

if st.session_state.history:
    st.subheader("Location comparison")
    history = pd.DataFrame(st.session_state.history)
    comparison = history.groupby("Location", as_index=False)[CLASS_NAMES].mean()
    comparison["Image count"] = history.groupby("Location")["Image"].count().reindex(comparison["Location"]).to_numpy()
    selected_classes = st.multiselect("Land-cover classes", CLASS_NAMES, default=["Vegetation", "Water", "Roads", "Buildings", "Bare soil"])
    if selected_classes:
        long = comparison.melt(id_vars=["Location", "Image count"], value_vars=selected_classes, var_name="Class", value_name="Average coverage (%)")
        fig = px.bar(long, x="Location", y="Average coverage (%)", color="Class", barmode="group", color_discrete_map=CLASS_COLORS,
                     hover_data={"Image count": True, "Average coverage (%)": ":.2f"})
        fig.update_layout(yaxis_range=[0, 100], legend_title_text="Land cover", margin=dict(l=0, r=0, t=16, b=0))
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(comparison, hide_index=True, use_container_width=True, column_config={name: st.column_config.NumberColumn(format="%.2f%%") for name in CLASS_NAMES})

    mapped = history.dropna(subset=["Latitude", "Longitude"]).drop_duplicates("Location")
    if not mapped.empty:
        st.markdown("**Analyzed locations**")
        st.map(mapped.rename(columns={"Latitude": "lat", "Longitude": "lon"}), latitude="lat", longitude="lon")

    if st.button("Clear comparison history"):
        st.session_state.history = []
        st.session_state.latest_results = []
        st.rerun()
else:
    st.info("Run an analysis to see segmentation results and build a location comparison.")
