from dataclasses import asdict, fields
from pathlib import Path
import hashlib
import json

import numpy as np
import streamlit as st
from engine import (EXTENSIONS, PRESETS, Settings, apply, automatic_settings, converter_path,
                    decode, export_photo, export_batch, resize_preview, split_view, statistics, u8, safe_stem)

st.set_page_config(page_title="Underwater Photo Studio", page_icon="🌊", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {padding-top:2rem;max-width:1450px}
[data-testid="stSidebar"] {border-right:1px solid #293941}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.6rem}
[data-testid="stFileUploader"] {border:1px dashed #3C535A;border-radius:12px;padding:8px}
[data-testid="stImage"] img {border-radius:8px}
[data-testid="stMetricValue"] {font-size:1.35rem}
h1 {letter-spacing:-.05em; font-weight:650}
h2,h3 {letter-spacing:-.025em}
</style>""", unsafe_allow_html=True)

def load_preview(data, name, converter):
    rgb = decode(data, name, converter)
    return resize_preview(rgb, 1400), statistics(rgb), (rgb.shape[1], rgb.shape[0])

def set_settings(s):
    for k,v in asdict(s).items():
        st.session_state["edit_"+k] = v

def current_settings():
    return Settings(**{f.name: st.session_state["edit_"+f.name] for f in fields(Settings)})

def digest(data):
    return hashlib.sha256(data).hexdigest()

if "edit_recovery" not in st.session_state:
    set_settings(PRESETS["Cinematic Blue — Strong"])

st.title("Underwater Photo Studio")
st.caption("GoPro RAW & underwater photo editor")
st.caption("Photos are processed on the machine running this app: your device for local use, the host server when deployed.")
with st.sidebar:
    st.header("Develop")
    uploads = st.file_uploader("Import photos", type=list(EXTENSIONS),
                               accept_multiple_files=True,
                               help="GPR, DNG, JPEG, PNG, WebP or TIFF. Originals are never modified.")
    converter = ""
    with st.expander("GoPro GPR converter"):
        if converter_path():
            st.success("Host converter found")
        else:
            st.caption("GPR requires gpr_tools installed on the host. Convert to DNG locally before uploading to a hosted app. See README.")
    sample = Path(__file__).parent / "sample" / "dive.webp"
    if uploads:
        photos = [(f.name, f.getvalue()) for f in uploads]
    elif sample.exists():
        photos = [("Sample dive.webp", sample.read_bytes())]
        st.caption("Showing your bundled sample photograph.")
    else:
        photos = []
    if not photos:
        st.session_state.pop("preview", None)
        st.session_state.pop("export_result", None)
        st.info("Import a photo to begin.")
        st.stop()
    selected = st.selectbox("Photo", range(len(photos)),
                            format_func=lambda i: f"{i+1:02d} · {photos[i][0]}")
    name, data = photos[selected]

try:
    with st.spinner("Developing photograph…"):
        key = (name, digest(data))
        cached = st.session_state.get("preview")
        if cached is None or cached[0] != key:
            st.session_state.pop("preview", None)
            cached = (key, load_preview(data, name, converter))
            st.session_state["preview"] = cached
        original, stats, dimensions = cached[1]
except Exception as exc:
    st.error(f"Cannot open {name}: {exc}")
    st.stop()

with st.sidebar:
    st.divider()
    preset = st.selectbox("Color profile", list(PRESETS)[1:], index=list(PRESETS)[1:].index("Cinematic Blue — Strong"))
    a,b = st.columns(2)
    a.button("Apply preset", on_click=lambda: set_settings(PRESETS[preset]), width="stretch")
    b.button("Auto enhance", on_click=lambda: set_settings(automatic_settings(stats)), width="stretch")
    st.caption("Auto enhance analyzes the selected photo. Adjust any setting afterwards.")
    st.button("Reset adjustments", on_click=lambda: set_settings(Settings()), width="stretch")
    with st.expander("Underwater color", expanded=True):
        st.slider("Selective color grade", 0, 100, key="edit_local_grade", help="Stronger foreground lift and selective water color. At zero, use the standard color controls.")
        st.slider("Red recovery", 0, 100, key="edit_recovery")
        st.slider("Dehaze", 0, 100, key="edit_dehaze")
        st.slider("Ocean blue ↔ turquoise", -50, 50, key="edit_blue", help="Negative shifts toward turquoise; positive toward deeper blue.")
        st.slider("Warmth", -50, 50, key="edit_warmth")
        st.slider("Magenta tint", -50, 50, key="edit_tint")
        st.slider("Saturation", -50, 50, key="edit_saturation")
    with st.expander("Light & tone", expanded=True):
        st.slider("Exposure (EV)", -2.0, 2.0, step=.05, key="edit_exposure")
        st.slider("Contrast", -50, 50, key="edit_contrast")
        st.slider("Shadows", -50, 80, key="edit_shadows")
        st.slider("Highlight recovery", 0, 80, key="edit_highlights")
    with st.expander("Detail"):
        st.slider("Noise reduction", 0, 100, key="edit_denoise")
        st.slider("Sharpness", 0, 100, key="edit_sharpness")
    s = current_settings()

result = apply(original, s, stats)
left, right = st.columns([3,1], vertical_alignment="center")
left.subheader(name)
right.caption(f"{dimensions[0]:,} × {dimensions[1]:,} px · {len(photos)} photo(s)")
mode = st.radio("View", ["Split", "Side by side", "Edited", "Original"], horizontal=True,
                label_visibility="collapsed")
if mode == "Split":
    position = st.slider("Before / after divider", 0, 100, 50, help="Original on the left; current edit on the right.")
    st.image(split_view(original, result, position), width=700)
    st.caption("ORIGINAL  ←  drag the divider control  →  EDITED")
elif mode == "Side by side":
    c1,c2 = st.columns(2)
    c1.image(u8(original), caption="Original", width="stretch")
    c2.image(u8(result), caption="Edited", width="stretch")
else:
    st.image(u8(result if mode == "Edited" else original), width=700)
st.caption("Preview scaled for responsiveness. Export reprocesses the original at full resolution.")

with st.expander("RGB histogram"):
    import pandas as pd
    counts = {c: np.histogram(result[...,i], bins=128, range=(0,1))[0] for i,c in enumerate(["Red","Green","Blue"])}
    st.line_chart(pd.DataFrame(counts), color=["#4989ee","#4bcfa6","#ed7067"])

st.divider()
st.subheader("Export")
c1,c2,c3 = st.columns([1.2,1.2,1.7])
fmt = c1.selectbox("File format", ["JPEG", "TIFF (16-bit)", "PNG"])
quality = c2.slider("JPEG quality", 80, 100, 96, disabled=fmt!="JPEG")
auto_batch = c3.checkbox("Auto enhance each image in batch", value=False,
                         help="When enabled, batch export calculates separate automatic settings per image instead of applying current sliders.")
st.caption("Full resolution · sRGB · EXIF/GPS metadata removed · TIFF is 16-bit RGB, not RAW")
settings_json = json.dumps(asdict(s), indent=2)
st.download_button("Download settings (.json)", settings_json, "underwater-settings.json", "application/json")
signature = (tuple((n,digest(d)) for n,d in photos), selected, settings_json, fmt, quality, auto_batch, converter)
if st.session_state.get("export_signature") != signature:
    st.session_state.pop("export_result", None)
    st.session_state["export_signature"] = signature

b1,b2 = st.columns(2)
single = b1.button("Render selected photo", type="primary", width="stretch")
batch = b2.button("Render all as ZIP", width="stretch", disabled=len(photos)<2)
if single:
    st.session_state.pop("export_result", None)
    try:
        with st.spinner("Rendering original resolution…"):
            payload, ext, mime = export_photo(name, data, s, fmt, quality, converter)
        st.session_state["export_result"] = (payload, safe_stem(name)+"_edited"+ext, mime)
    except Exception as exc:
        st.error(f"Export failed: {exc}")
if batch:
    st.session_state.pop("export_result", None)
    progress = st.progress(0, text="Rendering photos")
    payload, done, errors = export_batch(photos, s, fmt, quality, converter, auto_batch,
                    progress=lambda i,n: progress.progress(i/n, text=f"{i} / {n}"))
    if done:
        st.session_state["export_result"] = (payload,"underwater-edits.zip","application/zip")
    if errors:
        st.warning(f"Exported {done}/{len(photos)}. Failed files: " + "; ".join(errors))
if "export_result" in st.session_state:
    payload, filename, mime = st.session_state["export_result"]
    st.download_button(f"Download {filename} · {len(payload)/1048576:.1f} MB", payload, filename, mime,
                       type="primary", width="stretch")
