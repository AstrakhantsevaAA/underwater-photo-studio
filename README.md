# Underwater Photo Studio

A Python + Streamlit editor for underwater photos, including GoPro HERO11 RAW workflows. Non-destructive RGB correction, no paid APIs or generative image reconstruction.

## Features
- JPEG, WebP, PNG, TIFF and DNG; GPR via optional GoPro SDK converter.
- Auto enhance, manual exposure, highlights, shadows, saturation, red recovery, dehaze, denoise and sharpness.
- Natural Ocean, Cinematic Blue, Tropical Turquoise, Deep Ocean and stronger selective blue/turquoise grades.
- Before/after split, side-by-side comparison, RGB histogram.
- Full-resolution JPEG, PNG and 16-bit RGB TIFF export; batch ZIP and JSON settings.

The new **Selective color grade** slider uses a soft mask derived from chroma and luminance to lift darker foreground details, boost local contrast and grade blue water while protecting bright highlights. It is an approximate color mask, not semantic segmentation, and may need individual tuning.

## Local setup (macOS / Linux)
Python 3.12 recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://localhost:8501. On macOS, `bash start.command` also creates the virtual environment and starts the app.

## Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io/) and connect GitHub.
2. Select **Create app**, choose this repository, branch `main` and entrypoint `app.py`.
3. Select Python 3.12 in advanced settings, then deploy.

Dependencies are in `requirements.txt`. A hosted instance processes uploads on its server, not locally on the user's device. Images are not committed or written to permanent storage by the app; previews and rendered results are held in a user's session, and temporary RAW conversion files are removed. A public app should not be used for sensitive photographs. Full-resolution RAW and large batches can exceed free-tier memory limits; use smaller batches or run locally.

## GPR import

GPR conversion requires `gpr_tools` from the official [GoPro GPR SDK](https://github.com/gopro/gpr). Build it locally:

```bash
git clone https://github.com/gopro/gpr.git
cd gpr
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
export GPR_TOOLS="$PWD/build/source/app/gpr_tools/gpr_tools"
```

On macOS, install Xcode command line tools and CMake first. Older SDKs may need build compatibility adjustments (for CMake 4, try `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`). Then run the editor in the same shell. The app only accepts a host-configured executable or `gpr_tools` on PATH; users cannot set executable paths in the web interface.

Alternatively convert GPR to DNG locally with the SDK or [Adobe DNG Converter](https://helpx.adobe.com/camera-raw/using/adobe-dng-converter.html), then upload the DNG. The basic Community Cloud setup does not install the SDK. Actual HERO11 GPR/DNG files and macOS SDK compatibility still need verification.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover image processing, native-resolution exports, TIFF precision, comparison, batch partial failures and the GPR CLI contract with a mock executable. No personal photographs are included in this repository. An optional private sample can be placed in `sample/dive.webp` for local preview.

Output uses sRGB and strips EXIF/GPS metadata. 16-bit TIFF is rendered RGB, not RAW; source details lost in JPEG/WebP cannot be recovered. Previews are downsampled and can vary slightly from full resolution.
